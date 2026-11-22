"""Graph policies that raise or lower open-goal expected threat, one player at a time.

Groom et al., Maximising the Set-Piece Return (arXiv:2606.06353), train a
policy against a frozen opponent. Each step marks one player and outputs a
displacement and a velocity change. The reward here is the change in the
sum from ``xt.py``: each attacker's expected threat one second on, times the
share of the goal he can still see. The same policy trained with the reward
negated learns the defending adjustment.

The paper reads that geometry with a graph attention layer over every
player's coordinates. Those layers were averaging the pitch, so every shirt
in the box took the same step. The step here is a linear function of the
three nearest opponents, measured from the player who is about to move, so a
defender beside one attacker is not the same input as a defender beside
another. Training is PPO rather than the paper's larger SAC run, and the
local sample is the corners in ``data/games``.
"""

from __future__ import annotations

import csv
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import torch
import torch.nn as nn
from extract import open_library
from xfcs import HIDDEN, flag_distance, rotate_frame
from xt import score

Role = Literal["attack", "defend"]
MAX_PLAYERS = 22
# The three closest opponents, each as seen from the player about to move.
NEAR = 3
PAIR = 6
SELF = 6
ACTOR_DIM = SELF + NEAR * PAIR
STEP_METRES = 2.0
STEP_VELOCITY = 2.0
MAX_SPEED = 5.2
LOOKBACK_FRAMES = 160
WEIGHTS = Path(__file__).resolve().parent / "notebooks" / "xfcs_rl.pt"

_policies: dict[Role, tuple[Policy, float]] = {}


def _signs(frame: dict, attacking: str | None) -> tuple[float, float]:
    """Match ``rotate_frame`` so a canonical step writes back to the same place."""
    length = float(frame["pitch_length"])
    width = float(frame["pitch_width"])
    ball = frame["ball"]
    if attacking in {"home", "away"}:
        sign_x = 1.0 if attacking == "home" else -1.0
        flag_y = width / 2 if abs(ball["y"] - width / 2) <= abs(ball["y"] + width / 2) else -width / 2
    else:
        _, (flag_x, flag_y) = flag_distance(ball, length, width)
        sign_x = 1.0 if flag_x > 0 else -1.0
    ysign = 1.0 if flag_y * sign_x >= 0 else -1.0
    return sign_x, ysign


def _flip(x: float, y: float, vx: float, vy: float, sign_x: float, ysign: float):
    x, y, vx, vy = x * sign_x, y * sign_x, vx * sign_x, vy * sign_x
    return x, y * ysign, vx, vy * ysign


def _slots(frame: dict) -> list[tuple[str, int]]:
    found = []
    for side in ("home", "away"):
        for index, player in enumerate(frame[side]):
            if player.get("x") is None or player.get("y") is None:
                continue
            found.append((side, index))
    return found


def _clamp_speed(value: float) -> float:
    return max(-2.0, min(2.0, value / MAX_SPEED))


def _actor_vector(scene: dict, actor: int) -> list[float]:
    """Own state, then the three nearest opponents in metres from this player."""
    players = scene["players"]
    if len(players) > MAX_PLAYERS:
        raise ValueError(f"frame has {len(players)} players; the policy holds {MAX_PLAYERS}")
    me = players[actor]
    row = [
        me["x"] / (scene["length"] / 2),
        me["y"] / (scene["width"] / 2),
        _clamp_speed(float(me.get("vx") or 0.0)),
        _clamp_speed(float(me.get("vy") or 0.0)),
        1.0 if me.get("taker") else 0.0,
        1.0 if me.get("goalkeeper") else 0.0,
    ]
    pairs = []
    for other in players:
        if other["attack"] == me["attack"]:
            continue
        dx = float(other["x"]) - float(me["x"])
        dy = float(other["y"]) - float(me["y"])
        dist = math.hypot(dx, dy)
        pairs.append((dist, [
            max(-4.0, min(4.0, dx / 2.0)),
            max(-4.0, min(4.0, dy / 2.0)),
            math.exp(-dist / 4.0),
            _clamp_speed(float(other.get("vx") or 0.0)),
            _clamp_speed(float(other.get("vy") or 0.0)),
            1.0 if other.get("goalkeeper") else 0.0,
        ]))
    pairs.sort(key=lambda item: item[0])
    for index in range(NEAR):
        row.extend(pairs[index][1] if index < len(pairs) else [0.0] * PAIR)
    return row


def _graph(scene: dict, actor: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    features = torch.tensor([_actor_vector(scene, actor)], dtype=torch.float32)
    edge = torch.zeros(1, 1)
    mask = torch.ones(1, 1, dtype=torch.bool)
    return features, edge, mask


class CornerEnv:
    """One pass through the acting team. The other team does not move."""

    def __init__(self, role: Role) -> None:
        if role not in {"attack", "defend"}:
            raise ValueError(f"unknown role {role}")
        self.role = role
        self.sign = 1.0 if role == "attack" else -1.0
        self.frame: dict | None = None
        self.attacking: str | None = None
        self.actors: list[int] = []
        self.cursor = 0
        self.threat = 0.0
        self._sign_x = 1.0
        self._ysign = 1.0

    def reset(self, frame: dict, attacking: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        self.frame = json.loads(json.dumps(frame))
        self.attacking = attacking
        self._sign_x, self._ysign = _signs(self.frame, attacking)
        scene = rotate_frame(self.frame, attacking)
        want_attack = self.role == "attack"
        self.actors = [index for index, player in enumerate(scene["players"]) if player["attack"] is want_attack]
        self.actors.sort(key=lambda index: _shirt(scene["players"][index]["id"]))
        if not self.actors:
            raise ValueError(f"no {self.role}ing players")
        self.cursor = 0
        self.threat = float(score(self.frame, attacking)["xt"])
        return _graph(scene, self.actors[0])

    def step(self, action) -> tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None, float, bool, dict]:
        if self.frame is None or not self.actors:
            raise RuntimeError("reset the environment before stepping")
        actor = self.actors[self.cursor]
        side, index = _slots(self.frame)[actor]
        player = self.frame[side][index]
        x, y, vx, vy = _flip(
            float(player["x"]),
            float(player["y"]),
            float(player.get("vx") or 0.0),
            float(player.get("vy") or 0.0),
            self._sign_x,
            self._ysign,
        )
        dx, dy, dvx, dvy = (float(part) for part in action)
        length = float(self.frame["pitch_length"])
        width = float(self.frame["pitch_width"])
        x = min(length / 2, max(-length / 2, x + dx * STEP_METRES))
        y = min(width / 2, max(-width / 2, y + dy * STEP_METRES))
        vx += dvx * STEP_VELOCITY
        vy += dvy * STEP_VELOCITY
        speed = math.hypot(vx, vy)
        if speed > MAX_SPEED:
            vx *= MAX_SPEED / speed
            vy *= MAX_SPEED / speed
        player["x"], player["y"], player["vx"], player["vy"] = _flip(x, y, vx, vy, self._sign_x, self._ysign)
        new_threat = float(score(self.frame, self.attacking)["xt"])
        reward = self.sign * (new_threat - self.threat)
        self.threat = new_threat
        self.cursor += 1
        done = self.cursor >= len(self.actors)
        obs = None if done else _graph(rotate_frame(self.frame, self.attacking), self.actors[self.cursor])
        return obs, reward, done, {"xt": new_threat}


def _shirt(player_id: str) -> tuple[int, str]:
    text = str(player_id)
    return (int(text) if text.isdigit() else 10_000, text)


class Policy(nn.Module):
    """The step is linear in the nearest opponents. There is no shared bias term."""

    def __init__(self) -> None:
        super().__init__()
        self.action = nn.Linear(NEAR * PAIR, 4, bias=False)
        self.critic = nn.Sequential(
            nn.Linear(ACTOR_DIM, HIDDEN),
            nn.ELU(),
            nn.Linear(HIDDEN, HIDDEN),
            nn.ELU(),
            nn.Linear(HIDDEN, 1),
        )
        self.log_std = nn.Parameter(torch.full((4,), -0.5))

    def _opponents(self, features: torch.Tensor) -> torch.Tensor:
        return features[..., SELF:]

    def _std(self) -> torch.Tensor:
        return self.log_std.clamp(-5.0, 2.0).exp()

    def forward(self, features, edge, mask):
        del edge, mask
        mean = self.action(self._opponents(features))
        value = self.critic(features).squeeze(-1)
        return mean, value

    def act(self, features, edge, mask, deterministic: bool = False):
        mean, value = self.forward(features, edge, mask)
        std = self._std()
        if deterministic:
            draw = mean
        else:
            draw = mean + std * torch.randn_like(mean)
        action = torch.tanh(draw)
        return action.squeeze(0), self._log_prob(mean, action).squeeze(0), value.squeeze(0)

    def evaluate(self, features, edge, mask, action):
        mean, value = self.forward(features, edge, mask)
        log_std = self.log_std.clamp(-5.0, 2.0)
        entropy = (0.5 + 0.5 * math.log(2 * math.pi) + log_std).sum(-1).expand(mean.shape[0])
        return self._log_prob(mean, action), entropy, value

    def _log_prob(self, mean, action) -> torch.Tensor:
        clipped = action.clamp(-1 + 1e-6, 1 - 1e-6)
        raw = 0.5 * (torch.log1p(clipped) - torch.log1p(-clipped))
        log_std = self.log_std.clamp(-5.0, 2.0)
        std = log_std.exp()
        log_p = -0.5 * ((raw - mean) ** 2 / std.pow(2) + 2 * log_std + math.log(2 * math.pi))
        return log_p.sum(-1) - torch.log(1 - clipped.pow(2) + 1e-6).sum(-1)


@dataclass
class TrainLog:
    policy: Policy
    rows: list[dict]


def train(
    role: Role,
    train_corners: list[dict],
    test_corners: list[dict],
    updates: int = 40,
    episodes_per_update: int = 8,
    epochs: int = 4,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    clip: float = 0.2,
    lr: float = 3e-4,
    seed: int = 0,
) -> TrainLog:
    """Train one role. The returned delta is the raw change in xT, before the sign flip."""
    if updates < 1 or episodes_per_update < 1:
        raise ValueError("train at least one update of one episode")
    random.seed(seed)
    torch.manual_seed(seed)
    policy = Policy()
    optim = torch.optim.Adam(policy.parameters(), lr=lr)
    env = CornerEnv(role)
    rows = []
    for update in range(1, updates + 1):
        batch = _collect(policy, env, train_corners, episodes_per_update, gamma, gae_lambda)
        _update(policy, optim, batch, epochs, clip)
        train_delta = batch["xt_delta"]
        test_delta = evaluate(policy, role, test_corners)
        row = {"update": update, "train_delta": train_delta, "test_delta": test_delta}
        rows.append(row)
        print(
            f"{role:7} {update:3}/{updates}  train ΔxT {train_delta:+.4f}  test ΔxT {test_delta:+.4f}",
            flush=True,
        )
    policy.eval()
    return TrainLog(policy, rows)


def evaluate(policy: Policy, role: Role, corners: list[dict]) -> float:
    if not corners:
        return float("nan")
    training = policy.training
    policy.eval()
    deltas = [_episode(policy, CornerEnv(role), corner, deterministic=True)[1] for corner in corners]
    policy.train(training)
    return sum(deltas) / len(deltas)


def save_policies(attack: Policy, defend: Policy, path: Path = WEIGHTS) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"attack": attack.state_dict(), "defend": defend.state_dict()},
        path,
    )
    _policies.clear()


def load_policy(role: Role, path: Path | None = None) -> Policy:
    path = WEIGHTS if path is None else path
    cached = _policies.get(role)
    if not path.exists():
        raise FileNotFoundError(
            f"no trained {role} policy at {path}. Run notebooks/xfcs_agent.ipynb first."
        )
    mtime = path.stat().st_mtime
    if cached is not None and cached[1] == mtime:
        return cached[0]
    state = torch.load(path, map_location="cpu", weights_only=True)
    policy = Policy()
    policy.load_state_dict(state[role])
    policy.eval()
    _policies[role] = (policy, mtime)
    return policy


def load_corners(root: Path | None = None) -> list[dict]:
    """The same corner deliveries the xFCS notebook trains on."""
    root = root or Path(__file__).resolve().parent / "data" / "games"
    library = open_library(root)
    found = []
    for game in library.values():
        path = game.directory / f"{game.id}_dynamic_events.csv"
        with path.open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        tracking = game.tracking_path.open("rb")
        try:
            for row in rows:
                if row["event_type"] != "player_possession":
                    continue
                if row["start_type"] not in {"corner_reception", "corner_interception"}:
                    continue
                contact = int(row["frame_start"])
                position = game.index_of[contact]
                delivery = None
                for back in range(min(LOOKBACK_FRAMES, position + 1)):
                    tracking.seek(game.offsets[position - back])
                    raw = json.loads(tracking.readline())
                    ball = raw.get("ball_data") or {}
                    if ball.get("x") is None:
                        continue
                    distance, _ = flag_distance(ball, game.pitch_length, game.pitch_width)
                    if float(ball.get("z") or 0.0) < 1.5 and distance <= 3:
                        delivery = game.ids[position - back]
                        break
                if delivery is None:
                    continue
                snapshot = game.extract(delivery)
                roster = game.roster[int(row["player_id"])]
                attacking = (
                    roster.side
                    if row["start_type"] == "corner_reception"
                    else ("away" if roster.side == "home" else "home")
                )
                found.append({
                    "label": game.label,
                    "clock": f"{row['minute_start']}:{int(row['second_start']):02d}",
                    "frame": snapshot["frame"],
                    "attacking": attacking,
                    "kind": row["start_type"].replace("corner_", ""),
                })
        finally:
            tracking.close()
    return found


def split_corners(corners: list[dict], test_fraction: float = 0.2) -> tuple[list[dict], list[dict]]:
    """Hold out the last slice. Game ids are sorted, which is not the season order the paper uses."""
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be between 0 and 1")
    cut = int(len(corners) * (1 - test_fraction))
    cut = min(max(cut, 1), len(corners) - 1)
    return corners[:cut], corners[cut:]


def build_rl_agent(agent_base):
    """An ``act`` that plays one episode: every teammate moves once, then the opponent replies."""

    class RLAgent(agent_base):
        def __init__(self, name: str, role: Role) -> None:
            self.name = name
            self.role = role

        def act(self, frame, side):
            from footmarl import Player

            payload = {
                "pitch_length": frame.pitch_length,
                "pitch_width": frame.pitch_width,
                "ball": {"x": frame.ball.x, "y": frame.ball.y, "z": frame.ball.z},
                "home": [_player_dict(player) for player in frame.home],
                "away": [_player_dict(player) for player in frame.away],
            }
            attacking = frame.attacking or rotate_frame(payload)["attacking"]
            env = CornerEnv(self.role)
            # The registered attack policy was trained to move attackers. footMARL
            # asks this object to move ``side``. Refuse the mismatch rather than
            # apply an attacker adjustment to the defending team.
            scene = rotate_frame(payload, attacking)
            acting = "attack" if any(
                player["side"] == side and player["attack"] for player in scene["players"]
            ) else "defend"
            if acting != self.role:
                raise ValueError(
                    f"{self.name} moves the {self.role}ing team, and {side} is {acting}ing this frame"
                )
            policy = load_policy(self.role)
            _episode(policy, env, {"frame": payload, "attacking": attacking}, deterministic=True)
            return [
                Player(player["id"], player["x"], player["y"], player["vx"], player["vy"])
                for player in env.frame[side]
            ]

    return RLAgent


def _player_dict(player) -> dict:
    return {"id": player.id, "x": player.x, "y": player.y, "vx": player.vx, "vy": player.vy}


def _episode(policy: Policy, env: CornerEnv, corner: dict, deterministic: bool) -> tuple[float, float]:
    obs = env.reset(corner["frame"], corner["attacking"])
    start = env.threat
    total = 0.0
    done = False
    while not done:
        features, edge, mask = obs
        with torch.no_grad():
            action, _, _ = policy.act(features, edge, mask, deterministic=deterministic)
        obs, reward, done, _ = env.step(action.tolist())
        total += reward
    return total, env.threat - start


def _collect(policy, env, corners, episodes, gamma, gae_lambda) -> dict:
    policy.train()
    features, edge, mask = [], [], []
    actions, logps, values, rewards, dones, xt_deltas = [], [], [], [], [], []
    for _ in range(episodes):
        corner = random.choice(corners)
        obs = env.reset(corner["frame"], corner["attacking"])
        start = env.threat
        done = False
        while not done:
            feat, ed, mk = obs
            with torch.no_grad():
                action, logp, value = policy.act(feat, ed, mk)
            obs, reward, done, _ = env.step(action.tolist())
            features.append(feat)
            edge.append(ed)
            mask.append(mk)
            actions.append(action.detach())
            logps.append(logp.detach())
            values.append(value.detach())
            rewards.append(reward)
            dones.append(done)
        xt_deltas.append(env.threat - start)
    advantage, returns = _gae(rewards, values, dones, gamma, gae_lambda)
    return {
        "features": torch.cat(features),
        "edge": torch.cat(edge),
        "mask": torch.cat(mask),
        "actions": torch.stack(actions),
        "logps": torch.stack(logps),
        "advantage": advantage,
        "returns": returns,
        "xt_delta": sum(xt_deltas) / len(xt_deltas),
    }


def _gae(rewards, values, dones, gamma, gae_lambda):
    advantage = torch.zeros(len(rewards))
    gae = 0.0
    next_value = 0.0
    for index in range(len(rewards) - 1, -1, -1):
        mask = 0.0 if dones[index] else 1.0
        delta = rewards[index] + gamma * next_value * mask - float(values[index])
        gae = delta + gamma * gae_lambda * mask * gae
        advantage[index] = gae
        next_value = float(values[index])
    returns = advantage + torch.stack(values)
    centred = (advantage - advantage.mean()) / (advantage.std() + 1e-8)
    return centred, returns.detach()


def _update(policy, optim, batch, epochs, clip) -> None:
    for _ in range(epochs):
        logp, entropy, value = policy.evaluate(batch["features"], batch["edge"], batch["mask"], batch["actions"])
        ratio = (logp - batch["logps"]).exp()
        unclipped = ratio * batch["advantage"]
        clipped = ratio.clamp(1 - clip, 1 + clip) * batch["advantage"]
        loss = (
            -torch.min(unclipped, clipped).mean()
            + 0.5 * (value - batch["returns"]).pow(2).mean()
            - 0.01 * entropy.mean()
        )
        optim.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
        optim.step()
