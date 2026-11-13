"""Score one tracking frame with the trained xFCS networks.

The architecture matches the contact and shot networks in
``notebooks/research.ipynb``. Re-run that notebook to replace
``notebooks/xfcs_gnn.pt``.
"""

from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

HEADS = 8
HEAD_DIM = 4
HIDDEN = HEADS * HEAD_DIM
WEIGHTS = Path(__file__).resolve().parent / "notebooks" / "xfcs_gnn.pt"

_scorer: Scorer | None = None
_loaded_mtime: float | None = None


def flag_distance(ball: dict, length: float, width: float) -> tuple[float, tuple[float, float]]:
    nearest = (length / 2, width / 2)
    best = math.inf
    for sign_x in (1, -1):
        for sign_y in (1, -1):
            corner = (sign_x * length / 2, sign_y * width / 2)
            distance = math.hypot(ball["x"] - corner[0], ball["y"] - corner[1])
            if distance < best:
                best, nearest = distance, corner
    return best, nearest


def rotate_frame(frame: dict, attacking: str | None = None) -> dict:
    """Put the attacked goal at +x and the delivery flag at the +y corner.

    ``attacking`` is ``home`` or ``away`` from the corner event. The extracted
    frame already has home attacking toward positive x, so an away corner is
    rotated 180 degrees. Without an event, the end nearest the ball is used.
    """
    length = float(frame["pitch_length"])
    width = float(frame["pitch_width"])
    ball = frame["ball"]
    if attacking in {"home", "away"}:
        sign_x = 1 if attacking == "home" else -1
        flag_y = width / 2 if abs(ball["y"] - width / 2) <= abs(ball["y"] + width / 2) else -width / 2
        distance = math.hypot(ball["x"] - sign_x * length / 2, ball["y"] - flag_y)
    else:
        attacking = None
        distance, (flag_x, flag_y) = flag_distance(ball, length, width)
        sign_x = 1 if flag_x > 0 else -1
    ysign = 1 if flag_y * sign_x >= 0 else -1

    def rotate(x: float, y: float, vx: float = 0.0, vy: float = 0.0):
        x, y, vx, vy = x * sign_x, y * sign_x, vx * sign_x, vy * sign_x
        return x, y * ysign, vx, vy * ysign

    ball_x, ball_y, _, _ = rotate(ball["x"], ball["y"])
    players = []
    for side in ("home", "away"):
        for player in frame[side]:
            if player.get("x") is None or player.get("y") is None:
                continue
            x, y, vx, vy = rotate(
                player["x"], player["y"], player.get("vx") or 0.0, player.get("vy") or 0.0
            )
            players.append({
                "side": side,
                "id": str(player["id"]),
                "x": x,
                "y": y,
                "vx": vx,
                "vy": vy,
            })
    if not players:
        raise ValueError("frame has no players")
    if attacking is None:
        on_line = [player for player in players if player["x"] >= length / 2 - 8]
        keeper = min(on_line or players, key=lambda player: abs(player["x"] - length / 2) + abs(player["y"]))
        defending = keeper["side"]
        attacking = "away" if defending == "home" else "home"
    else:
        defending = "away" if attacking == "home" else "home"
        defenders = [player for player in players if player["side"] == defending]
        if not defenders:
            raise ValueError("frame has no defending players")
        on_line = [player for player in defenders if player["x"] >= length / 2 - 8]
        keeper = min(on_line or defenders, key=lambda player: abs(player["x"] - length / 2) + abs(player["y"]))
    attackers = [player for player in players if player["side"] == attacking]
    if not attackers:
        raise ValueError("frame has no attacking players")
    for player in players:
        player["attack"] = player["side"] == attacking
        player["goalkeeper"] = player is keeper
    taker = min(attackers, key=lambda player: math.hypot(player["x"] - ball_x, player["y"] - ball_y))
    for player in players:
        player["taker"] = player is taker
    return {
        "length": length,
        "width": width,
        "players": players,
        "flag_distance": distance,
        "attacking": attacking,
        "defending": defending,
    }


def node_rows(scene: dict, query_index: int | None = None) -> list[list[float]]:
    length, width = scene["length"], scene["width"]
    rows = []
    for index, player in enumerate(scene["players"]):
        row = [
            player["x"] / (length / 2),
            player["y"] / (width / 2),
            max(-2.0, min(2.0, player["vx"] / 5.2)),
            max(-2.0, min(2.0, player["vy"] / 5.2)),
            1.0 if player["taker"] else 0.0,
            1.0 if player["goalkeeper"] else 0.0,
            1.0 if player["attack"] else 0.0,
        ]
        if query_index is not None:
            row.append(1.0 if index == query_index else 0.0)
        rows.append(row)
    return rows


class GATv2(nn.Module):
    def __init__(self, in_dim: int, heads: int = HEADS, dim: int = HEAD_DIM, dropout: float = 0.05):
        super().__init__()
        self.heads = heads
        self.dim = dim
        width = heads * dim
        self.left = nn.Linear(in_dim, width, bias=False)
        self.right = nn.Linear(in_dim, width, bias=False)
        self.edge = nn.Linear(1, width, bias=False)
        self.attn = nn.Parameter(torch.empty(heads, dim))
        nn.init.xavier_uniform_(self.attn)
        self.drop = nn.Dropout(dropout)

    def forward(self, hidden, edge, mask):
        batch, nodes, _ = hidden.shape
        left = self.left(hidden).view(batch, nodes, self.heads, self.dim)
        right = self.right(hidden).view(batch, nodes, self.heads, self.dim)
        crossed = self.edge(edge).view(batch, nodes, nodes, self.heads, self.dim)
        scores = F.leaky_relu(left[:, :, None] + right[:, None] + crossed, 0.2)
        scores = (scores * self.attn).sum(-1)
        scores = scores.masked_fill(~mask[:, None, :, None], -1e9)
        weights = self.drop(torch.softmax(scores, dim=2))
        messages = (weights.unsqueeze(-1) * right[:, None]).sum(2)
        return messages.reshape(batch, nodes, self.heads * self.dim)


class CornerNet(nn.Module):
    def __init__(self, in_dim: int):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, HIDDEN),
            nn.ReLU(),
            nn.Linear(HIDDEN, HIDDEN),
            nn.ReLU(),
        )
        self.layers = nn.ModuleList(GATv2(HIDDEN) for _ in range(4))
        self.head = nn.Sequential(
            nn.Linear(HIDDEN + in_dim, HIDDEN),
            nn.ReLU(),
            nn.Linear(HIDDEN, 1),
        )

    def forward(self, features, edge, mask):
        hidden = self.encoder(features)
        for layer in self.layers:
            hidden = F.elu(layer(hidden, edge, mask) + hidden)
        return self.head(torch.cat([hidden, features], dim=-1)).squeeze(-1)


class Scorer:
    def __init__(self, contact: CornerNet, shot: CornerNet):
        self.contact = contact
        self.shot = shot

    @classmethod
    def load(cls, path: Path = WEIGHTS) -> Scorer:
        if not path.exists():
            raise FileNotFoundError(f"xFCS weights not found at {path}")
        state = torch.load(path, map_location="cpu", weights_only=True)
        contact = CornerNet(7)
        shot = CornerNet(8)
        contact.load_state_dict(state["contact"])
        shot.load_state_dict(state["shot"])
        contact.eval()
        shot.eval()
        return cls(contact, shot)

    def score(self, frame: dict, attacking: str | None = None) -> dict:
        """xFCS plus the two factors that make it.

        ``contact`` is P(first contact) over every player. ``shot`` is
        P(shot | that player made contact), and only attackers have one.
        xFCS is the sum of contact × shot over attackers.
        """
        scene = rotate_frame(frame, attacking)
        players = scene["players"]
        features, edge, mask = _graph(scene)
        with torch.no_grad():
            contact = torch.softmax(self.contact(features, edge, mask), dim=1)[0]
            attackers = [index for index, player in enumerate(players) if player["attack"]]
            conditioned = torch.tensor(
                [node_rows(scene, index) for index in attackers], dtype=torch.float32
            )
            count = conditioned.shape[0]
            shot_logits = self.shot(
                conditioned,
                edge.expand(count, -1, -1, -1).contiguous(),
                mask.expand(count, -1).contiguous(),
            )
            shot = torch.sigmoid(shot_logits[torch.arange(count), attackers])
        shot_by_index = {index: float(shot[slot].item()) for slot, index in enumerate(attackers)}
        rows = []
        total = 0.0
        for index, player in enumerate(players):
            probability = float(contact[index].item())
            shot_probability = shot_by_index.get(index)
            if shot_probability is not None:
                total += probability * shot_probability
            rows.append({
                "side": player["side"],
                "id": player["id"],
                "attack": bool(player["attack"]),
                "contact": probability,
                "shot": shot_probability,
            })
        return {"xfcs": total, "players": rows}


def _graph(scene: dict):
    rows = torch.tensor(node_rows(scene), dtype=torch.float32)
    nodes = rows.shape[0]
    edge = torch.zeros(nodes, nodes, 1)
    players = scene["players"]
    for i in range(nodes):
        for j in range(nodes):
            edge[i, j, 0] = 1.0 if players[i]["side"] == players[j]["side"] else 0.0
    mask = torch.ones(1, nodes, dtype=torch.bool)
    return rows.unsqueeze(0), edge.unsqueeze(0), mask


def score(frame: dict, attacking: str | None = None) -> dict:
    global _scorer, _loaded_mtime
    mtime = WEIGHTS.stat().st_mtime
    if _scorer is None or mtime != _loaded_mtime:
        _scorer = Scorer.load()
        _loaded_mtime = mtime
    return _scorer.score(frame, attacking)
