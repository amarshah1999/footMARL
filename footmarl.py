"""footMARL: two agents take turns editing one tracking frame.

Run the demo:

    python footmarl.py

Serve it:

    uvicorn footmarl:app --reload

An agent sees the whole frame and returns the players on its own team.
The runner copies those players back in and leaves the other team and the
ball untouched. `static` returns its team unchanged, so the other agent
plays against a frozen side.
"""

from __future__ import annotations

import copy
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from extract import DEMO_GAME_ID, Game, open_library

Side = Literal["home", "away"]
_QUIET_ITERATIONS = 3
_XT_EPS = 1e-6
_log = logging.getLogger("footmarl")
if not _log.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(levelname)s %(message)s"))
    _log.addHandler(_handler)
    _log.setLevel(logging.INFO)
    _log.propagate = False


@dataclass
class Player:
    id: str
    x: float
    y: float
    vx: float = 0.0
    vy: float = 0.0

    def moved(self, dx: float, dy: float) -> Player:
        return Player(self.id, self.x + dx, self.y + dy, self.vx, self.vy)


@dataclass
class Ball:
    x: float
    y: float
    z: float = 0.0


@dataclass
class Frame:
    """One tracking frame, in metres, origin at the pitch centre.

    This is the shape the runner stores. A later Campos view can convert
    x/y into the 0–100 pitch the frontend already draws.
    """

    home: list[Player]
    away: list[Player]
    ball: Ball
    pitch_length: float = 105.0
    pitch_width: float = 68.0
    attacking: Side | None = None

    def team(self, side: Side) -> list[Player]:
        return self.home if side == "home" else self.away


@dataclass
class Step:
    index: int
    actor: Side | None
    frame: Frame


class Agent:
    """Policy hook. `act` returns the new list for `side` only."""

    name: str

    def act(self, frame: Frame, side: Side) -> list[Player]:
        raise NotImplementedError


class StaticAgent(Agent):
    """Leave this team where it stands. The other agent then has no opponent."""

    def __init__(self, name: str = "static") -> None:
        self.name = name

    def act(self, frame: Frame, side: Side) -> list[Player]:
        return list(frame.team(side))


AGENTS: dict[str, Agent] = {}


def register(agent: Agent) -> Agent:
    AGENTS[agent.name] = agent
    return agent


register(StaticAgent())


def _register_annealers() -> None:
    from agents import build_annealer

    AnnealAgent = build_annealer(Agent)
    register(AnnealAgent("anneal_attack", minimize=False))
    register(AnnealAgent("anneal_defend", minimize=True))


def _register_rl() -> None:
    from rl import build_rl_agent

    RLAgent = build_rl_agent(Agent)
    register(RLAgent("rl_attack", "attack"))
    register(RLAgent("rl_defend", "defend"))


_register_annealers()
_register_rl()


def apply_team(frame: Frame, side: Side, updated: list[Player]) -> Frame:
    """Keep the other team and the ball. Unknown ids are ignored."""
    nxt = copy.deepcopy(frame)
    current = {player.id: player for player in nxt.team(side)}
    for player in updated:
        if player.id in current:
            current[player.id] = player
    replacement = list(current.values())
    if side == "home":
        nxt.home = replacement
    else:
        nxt.away = replacement
    return nxt


def _objective(frame: Frame) -> float:
    from objective import evaluate

    payload = asdict(frame)
    return float(evaluate(payload, payload.get("attacking"))["total"])


def run(home_agent: Agent, away_agent: Agent, frame: Frame, iterations: int) -> list[Step]:
    """Home moves, then away sees that frame and moves. Repeat `iterations` times.

    Stop early when attack and defence both leave the objective unchanged for
    three adversarial iterations in a row. The requested count is still the
    maximum. The objective is shot quality, minus 0.1 times defensive pressure,
    minus weighted pitch control.
    """
    if iterations < 1:
        raise ValueError("iterations must be at least 1")
    current = copy.deepcopy(frame)
    history = [Step(index=0, actor=None, frame=copy.deepcopy(current))]
    previous = _objective(current)
    quiet = 0
    for turn in range(1, iterations + 1):
        current = apply_team(current, "home", home_agent.act(current, "home"))
        history.append(Step(index=len(history), actor="home", frame=copy.deepcopy(current)))
        after_home = _objective(current)
        current = apply_team(current, "away", away_agent.act(current, "away"))
        history.append(Step(index=len(history), actor="away", frame=copy.deepcopy(current)))
        after_away = _objective(current)
        if abs(after_home - previous) > _XT_EPS or abs(after_away - after_home) > _XT_EPS:
            quiet = 0
        else:
            quiet += 1
        previous = after_away
        if quiet >= _QUIET_ITERATIONS:
            _log.info(
                "stopping after %s adversarial iterations; attack and defence left the objective unchanged for the last %s",
                turn,
                _QUIET_ITERATIONS,
            )
            break
    return history


RUNS: dict[str, list[Step]] = {}


class PlayerIn(BaseModel):
    id: str
    x: float
    y: float
    vx: float = 0.0
    vy: float = 0.0


class BallIn(BaseModel):
    x: float
    y: float
    z: float = 0.0


class FrameIn(BaseModel):
    home: list[PlayerIn]
    away: list[PlayerIn]
    ball: BallIn
    pitch_length: float = 105.0
    pitch_width: float = 68.0
    attacking: Literal["home", "away"] | None = None

    def to_frame(self) -> Frame:
        return Frame(
            home=[Player(**player.model_dump()) for player in self.home],
            away=[Player(**player.model_dump()) for player in self.away],
            ball=Ball(**self.ball.model_dump()),
            pitch_length=self.pitch_length,
            pitch_width=self.pitch_width,
            attacking=self.attacking,
        )


class RunIn(BaseModel):
    home_agent: str
    away_agent: str
    iterations: int = Field(ge=1, le=200)
    frame: FrameIn


class AlgoConfig(BaseModel):
    agent: str
    sa_iterations: int = Field(default=1000, ge=2, le=5000)
    perturbation: float = Field(default=0.5, gt=0, le=10)
    patience: int = Field(default=1000, ge=1, le=5000)


class ExperimentSpec(BaseModel):
    attack: AlgoConfig
    defence: AlgoConfig
    iterations: int = Field(ge=1, le=200)


class PlanIn(BaseModel):
    frame: FrameIn
    experiments: list[ExperimentSpec] = Field(min_length=1, max_length=24)


_ATTACK_AGENTS = {"rl_attack", "anneal_attack", "static"}
_DEFEND_AGENTS = {"rl_defend", "anneal_defend", "static"}


app = FastAPI(title="footMARL")
GAMES: dict[str, Game] | None = None


def games() -> dict[str, Game]:
    global GAMES
    if GAMES is None:
        GAMES = open_library(Path(__file__).resolve().parent / "data" / "games")
    return GAMES


def game_or_404(game_id: str) -> Game:
    try:
        return games()[game_id]
    except KeyError as exc:
        raise HTTPException(404, f"unknown game {game_id}") from exc


@app.get("/games")
def list_games() -> list[dict]:
    return [
        {
            "id": game.id,
            "label": game.label,
            "defaultFrameId": game.default_frame_id,
        }
        for game in sorted(games().values(), key=lambda game: (game.id != DEMO_GAME_ID, game.id))
    ]


@app.get("/games/{game_id}")
def game_detail(game_id: str) -> dict:
    return game_or_404(game_id).summary()


@app.get("/games/{game_id}/frames/{frame_id}")
def game_frame(game_id: str, frame_id: int) -> dict:
    return game_or_404(game_id).extract(frame_id)


@app.get("/agents")
def agents() -> dict[str, list[str]]:
    return {"agents": sorted(AGENTS)}


@app.post("/xt")
def expected_threat(body: FrameIn) -> dict:
    from objective import evaluate

    try:
        payload = body.model_dump()
        attacking = payload.pop("attacking")
        return evaluate(payload, attacking)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.post("/xfcs")
def expected_first_contact_shot(body: FrameIn) -> dict:
    try:
        from xfcs import score
    except ImportError as exc:
        raise HTTPException(503, "xFCS needs PyTorch in this environment.") from exc
    try:
        payload = body.model_dump()
        attacking = payload.pop("attacking")
        value = score(payload, attacking)
    except FileNotFoundError as exc:
        raise HTTPException(503, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return value


def _step_payload(step: Step) -> dict:
    return {"index": step.index, "actor": step.actor, "frame": asdict(step.frame)}


def _xt_series(history: list[Step]) -> list[float]:
    from objective import evaluate

    values = []
    for step in history:
        payload = asdict(step.frame)
        values.append(float(evaluate(payload, payload.get("attacking"))["total"]))
    return values


def _configure_anneal(agent: Agent, config: AlgoConfig) -> None:
    if not hasattr(agent, "sa_iterations"):
        return
    agent.sa_iterations = config.sa_iterations
    agent.perturbation = config.perturbation
    agent.patience = config.patience


@app.post("/plan")
def plan(body: PlanIn) -> dict:
    """Run every listed matchup on the same frame and return each objective series."""
    frame = body.frame.to_frame()
    results = []
    for index, spec in enumerate(body.experiments):
        if spec.attack.agent not in _ATTACK_AGENTS:
            raise HTTPException(400, f"{spec.attack.agent} is not an attacking agent")
        if spec.defence.agent not in _DEFEND_AGENTS:
            raise HTTPException(400, f"{spec.defence.agent} is not a defending agent")
        if frame.attacking not in {"home", "away"}:
            raise HTTPException(400, "the frame has no attacking team")
        try:
            attack_agent = AGENTS[spec.attack.agent]
            defend_agent = AGENTS[spec.defence.agent]
        except KeyError as exc:
            raise HTTPException(404, f"unknown agent {exc.args[0]}") from exc
        home_agent = attack_agent if frame.attacking == "home" else defend_agent
        away_agent = defend_agent if frame.attacking == "home" else attack_agent
        _configure_anneal(attack_agent, spec.attack)
        _configure_anneal(defend_agent, spec.defence)
        try:
            history = run(home_agent, away_agent, frame, spec.iterations)
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(400, str(exc)) from exc
        series = _xt_series(history)
        results.append(
            {
                "index": index,
                "attack": spec.attack.model_dump(),
                "defence": spec.defence.model_dump(),
                "iterations": spec.iterations,
                "xt": series,
                "final_xt": series[-1],
                "steps": [_step_payload(step) for step in history],
            }
        )
    return {"experiments": results}


@app.post("/run")
def start(body: RunIn) -> dict:
    try:
        home_agent = AGENTS[body.home_agent]
        away_agent = AGENTS[body.away_agent]
    except KeyError as exc:
        raise HTTPException(404, f"unknown agent {exc.args[0]}") from exc
    try:
        history = run(home_agent, away_agent, body.frame.to_frame(), body.iterations)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(400, str(exc)) from exc
    run_id = uuid4().hex
    RUNS[run_id] = history
    return {"id": run_id, "steps": len(history)}


@app.get("/runs/{run_id}")
def frames(run_id: str) -> dict:
    history = RUNS.get(run_id)
    if history is None:
        raise HTTPException(404, "unknown run")
    return {
        "id": run_id,
        "steps": [_step_payload(step) for step in history],
    }


def demo_frame() -> Frame:
    return Frame(
        home=[Player("h1", -10, 0), Player("h2", -8, 6)],
        away=[Player("a1", 10, 0), Player("a2", 8, -6)],
        ball=Ball(0, 0, 0.2),
    )


def main() -> None:
    history = run(AGENTS["static"], AGENTS["static"], demo_frame(), iterations=2)
    for step in history:
        home = ", ".join(f"{p.id}={p.x:.0f}" for p in step.frame.home)
        away = ", ".join(f"{p.id}={p.x:.0f}" for p in step.frame.away)
        print(f"step {step.index} actor={step.actor}  home [{home}]  away [{away}]  ball={step.frame.ball.x}")


if __name__ == "__main__":
    main()
