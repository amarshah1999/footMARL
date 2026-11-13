"""footMARL: two agents take turns editing one tracking frame.

Run the demo:

    python footmarl.py

Serve it:

    uvicorn footmarl:app --reload

An agent sees the whole frame and returns the players on its own team.
The runner copies those players back in and leaves the other team and the
ball untouched. Replace PlaceholderAgent.act with a real policy.
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from extract import DEMO_GAME_ID, Game, open_library

Side = Literal["home", "away"]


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


class PlaceholderAgent(Agent):
    """Moves every player on its team by a fixed step. Swap `act` for RL."""

    def __init__(self, name: str, dx: float, dy: float) -> None:
        self.name = name
        self.dx = dx
        self.dy = dy

    def act(self, frame: Frame, side: Side) -> list[Player]:
        return [player.moved(self.dx, self.dy) for player in frame.team(side)]


AGENTS: dict[str, Agent] = {}


def register(agent: Agent) -> Agent:
    AGENTS[agent.name] = agent
    return agent


register(PlaceholderAgent("nudge_home", dx=1.0, dy=0.0))
register(PlaceholderAgent("nudge_away", dx=-1.0, dy=0.0))


def _register_annealers() -> None:
    from agents import build_annealer

    AnnealAgent = build_annealer(Agent)
    register(AnnealAgent("anneal_attack", minimize=False))
    register(AnnealAgent("anneal_defend", minimize=True))


_register_annealers()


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


def run(home_agent: Agent, away_agent: Agent, frame: Frame, iterations: int) -> list[Step]:
    """Home moves, then away sees that frame and moves. Repeat `iterations` times."""
    if iterations < 1:
        raise ValueError("iterations must be at least 1")
    current = copy.deepcopy(frame)
    history = [Step(index=0, actor=None, frame=copy.deepcopy(current))]
    for turn in range(1, iterations + 1):
        current = apply_team(current, "home", home_agent.act(current, "home"))
        history.append(Step(index=len(history), actor="home", frame=copy.deepcopy(current)))
        current = apply_team(current, "away", away_agent.act(current, "away"))
        history.append(Step(index=len(history), actor="away", frame=copy.deepcopy(current)))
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
        )


class RunIn(BaseModel):
    home_agent: str
    away_agent: str
    iterations: int = Field(ge=1, le=200)
    frame: FrameIn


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


@app.post("/run")
def start(body: RunIn) -> dict:
    try:
        home_agent = AGENTS[body.home_agent]
        away_agent = AGENTS[body.away_agent]
    except KeyError as exc:
        raise HTTPException(404, f"unknown agent {exc.args[0]}") from exc
    history = run(home_agent, away_agent, body.frame.to_frame(), body.iterations)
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
        "steps": [
            {"index": step.index, "actor": step.actor, "frame": asdict(step.frame)}
            for step in history
        ],
    }


def demo_frame() -> Frame:
    return Frame(
        home=[Player("h1", -10, 0), Player("h2", -8, 6)],
        away=[Player("a1", 10, 0), Player("a2", 8, -6)],
        ball=Ball(0, 0, 0.2),
    )


def main() -> None:
    history = run(AGENTS["nudge_home"], AGENTS["nudge_away"], demo_frame(), iterations=2)
    for step in history:
        home = ", ".join(f"{p.id}={p.x:.0f}" for p in step.frame.home)
        away = ", ".join(f"{p.id}={p.x:.0f}" for p in step.frame.away)
        print(f"step {step.index} actor={step.actor}  home [{home}]  away [{away}]  ball={step.frame.ball.x}")


if __name__ == "__main__":
    main()
