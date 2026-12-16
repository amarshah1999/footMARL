"""HTTP API for the web UI.

    uvicorn app.server:app --reload
"""

from __future__ import annotations

from functools import cache
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app import configure_logging
from app.convert import FrameJSON, to_json, to_row
from app.skillcorner import DEMO_MATCH_ID, Match, load_matches
from footmarl import Agent, AnnealingAgent, Runner, StaticAgent, objective_terms
from footmarl.agents import DEFAULT_ITERATIONS, DEFAULT_PATIENCE, DEFAULT_STEP_SIZE_M
from footmarl.objective import Role

configure_logging()
app = FastAPI(title="footMARL")


class AgentConfig(BaseModel):
    kind: Literal["anneal", "static"]
    iterations: int = Field(default=DEFAULT_ITERATIONS, ge=2, le=5000)
    step_size_m: float = Field(default=DEFAULT_STEP_SIZE_M, gt=0, le=10)
    patience: int = Field(default=DEFAULT_PATIENCE, ge=1, le=5000)

    def build(self, role: Role) -> Agent:
        if self.kind == "static":
            return StaticAgent()
        return AnnealingAgent(role, self.iterations, self.step_size_m, self.patience)


class Experiment(BaseModel):
    attack: AgentConfig
    defence: AgentConfig
    rounds: int = Field(ge=1, le=200)


class ExperimentsRequest(BaseModel):
    frame: FrameJSON
    experiments: list[Experiment] = Field(min_length=1, max_length=24)


@cache
def matches() -> dict[str, Match]:
    return load_matches()


def match_or_404(match_id: str) -> Match:
    try:
        return matches()[match_id]
    except KeyError as exc:
        raise HTTPException(404, f"unknown game {match_id}") from exc


@app.get("/games")
def list_games() -> list[dict]:
    ordered = sorted(matches().values(), key=lambda match: (match.id != DEMO_MATCH_ID, match.id))
    return [{"id": match.id, "label": match.label, "defaultFrameId": match.default_frame_id} for match in ordered]


@app.get("/games/{game_id}")
def game_detail(game_id: str) -> dict:
    return match_or_404(game_id).summary()


@app.get("/games/{game_id}/frames/{frame_id}")
def game_frame(game_id: str, frame_id: int) -> dict:
    return match_or_404(game_id).extract(frame_id)


@app.post("/score")
def score_frame(frame: FrameJSON) -> dict:
    """Each objective term's value and weight, and the weighted total."""
    try:
        row, pitch = to_row(frame)
        terms = objective_terms(row, pitch)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    breakdown: dict[str, float] = {"total": 0.0}
    for name, (weight, term) in terms.items():
        value = float(term.compute(row))
        breakdown[name] = value
        breakdown[f"{name}_weight"] = weight
        breakdown["total"] += weight * value
    return breakdown


@app.post("/experiments")
def run_experiments(body: ExperimentsRequest) -> dict:
    """Run every attacker-v-defender matchup from the same frame."""
    attacking = body.frame.attacking
    if attacking is None:
        raise HTTPException(400, "the frame has no attacking team")
    side_of = {"attack": attacking, "defend": "away" if attacking == "home" else "home", None: None}
    try:
        start, pitch = to_row(body.frame)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    results = []
    for index, experiment in enumerate(body.experiments):
        runner = Runner(experiment.attack.build("attack"), experiment.defence.build("defend"), pitch)
        try:
            turns = runner.run(start, experiment.rounds)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        objective = [turn.objective for turn in turns]
        results.append({
            "index": index,
            "attack": experiment.attack.model_dump(),
            "defence": experiment.defence.model_dump(),
            "rounds": experiment.rounds,
            "objective": objective,
            "final_objective": objective[-1],
            "stopped_early": len(turns) < 1 + 2 * experiment.rounds,
            "steps": [
                {
                    "index": turn_index,
                    "actor": side_of[turn.mover],
                    "role": turn.mover,
                    "objective": turn.objective,
                    "frame": to_json(turn.row, pitch),
                }
                for turn_index, turn in enumerate(turns)
            ],
        })
    return {"experiments": results}
