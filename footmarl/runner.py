"""Plays an attacking agent against a defending agent on one tracking row."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass

import pandas as pd

from footmarl.agents import Agent
from footmarl.objective import Pitch, Role, attacking_side, player_columns, total

log = logging.getLogger("footmarl")


@dataclass
class Turn:
    mover: Role | None
    """`attack` or `defend` for the agent that just moved; None for the starting row."""
    row: pd.Series
    objective: float


class Runner:
    """Each round the attacker moves its team, then the defender sees that row and moves its team.

    Every row is scored with `objective`. A run stops early after `quiet_rounds`
    consecutive rounds in which neither move changed the objective by more than
    `tolerance`.
    """

    def __init__(
        self,
        attacker: Agent,
        defender: Agent,
        pitch: Pitch,
        *,
        objective: Callable[[pd.Series, Pitch], float] = total,
        tolerance: float = 1e-6,
        quiet_rounds: int = 3,
    ) -> None:
        self.attacker = attacker
        self.defender = defender
        self.pitch = pitch
        self.objective = objective
        self.tolerance = tolerance
        self.quiet_rounds = quiet_rounds

    def run(self, start: pd.Series, max_rounds: int) -> list[Turn]:
        """The starting row, then one turn per move: at most `1 + 2 * max_rounds` turns."""
        if max_rounds < 1:
            raise ValueError("max_rounds must be at least 1")
        attacking = attacking_side(start)
        sides = {"attack": attacking, "defend": "away" if attacking == "home" else "home"}
        agents = {"attack": self.attacker, "defend": self.defender}
        row = start.copy()
        turns = [Turn(None, row, self.objective(row, self.pitch))]
        unchanged_rounds = 0
        for round_number in range(1, max_rounds + 1):
            before_round = turns[-1].objective
            for role in ("attack", "defend"):
                side = sides[role]
                proposed = agents[role].act(row, side, self.pitch)
                row = row.copy()
                for column in player_columns(row, side):
                    for suffix in ("_x", "_y", "_vx", "_vy"):
                        row[column + suffix] = proposed[column + suffix]
                turns.append(Turn(role, row, self.objective(row, self.pitch)))
            after_attack, after_defence = turns[-2].objective, turns[-1].objective
            if abs(after_attack - before_round) > self.tolerance or abs(after_defence - after_attack) > self.tolerance:
                unchanged_rounds = 0
            else:
                unchanged_rounds += 1
            if unchanged_rounds >= self.quiet_rounds:
                log.info("stopping after %s rounds; the objective has not moved for %s", round_number, self.quiet_rounds)
                break
        return turns
