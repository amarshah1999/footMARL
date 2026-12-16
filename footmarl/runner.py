"""Plays an attacking agent against a defending agent on one tracking row."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass

import pandas as pd

from footmarl.agents import Agent
from footmarl.core import PLAYER_SUFFIXES, Pitch, Role, Side, attacking_side, opponent, player_columns
from footmarl.objective import total

log = logging.getLogger("footmarl")


@dataclass
class AgentAction:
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

    def run(self, starting_frame: pd.Series, max_rounds: int) -> list[AgentAction]:
        """Runs max_rounds adversarial iterations per side (attack and defence) then returns a list of all agent actions that were taken"""
        if max_rounds < 1:
            raise ValueError("max_rounds must be at least 1")

        # Assign each role its team and agent.
        attacking = attacking_side(starting_frame)
        sides = {Role.ATTACK: attacking, Role.DEFEND: opponent(attacking)}
        agents = {Role.ATTACK: self.attacker, Role.DEFEND: self.defender}

        # Compute the initial score as an empty agent action so that it logs the starting position.
        row = starting_frame.copy()
        agent_actions = [AgentAction(None, row, self.objective(row, self.pitch))]

        unchanged_rounds = 0
        for round_number in range(1, max_rounds + 1):
            before_round = agent_actions[-1].objective

            # Play the round: the attacker moves, then the defender responds to that row.
            for role in (Role.ATTACK, Role.DEFEND):
                row = self._apply_move(row, agents[role], sides[role])
                agent_actions.append(AgentAction(role, row, self.objective(row, self.pitch)))

            # Stop early once neither move has changed the objective for `quiet_rounds` rounds.
            after_attack, after_defence = agent_actions[-2].objective, agent_actions[-1].objective
            moved = abs(after_attack - before_round) > self.tolerance or abs(after_defence - after_attack) > self.tolerance
            unchanged_rounds = 0 if moved else unchanged_rounds + 1
            if unchanged_rounds >= self.quiet_rounds:
                log.info("stopping after %s rounds; the objective has not moved for %s", round_number, self.quiet_rounds)
                break
        return agent_actions

    def _apply_move(self, row: pd.Series, agent: Agent, side: Side) -> pd.Series:
        """A copy of `row` with only `side`'s players taken from the agent's proposal."""
        proposed = agent.act(row, side, self.pitch)
        moved = row.copy()
        for column in player_columns(row, side):
            for suffix in PLAYER_SUFFIXES:
                moved[column + suffix] = proposed[column + suffix]
        return moved
