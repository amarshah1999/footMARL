from __future__ import annotations

import logging

import pandas as pd
from databallpy.optimization.optimization import Constraint
from databallpy.optimization.simulated_annealing import SimulatedAnnealing

from footmarl.core import OneFrameGame, Pitch, Role, Side
from footmarl.objective import AgentObjective

DEFAULT_ITERATIONS = 1000
DEFAULT_STEP_SIZE_M = 0.5
# The library checks for a stall every `patience` steps inside range(1, iterations),
# so patience >= iterations disables early stopping.
DEFAULT_PATIENCE = DEFAULT_ITERATIONS

log = logging.getLogger("footmarl.agents")


class Agent:
    """A policy for one team: returns `row` with that team's players moved.

    The runner copies back only `side`'s player columns, so an agent cannot
    move the opponents or the ball.
    """

    def act(self, row: pd.Series, side: Side, pitch: Pitch) -> pd.Series:
        raise NotImplementedError


class StaticAgent(Agent):
    """Leaves its team where it stands, so the opponent plays against a frozen side."""

    def act(self, row: pd.Series, side: Side, pitch: Pitch) -> pd.Series:
        return row


class AnnealingAgent(Agent):
    """Moves its team to maximize the objective (defend) or minimize it (attack).

    Each proposal moves one player by up to `step_size_m` in x and in y. The
    move returned is the best row found within `iterations` proposals.
    """

    def __init__(
        self,
        role: Role,
        iterations: int = DEFAULT_ITERATIONS,
        step_size_m: float = DEFAULT_STEP_SIZE_M,
        patience: int = DEFAULT_PATIENCE,
        *,
        random_state: int = 42,
        verbose: bool = True,
    ) -> None:
        self.role = role
        self.iterations = iterations
        self.step_size_m = step_size_m
        self.patience = patience
        self.random_state = random_state
        self.verbose = verbose

    def act(self, row: pd.Series, side: Side, pitch: Pitch) -> pd.Series:
        game = OneFrameGame(row, pitch)
        log.info(
            "anneal %s %s, %s iterations, patience %s, step %.1fm",
            side, self.role, self.iterations, self.patience, self.step_size_m,
        )
        # The packaged loop starts its best score at 0 and only keeps proposals that
        # beat it, so the objective is measured from the starting row.
        result = SimulatedAnnealing(
            game=game,
            selected_frame_idx=0,
            objective_terms=[AgentObjective(row, pitch)],
            weights=[-1.0 if self.role == Role.ATTACK else 1.0],
            constraints=[_PitchBoundaryConstraint(pitch)],
            # The library names this for defenders, but it is just the columns it may move.
            defending_players_to_optimize=game.get_column_ids(team=side),
            num_iterations=self.iterations,
            patience=self.patience,
            distance_perturbation=self.step_size_m,
            verbose=self.verbose,
            random_state=self.random_state,
        ).run()
        log.info("anneal %s %s finished, best score %.3f (started at 0)", side, self.role, result.best_result)
        return result.best_frame


class _PitchBoundaryConstraint(Constraint):
    def __init__(self, pitch: Pitch) -> None:
        self.half_length = pitch[0] / 2
        self.half_width = pitch[1] / 2

    def check(self, proposed_new_frame, player_id) -> bool:
        x = float(proposed_new_frame[player_id + "_x"])
        y = float(proposed_new_frame[player_id + "_y"])
        return abs(x) <= self.half_length and abs(y) <= self.half_width
