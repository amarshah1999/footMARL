from __future__ import annotations

import numpy as np
import pandas as pd
from databallpy.features.pitch_control import get_team_influence
from databallpy.optimization.objectives import PressureObjective, WeightedPitchControlObjective
from databallpy.optimization.optimization import ObjectiveTerm, ObjectiveType

from footmarl.core import PLAYER_SUFFIXES, OneFrameGame, Pitch

PRESSURE_WEIGHT = 1.0
PITCH_CONTROL_WEIGHT = 1.0


class PitchControlTerm(WeightedPitchControlObjective):
    """`WeightedPitchControlObjective` assumes a static `attacking_team_influence` attached to the class. 
    Here we only compute it if the attacking positions have changed (i.e. the attacking Agent has moved since the last computation)
    """

    def __init__(self, game: OneFrameGame, row: pd.Series) -> None:
        super().__init__(game, row)
        self._attacking_ids = game.get_column_ids(team=self.attacking_team)
        self._attacking_columns = [
            player + suffix for player in self._attacking_ids for suffix in PLAYER_SUFFIXES
        ]
        self._cached_attacker_positions = row[self._attacking_columns].to_numpy(dtype=float)

    def compute(self, input_frame: pd.Series) -> float:
        attackers = input_frame[self._attacking_columns].to_numpy(dtype=float)
        if not np.array_equal(attackers, self._cached_attacker_positions):
            self.attacking_team_influence = get_team_influence(
                input_frame,
                col_ids=self._attacking_ids,
                grid=self.grid,
                player_ball_distances=None,
            )
            self._cached_attacker_positions = attackers
        return float(super().compute(input_frame))


WeightedTerms = dict[str, tuple[float, ObjectiveTerm]]


def objective_terms(row: pd.Series, pitch: Pitch) -> WeightedTerms:
    """The objective's terms and weights, by name, built for `row`."""
    game = OneFrameGame(row, pitch)
    return {
        "pressure": (PRESSURE_WEIGHT, PressureObjective(game, game.row)),
        "pitch_control": (PITCH_CONTROL_WEIGHT, PitchControlTerm(game, game.row)),
    }


def weighted_sum(terms: WeightedTerms, row: pd.Series) -> float:
    value = 0.0
    for weight, term in terms.values():
        value += weight * float(term.compute(row))
    return value


def total(row: pd.Series, pitch: Pitch) -> float:
    return weighted_sum(objective_terms(row, pitch), row)


class AgentObjective(ObjectiveTerm):
    """The objective of a row minus the objective of `start`, so `start` itself scores 0."""

    def __init__(self, start: pd.Series, pitch: Pitch) -> None:
        super().__init__(computation_type=ObjectiveType.GRID)
        self.terms = objective_terms(start, pitch)
        self.start_value = weighted_sum(self.terms, start)

    def compute(self, input_frame: pd.Series) -> float:
        return weighted_sum(self.terms, input_frame) - self.start_value
