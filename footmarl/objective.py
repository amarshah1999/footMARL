from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
from databallpy.features.pitch_control import get_team_influence
from databallpy.optimization.objectives import PressureObjective, WeightedPitchControlObjective
from databallpy.optimization.optimization import ObjectiveTerm, ObjectiveType

Side = Literal["home", "away"]
Role = Literal["attack", "defend"]
Pitch = tuple[float, float]

PRESSURE_WEIGHT = -1.0
PITCH_CONTROL_WEIGHT = -1.0


def player_columns(row: pd.Series, side: str | None = None) -> list[str]:
    """Player column ids, such as `home_9`, for one side or both."""
    prefixes = (f"{side}_",) if side else ("home_", "away_")
    return [str(name)[:-2] for name in row.index if str(name).endswith("_x") and str(name).startswith(prefixes)]


def attacking_side(row: pd.Series) -> Side:
    side = row.get("team_possession")
    if side not in ("home", "away"):
        raise ValueError("the frame has no attacking team")
    return side


class OneFrameGame:
    """A row wrapped as the databallpy `Game` its optimisation module expects.

    The packaged objectives and annealer only read `tracking_data`,
    `get_column_ids` and `pitch_dimensions`.
    """

    def __init__(self, row: pd.Series, pitch: Pitch) -> None:
        self.tracking_data = pd.DataFrame([row])
        self.pitch_dimensions = pitch

    @property
    def row(self) -> pd.Series:
        return self.tracking_data.iloc[0]

    def get_column_ids(self, team: str | None = None, **_kwargs) -> list[str]:
        return player_columns(self.row, team)


class PitchControlTerm(WeightedPitchControlObjective):
    """`WeightedPitchControlObjective` assumes a static `attacking_team_influence` attached to the class. 
    Here we only compute it if the attacking positions have changed (i.e. the attacking Agent has moved since the last computation)
    """

    def __init__(self, game: OneFrameGame, row: pd.Series) -> None:
        super().__init__(game, row)
        self._attacking_ids = game.get_column_ids(team=self.attacking_team)
        self._attacking_columns = [
            player + suffix for player in self._attacking_ids for suffix in ("_x", "_y", "_vx", "_vy")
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
    if not player_columns(row, attacking_side(row)):
        raise ValueError("the frame has no attacking players")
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
