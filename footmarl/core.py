"""The tracking-row vocabulary shared by the objective, the agents and the runner."""

from __future__ import annotations

from enum import StrEnum

import pandas as pd


class Side(StrEnum):
    HOME = "home"
    AWAY = "away"


class Role(StrEnum):
    ATTACK = "attack"
    DEFEND = "defend"


Pitch = tuple[float, float]

PLAYER_SUFFIXES = ("_x", "_y", "_vx", "_vy")


def opponent(side: Side) -> Side:
    return Side.AWAY if side == Side.HOME else Side.HOME


def player_columns(row: pd.Series, side: Side | None = None) -> list[str]:
    """Player column ids, such as `home_9`, for one side or both."""
    prefixes = tuple(f"{s}_" for s in ([side] if side else Side))
    return [str(name)[:-2] for name in row.index if str(name).endswith("_x") and str(name).startswith(prefixes)]


def attacking_side(row: pd.Series) -> Side:
    try:
        return Side(row.get("team_possession"))
    except ValueError:
        raise ValueError("the frame has no attacking team") from None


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

    def get_column_ids(self, team: Side | None = None, **_kwargs) -> list[str]:
        return player_columns(self.row, team)
