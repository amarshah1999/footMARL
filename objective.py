"""The quantity the annealer and the charts optimise.

Shot quality is the sum of raw xT. Defensive pressure is the mean DataBallPy
pressure on the attackers. Pitch control is DataBallPy's weighted pitch
control: positive when the defending team holds more of the high-threat
space. The objective adds pressure at PRESSURE_WEIGHT and pitch control at
PITCH_CONTROL_WEIGHT. Both weights are negative, so the attacker, who
maximises the total, reduces them, and the defender, who minimises the
total, increases them.
"""

from __future__ import annotations

import pandas as pd
from databallpy.features.pitch_control import get_team_influence
from databallpy.optimization.objectives import WeightedPitchControlObjective
from databallpy.schemas.tracking_data import TrackingData

PRESSURE_WEIGHT = -0.1
PITCH_CONTROL_WEIGHT = -0.1


def evaluate(frame: dict, attacking: str | None) -> dict:
    from xt import score

    scored = score(frame, attacking)
    shot = float(scored["xt"])
    pressed = pressure(frame, attacking)
    control = pitch_control(frame, attacking)
    return {
        "shot": shot,
        "pressure": pressed,
        "weight": PRESSURE_WEIGHT,
        "pitch": control,
        "pitch_weight": PITCH_CONTROL_WEIGHT,
        "total": shot + PRESSURE_WEIGHT * pressed + PITCH_CONTROL_WEIGHT * control,
        "players": scored["players"],
    }


def pressure(frame: dict, attacking: str | None) -> float:
    """Mean pressure on the attacking players. Zero when that team is unknown."""
    if attacking not in ("home", "away"):
        return 0.0
    row: dict[str, float] = {}
    for side in ("home", "away"):
        used: set[int] = set()
        for player in frame[side]:
            if player.get("x") is None or player.get("y") is None:
                continue
            jersey = _jersey(str(player["id"]), used)
            used.add(jersey)
            row[f"{side}_{jersey}_x"] = float(player["x"])
            row[f"{side}_{jersey}_y"] = float(player["y"])
    return pressure_on_row(
        pd.Series(row),
        attacking,
        (float(frame["pitch_length"]), float(frame["pitch_width"])),
    )


def pressure_on_row(row: pd.Series, attacking: str, pitch: tuple[float, float]) -> float:
    """Mean ``TrackingData.get_pressure_on_player`` over one team's players."""
    coords: dict[str, float] = {}
    targets: list[str] = []
    for key in row.index:
        name = str(key)
        if not name.endswith("_x"):
            continue
        column = name[:-2]
        if not (column.startswith("home_") or column.startswith("away_")):
            continue
        y = row.get(column + "_y")
        x = row[key]
        if pd.isna(x) or pd.isna(y):
            continue
        coords[column + "_x"] = float(x)
        coords[column + "_y"] = float(y)
        if column.startswith(f"{attacking}_"):
            targets.append(column)
    if not targets:
        return 0.0
    tracking = TrackingData(pd.DataFrame([coords]))
    index = tracking.index[0]
    length, width = pitch
    total = 0.0
    for column in targets:
        total += float(tracking.get_pressure_on_player(index, column, [length, width]))
    return total / len(targets)


class _PitchControl(WeightedPitchControlObjective):
    """WeightedPitchControlObjective with both teams read from the current frame.

    The packaged ``compute`` freezes the attacking influence, because that
    search only moves defenders. Here either team can move, and the score
    stays the same one: higher means the defence controls more threat.
    """

    def __init__(self, game, frame: pd.Series) -> None:
        super().__init__(game, frame)
        self._attacking_ids = game.get_column_ids(team=self.attacking_team)

    def compute(self, input_frame: pd.Series) -> float:
        self.attacking_team_influence = get_team_influence(
            input_frame,
            col_ids=self._attacking_ids,
            grid=self.grid,
            player_ball_distances=None,
        )
        return float(super().compute(input_frame))


class _PitchGame:
    def __init__(self, pitch: tuple[float, float], columns: dict[str, list[str]]) -> None:
        self.pitch_dimensions = pitch
        self._columns = columns

    def get_column_ids(self, team: str | None = None, **_kwargs) -> list[str]:
        if team is None:
            return self._columns["home"] + self._columns["away"]
        return list(self._columns[team])


def pitch_control(frame: dict, attacking: str | None) -> float:
    """Weighted pitch control for one runner frame. Zero without an attacking side."""
    if attacking not in ("home", "away"):
        return 0.0
    row: dict[str, float | str] = {
        "ball_x": float(frame["ball"]["x"]),
        "ball_y": float(frame["ball"]["y"]),
        "team_possession": attacking,
    }
    columns: dict[str, list[str]] = {"home": [], "away": []}
    for side in ("home", "away"):
        used: set[int] = set()
        for player in frame[side]:
            if player.get("x") is None or player.get("y") is None:
                continue
            jersey = _jersey(str(player["id"]), used)
            used.add(jersey)
            column = f"{side}_{jersey}"
            columns[side].append(column)
            row[column + "_x"] = float(player["x"])
            row[column + "_y"] = float(player["y"])
            row[column + "_vx"] = float(player.get("vx") or 0.0)
            row[column + "_vy"] = float(player.get("vy") or 0.0)
    if not columns[attacking]:
        return 0.0
    pitch = (float(frame["pitch_length"]), float(frame["pitch_width"]))
    return pitch_control_on_row(pd.Series(row), _PitchGame(pitch, columns))


def pitch_control_on_row(row: pd.Series, game) -> float:
    """``WeightedPitchControlObjective`` for a tracking row that already has velocities."""
    return _PitchControl(game, row).compute(row)


def _jersey(player_id: str, used: set[int]) -> int:
    if player_id.isdigit():
        number = int(player_id)
        if 0 <= number <= 100 and number not in used:
            return number
    number = 1
    while number in used:
        number += 1
    return number
