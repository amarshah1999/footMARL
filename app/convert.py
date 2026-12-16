"""The web UI's JSON frame, and its conversion to and from a databallpy tracking row."""

from __future__ import annotations

from typing import Literal

import pandas as pd
from pydantic import BaseModel

from footmarl.objective import Pitch, player_columns

SIDES = ("home", "away")


class PlayerJSON(BaseModel):
    id: str
    """Shirt number."""
    x: float
    y: float
    vx: float = 0.0
    vy: float = 0.0


class BallJSON(BaseModel):
    x: float
    y: float
    z: float = 0.0


class FrameJSON(BaseModel):
    home: list[PlayerJSON]
    away: list[PlayerJSON]
    ball: BallJSON
    pitch_length: float = 105.0
    pitch_width: float = 68.0
    attacking: Literal["home", "away"] | None = None


def to_row(frame: FrameJSON) -> tuple[pd.Series, Pitch]:
    """The frame as a tracking row with `<side>_<shirt>` player columns."""
    values: dict[str, object] = {
        "ball_x": frame.ball.x,
        "ball_y": frame.ball.y,
        "ball_z": frame.ball.z,
        "team_possession": frame.attacking,
    }
    for side in SIDES:
        seen: set[str] = set()
        for player in getattr(frame, side):
            if not player.id.isdigit() or player.id in seen:
                raise ValueError(f"{side} player ids must be unique shirt numbers, got {player.id!r}")
            seen.add(player.id)
            column = f"{side}_{player.id}"
            values.update({
                column + "_x": player.x,
                column + "_y": player.y,
                column + "_vx": player.vx,
                column + "_vy": player.vy,
            })
    return pd.Series(values), (frame.pitch_length, frame.pitch_width)


def to_json(row: pd.Series, pitch: Pitch) -> dict:
    possession = row.get("team_possession")
    frame: dict = {
        "pitch_length": pitch[0],
        "pitch_width": pitch[1],
        "attacking": possession if possession in SIDES else None,
        "ball": {"x": float(row["ball_x"]), "y": float(row["ball_y"]), "z": float(row.get("ball_z", 0.0))},
    }
    for side in SIDES:
        frame[side] = [
            {
                "id": column.removeprefix(f"{side}_"),
                "x": float(row[column + "_x"]),
                "y": float(row[column + "_y"]),
                "vx": float(row[column + "_vx"]),
                "vy": float(row[column + "_vy"]),
            }
            for column in player_columns(row, side)
        ]
    return frame
