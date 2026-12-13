"""Sum of expected threat for the attacking team.

Each attacker is placed where they will be one second later. DataBallPy's
open-play xT grid gives the value of that cell. The share of the goal a
defender blocks is still measured, but it is not applied: the metric is the
sum of the raw cell values. Players may overlap; collisions are ignored.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from databallpy.models.utils import get_xt_prediction

from xfcs import rotate_frame

GOAL_WIDTH = 7.32
BODY_RADIUS = 0.5
HORIZON = 1.0
_GRID = np.load(Path(__import__("databallpy").__file__).parent / "models" / "open_play_xT.npy")


def score(frame: dict, attacking: str | None = None) -> dict:
    """xT of every attacker, one second on.

    The goal-mouth fraction is still returned on each player. It does not scale the total.

    Attackers and defenders are both moved by their current velocity for one
    second before the sight lines are drawn. A 180 degree turn puts the
    attacked goal at +x. The corner-flag mirror used by xFCS is left out,
    because this xT grid is not symmetric in y.
    """
    scene = rotate_frame(frame, attacking)
    sign = 1.0 if scene["attacking"] == "home" else -1.0
    length = float(frame["pitch_length"])
    width = float(frame["pitch_width"])
    goal_x = length / 2
    placed = []
    for side in ("home", "away"):
        for player in frame[side]:
            if player.get("x") is None or player.get("y") is None:
                continue
            x = float(player["x"]) + HORIZON * float(player.get("vx") or 0.0)
            y = float(player["y"]) + HORIZON * float(player.get("vy") or 0.0)
            placed.append({
                "side": side,
                "id": str(player["id"]),
                "x": sign * x,
                "y": sign * y,
                "attack": side == scene["attacking"],
            })
    defenders = [player for player in placed if not player["attack"]]
    rows = []
    total = 0.0
    for player in placed:
        if not player["attack"]:
            continue
        # The shipped grid is indexed on a 106 by 68 pitch, with the opponent
        # goal at +53. Scale this pitch onto that frame.
        threat = float(get_xt_prediction(
            player["x"] / goal_x * 53.0,
            player["y"] / (width / 2) * 34.0,
            _GRID,
        ))
        open_goal = _open_goal(player["x"], player["y"], defenders, goal_x)
        # value = threat * open_goal
        value = threat
        total += value
        rows.append({
            "side": player["side"],
            "id": player["id"],
            "attack": True,
            "xt": threat,
            "open": open_goal,
            "value": value,
        })
    rows.sort(key=lambda row: row["value"], reverse=True)
    return {"xt": total, "players": rows}


def _open_goal(x: float, y: float, defenders: list[dict], goal_x: float) -> float:
    """Share of the goal mouth whose sight line misses every defender."""
    if x >= goal_x - 1e-6:
        return 0.0
    half = GOAL_WIDTH / 2
    blocked: list[tuple[float, float]] = []
    for defender in defenders:
        interval = _blocked(x, y, defender["x"], defender["y"], goal_x, -half, half)
        if interval is not None:
            blocked.append(interval)
    if not blocked:
        return 1.0
    blocked.sort()
    covered = 0.0
    start, end = blocked[0]
    for lo, hi in blocked[1:]:
        if lo > end:
            covered += end - start
            start, end = lo, hi
        else:
            end = max(end, hi)
    covered += end - start
    return max(0.0, 1.0 - covered / GOAL_WIDTH)


def _blocked(
    px: float,
    py: float,
    dx: float,
    dy: float,
    goal_x: float,
    y_min: float,
    y_max: float,
) -> tuple[float, float] | None:
    """The stretch of the goal line hidden by one defender, or nothing."""
    vx, vy = dx - px, dy - py
    dist = math.hypot(vx, vy)
    if dist <= BODY_RADIUS:
        return (y_min, y_max)
    alpha = math.atan2(vy, vx)
    beta = math.asin(BODY_RADIUS / dist)
    hits = []
    for theta in (alpha - beta, alpha + beta):
        cosine = math.cos(theta)
        if cosine <= 1e-9:
            continue
        travel = (goal_x - px) / cosine
        if travel <= 0:
            continue
        hits.append(py + travel * math.sin(theta))
    if len(hits) < 2:
        return None
    lo, hi = min(hits), max(hits)
    lo = max(lo, y_min)
    hi = min(hi, y_max)
    if hi <= lo:
        return None
    return (lo, hi)
