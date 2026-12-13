"""Simulated-annealing benchmarks for one tracking frame.

The runner already holds a SkillCorner frame: metres, origin at the pitch
centre, home attacking towards positive x. That one frame is wrapped as a
kloppy ``TrackingDataset`` and passed through ``get_game_from_kloppy``. The
annealer then moves only the acting team. The rest of the match is not loaded.
"""

from __future__ import annotations

import logging
import warnings
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from footmarl import Frame, Player

from databallpy import get_game_from_kloppy
from databallpy.optimization.optimization import (
    Constraint,
    ObjectiveTerm,
    ObjectiveType,
    optimize_tracking_frame,
)
from databallpy.optimization.simulated_annealing import SimulatedAnnealing
from kloppy.domain import (
    BallState,
    DatasetFlag,
    Frame as KloppyFrame,
    Ground,
    Metadata,
    Orientation,
    Period,
    Player as KloppyPlayer,
    PlayerData,
    Point,
    Point3D,
    Provider,
    SkillCornerCoordinateSystem,
    Team,
    TrackingDataset,
)

# The packaged annealer maximises, starts its best score at 0, and uses a
# temperature schedule built for objectives on the order of 100 points.
# Reporting 100 * (change in the objective) keeps the start at 0 and puts a real
# change on that scale. The defender maximises the drop in that objective.
SCALE = 100.0
ITERATIONS = 1000
# Each proposal moves one player by at most this many metres in x and in y.
PERTURBATION = 0.5
# The library stops when a multiple of this many steps has not improved the best
# score. Its loop is range(1, ITERATIONS), so this check never runs while
# PATIENCE is greater than or equal to ITERATIONS.
PATIENCE = ITERATIONS
VERBOSE = True


class PitchConstraint(Constraint):
    """Reject a step that would leave the pitch."""

    def __init__(self, length: float, width: float) -> None:
        self.half_length = length / 2
        self.half_width = width / 2

    def check(self, proposed_new_frame, player_id) -> bool:
        x = float(proposed_new_frame[player_id + "_x"])
        y = float(proposed_new_frame[player_id + "_y"])
        return abs(x) <= self.half_length and abs(y) <= self.half_width


class ThreatObjective(ObjectiveTerm):
    """Score a proposed frame by how its shot quality moves from the start."""

    def __init__(self, frame: Frame, columns: dict[str, Player], baseline: float, minimize: bool) -> None:
        super().__init__(computation_type=ObjectiveType.PLAYER)
        self.frame = frame
        self.columns = columns
        self.baseline = baseline
        self.sign = -1.0 if minimize else 1.0

    def compute(self, input_frame) -> float:
        from xt import score

        value = score(_payload(self.frame, self.columns, input_frame), self.frame.attacking)["xt"]
        return SCALE * self.sign * (value - self.baseline)


class PressureObjective(ObjectiveTerm):
    """Score a proposed frame by how mean pressure on the attackers moves.

    The annealer weights this at -0.1 against shot quality. Because the defender
    already flips the sign to minimise shot quality, that same flip makes the
    defender maximise pressure.
    """

    def __init__(self, attacking: str, baseline: float, minimize: bool, pitch: tuple[float, float]) -> None:
        super().__init__(computation_type=ObjectiveType.PLAYER)
        self.attacking = attacking
        self.baseline = baseline
        self.sign = -1.0 if minimize else 1.0
        self.pitch = pitch

    def compute(self, input_frame) -> float:
        from objective import pressure_on_row

        value = pressure_on_row(input_frame, self.attacking, self.pitch)
        return SCALE * self.sign * (value - self.baseline)


class PitchControlObjective(ObjectiveTerm):
    """Score a proposed frame by how weighted pitch control moves from the start.

    The DataBallPy score is positive when the defending team holds more of the
    high-threat space. The weight on this term is negative. Combined with the
    sign below, the attacker minimises that score and the defender maximises it.
    """

    def __init__(self, game, baseline: float, minimize: bool) -> None:
        super().__init__(computation_type=ObjectiveType.GRID)
        self.game = game
        self.baseline = baseline
        self.sign = -1.0 if minimize else 1.0

    def compute(self, input_frame) -> float:
        from objective import pitch_control_on_row

        value = pitch_control_on_row(input_frame, self.game)
        return SCALE * self.sign * (value - self.baseline)


def build_annealer(agent_base):
    """Subclass the runner's ``Agent`` once that class exists."""

    class AnnealAgent(agent_base):
        """Move this team with simulated annealing, then return that frame.

        ``minimize`` is false for the attacker (raise the objective) and true
        for the defender (lower it). The search stops at ``ITERATIONS``. The
        decision is the best frame the annealer returns.
        """

        def __init__(self, name: str, minimize: bool) -> None:
            self.name = name
            self.minimize = minimize
            self.sa_iterations = ITERATIONS
            self.perturbation = PERTURBATION
            self.patience = PATIENCE

        def act(self, frame, side):
            from footmarl import Player

            return [
                Player(player.id, x, y, player.vx, player.vy)
                for player, x, y in _search(
                    frame,
                    side,
                    self.minimize,
                    iterations=self.sa_iterations,
                    perturbation=self.perturbation,
                    patience=self.patience,
                )
            ]

    return AnnealAgent


def _search(
    frame,
    side,
    minimize: bool,
    *,
    iterations: int = ITERATIONS,
    perturbation: float = PERTURBATION,
    patience: int = PATIENCE,
):
    columns = _columns(frame)
    # The parameter is named for defenders, but it is just the columns the
    # annealer is allowed to move. Attackers go in the same list.
    defending_players_to_optimize = [column for column in columns if column.startswith(f"{side}_")]
    if not defending_players_to_optimize:
        return []
    game, frame_idx = _game(frame, columns)
    from objective import PITCH_CONTROL_WEIGHT, PRESSURE_WEIGHT, pitch_control_on_row, pressure_on_row
    from xt import score

    tracking = game.tracking_data
    for column, player in columns.items():
        tracking[f"{column}_vx"] = float(player.vx)
        tracking[f"{column}_vy"] = float(player.vy)
    if frame.attacking in {"home", "away"}:
        tracking.loc[frame_idx, "team_possession"] = frame.attacking
    start = tracking.loc[frame_idx]
    payload = _payload(frame, columns, start)
    baseline = score(payload, frame.attacking)["xt"]
    baseline_pressure = pressure_on_row(
        start,
        frame.attacking or "",
        (frame.pitch_length, frame.pitch_width),
    )
    baseline_pitch = (
        pitch_control_on_row(start, game) if frame.attacking in {"home", "away"} else 0.0
    )
    if VERBOSE:
        _enable_anneal_log()
        _log.info(
            "anneal %s %s, %s iterations, patience %s, perturbation %.1fm, shot %.4f, pressure %.3f, pitch %.3f",
            side,
            "minimize" if minimize else "maximize",
            iterations,
            patience,
            perturbation,
            baseline,
            baseline_pressure,
            baseline_pitch,
        )
    terms: list[ObjectiveTerm] = [ThreatObjective(frame, columns, baseline, minimize)]
    weights = [1.0]
    if frame.attacking in {"home", "away"}:
        terms.append(
            PressureObjective(
                frame.attacking,
                baseline_pressure,
                minimize,
                (frame.pitch_length, frame.pitch_width),
            )
        )
        weights.append(PRESSURE_WEIGHT)
        terms.append(PitchControlObjective(game, baseline_pitch, minimize))
        weights.append(PITCH_CONTROL_WEIGHT)
    result = optimize_tracking_frame(
        game=game,
        selected_frame_idx=frame_idx,
        objective_terms=terms,
        weights=weights,
        constraints=[PitchConstraint(frame.pitch_length, frame.pitch_width)],
        algorithm=SimulatedAnnealing,
        defending_players_to_optimize=defending_players_to_optimize,
        num_iterations=iterations,
        patience=patience,
        distance_perturbation=perturbation,
        verbose=VERBOSE,
        random_state=42,
    )
    if VERBOSE:
        _log.info(
            "anneal %s %s finished, best objective %.3f (started at 0)",
            side,
            "minimize" if minimize else "maximize",
            result.best_result,
        )
    best = result.best_frame
    return [
        (
            columns[column],
            float(best[column + "_x"]),
            float(best[column + "_y"]),
        )
        for column in defending_players_to_optimize
    ]


_log = logging.getLogger("footmarl.anneal")


def _enable_anneal_log() -> None:
    """The packaged logger is pinned to CRITICAL, which hides the early-exit warning."""
    packaged = logging.getLogger("databallpy.optimization.simulated_annealing")
    packaged.setLevel(logging.INFO)
    if not any(getattr(handler, "_footmarl_anneal", False) for handler in packaged.handlers):
        handler = logging.StreamHandler()
        handler.setLevel(logging.INFO)
        handler.setFormatter(logging.Formatter("%(levelname)s %(message)s"))
        handler._footmarl_anneal = True  # type: ignore[attr-defined]
        packaged.addHandler(handler)
    if not _log.handlers:
        _log.setLevel(logging.INFO)
        _log.propagate = False
        _log.addHandler(packaged.handlers[-1])


def _columns(frame: Frame) -> dict[str, Player]:
    """Map each databallpy column, such as ``home_10``, to the runner's player."""
    columns: dict[str, Player] = {}
    for side in ("home", "away"):
        used: set[int] = set()
        for player in frame.team(side):
            jersey = _jersey(player.id, used)
            used.add(jersey)
            columns[f"{side}_{jersey}"] = player
    return columns


def _jersey(player_id: str, used: set[int]) -> int:
    if player_id.isdigit():
        number = int(player_id)
        if 0 <= number <= 100 and number not in used:
            return number
    number = 1
    while number in used:
        number += 1
    return number


def _game(frame: Frame, columns: dict[str, Player]) -> tuple[object, int]:
    """One SkillCorner frame, as the databallpy ``Game`` the annealer expects."""
    home = Team(team_id="home", name="Home", ground=Ground.HOME)
    away = Team(team_id="away", name="Away", ground=Ground.AWAY)
    teams = {"home": home, "away": away}
    kloppy_players: dict[str, KloppyPlayer] = {}
    for column, player in columns.items():
        side, jersey = column.split("_", 1)
        kloppy_player = KloppyPlayer(
            player_id=column,
            team=teams[side],
            jersey_no=int(jersey),
            name=column,
            starting=True,
        )
        kloppy_players[column] = kloppy_player
    home.players = [kloppy_players[column] for column in columns if column.startswith("home_")]
    away.players = [kloppy_players[column] for column in columns if column.startswith("away_")]

    period = Period(id=1, start_timestamp=timedelta(0), end_timestamp=timedelta(seconds=1))
    record = KloppyFrame(
        frame_id=1,
        timestamp=timedelta(seconds=0.1),
        statistics=[],
        other_data={},
        ball_coordinates=Point3D(frame.ball.x, frame.ball.y, frame.ball.z),
        ball_owning_team=teams.get(frame.attacking, home),
        ball_state=BallState.ALIVE,
        period=period,
        players_data={
            kloppy_players[column]: PlayerData(coordinates=Point(player.x, player.y))
            for column, player in columns.items()
        },
    )
    coordinate_system = SkillCornerCoordinateSystem(
        pitch_length=frame.pitch_length,
        pitch_width=frame.pitch_width,
    )
    dataset = TrackingDataset(
        records=[record],
        metadata=Metadata(
            periods=[period],
            teams=[home, away],
            coordinate_system=coordinate_system,
            pitch_dimensions=coordinate_system.pitch_dimensions,
            orientation=Orientation.STATIC_HOME_AWAY,
            flags=DatasetFlag.BALL_OWNING_TEAM | DatasetFlag.BALL_STATE,
            provider=Provider.SKILLCORNER,
            frame_rate=10,
            date=datetime(2024, 1, 1, tzinfo=timezone.utc),
            game_id="frame",
        ),
    )
    # A corner is not a kick-off, so databallpy's full-game checks do not apply.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=FutureWarning)
        from databallpy.utils.warnings import DataBallPyWarning

        warnings.simplefilter("ignore", category=DataBallPyWarning)
        game = get_game_from_kloppy(tracking_dataset=dataset, check_game_inputs=False)
    return game, int(game.tracking_data.index[0])


def _payload(frame: Frame, columns: dict[str, Player], row) -> dict:
    home: list[dict] = []
    away: list[dict] = []
    for column, player in columns.items():
        body = {
            "id": player.id,
            "x": float(row[column + "_x"]),
            "y": float(row[column + "_y"]),
            "vx": player.vx,
            "vy": player.vy,
        }
        (home if column.startswith("home_") else away).append(body)
    return {
        "pitch_length": frame.pitch_length,
        "pitch_width": frame.pitch_width,
        "ball": {"x": frame.ball.x, "y": frame.ball.y, "z": frame.ball.z},
        "home": home,
        "away": away,
    }
