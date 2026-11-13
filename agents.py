"""Simulated-annealing benchmarks for one tracking frame.

The runner already holds a SkillCorner frame: metres, origin at the pitch
centre, home attacking towards positive x. That one frame is wrapped as a
kloppy ``TrackingDataset`` and passed through ``get_game_from_kloppy``. The
annealer then moves only the acting team. The rest of the match is not loaded.
"""

from __future__ import annotations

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
# Reporting 100 * (change in xFCS) keeps the start at 0 and puts a real
# xFCS change on that scale. The defender maximises the drop in xFCS.
SCALE = 100.0
ITERATIONS = 200


class PitchConstraint(Constraint):
    """Reject a step that would leave the pitch."""

    def __init__(self, length: float, width: float) -> None:
        self.half_length = length / 2
        self.half_width = width / 2

    def check(self, proposed_new_frame, player_id) -> bool:
        x = float(proposed_new_frame[player_id + "_x"])
        y = float(proposed_new_frame[player_id + "_y"])
        return abs(x) <= self.half_length and abs(y) <= self.half_width


class XfcsObjective(ObjectiveTerm):
    """Score a proposed frame by how its xFCS moves from the start."""

    def __init__(self, frame: Frame, columns: dict[str, Player], baseline: float, minimize: bool) -> None:
        super().__init__(computation_type=ObjectiveType.PLAYER)
        self.frame = frame
        self.columns = columns
        self.baseline = baseline
        self.sign = -1.0 if minimize else 1.0

    def compute(self, input_frame) -> float:
        from xfcs import score

        value = score(_payload(self.frame, self.columns, input_frame))["xfcs"]
        return SCALE * self.sign * (value - self.baseline)


def build_annealer(agent_base):
    """Subclass the runner's ``Agent`` once that class exists."""

    class AnnealAgent(agent_base):
        """Move this team with simulated annealing, then return that frame.

        ``minimize`` is false for the attacker (raise xFCS) and true for the
        defender (lower xFCS). The search stops at ``ITERATIONS``. The decision
        is the best frame the annealer returns.
        """

        def __init__(self, name: str, minimize: bool) -> None:
            self.name = name
            self.minimize = minimize

        def act(self, frame, side):
            from footmarl import Player

            moved = _search(frame, side, self.minimize)
            return [
                Player(player.id, x, y, player.vx, player.vy)
                for player, x, y in moved
            ]

    return AnnealAgent


def _search(frame, side, minimize: bool):
    columns = _columns(frame)
    # The parameter is named for defenders, but it is just the columns the
    # annealer is allowed to move. Attackers go in the same list.
    defending_players_to_optimize = [column for column in columns if column.startswith(f"{side}_")]
    if not defending_players_to_optimize:
        return []
    game, frame_idx = _game(frame, columns)
    from xfcs import score

    baseline = score(_payload(frame, columns, game.tracking_data.loc[frame_idx]))["xfcs"]
    result = optimize_tracking_frame(
        game=game,
        selected_frame_idx=frame_idx,
        objective_terms=[XfcsObjective(frame, columns, baseline, minimize)],
        weights=[1.0],
        constraints=[PitchConstraint(frame.pitch_length, frame.pitch_width)],
        algorithm=SimulatedAnnealing,
        defending_players_to_optimize=defending_players_to_optimize,
        num_iterations=ITERATIONS,
        patience=ITERATIONS,
        verbose=False,
        random_state=42,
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
        ball_owning_team=home,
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
