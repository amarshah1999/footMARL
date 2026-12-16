"""Read frames from SkillCorner open-data matches in `data/games/<match id>/`.

Tracking is metres with the origin at the pitch centre. `home_team_side`
gives the direction home attacks in each period; a `right_to_left` period is
rotated 180 degrees so home always attacks towards positive x.

The default frame is Sydney's corner kick: match 1996435, frame 42677.
"""

from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path

FRAME_RATE = 10
DEMO_MATCH_ID = "1996435"
DEMO_CORNER_FRAME_ID = 42677
# Frames before the first contact of a corner that still count as part of it (16 s).
CORNER_LEAD_IN_FRAMES = 160
REPO_ROOT = Path(__file__).resolve().parents[1]
GAMES_DIR = REPO_ROOT / "data" / "games"
INDEX_CACHE_DIR = REPO_ROOT / ".cache" / "frame-index"

_FRAME_ID_PATTERN = re.compile(rb'"frame"\s*:\s*(\d+)')
_PERIOD_PATTERN = re.compile(rb'"period"\s*:\s*(null|\d+)')
_TIMESTAMP_PATTERN = re.compile(r"(\d+):(\d+):(\d+)(?:\.(\d+))?")


def match_clock(timestamp: str | None) -> str | None:
    """`01:02:03.4` as `62:03`."""
    if not timestamp:
        return None
    parsed = _TIMESTAMP_PATTERN.fullmatch(timestamp)
    if parsed is None:
        return timestamp
    hours, minutes, seconds, _fraction = parsed.groups()
    return f"{int(hours) * 60 + int(minutes)}:{int(seconds):02d}"


@dataclass
class RosterEntry:
    side: str
    shirt: str


@dataclass
class Corner:
    first_contact_frame: int
    end_frame: int
    attacking: str


@dataclass
class PossessionPhase:
    start_frame: int
    end_frame: int
    team_in_possession: str


class Match:
    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.tracking_path = next(directory.glob("*_tracking_extrapolated.jsonl"))
        self.info = json.loads(next(directory.glob("*_match.json")).read_text())
        self.id = str(self.info["id"])
        self.home_team = self.info["home_team"]["short_name"]
        self.away_team = self.info["away_team"]["short_name"]
        self.pitch_length = float(self.info["pitch_length"])
        self.pitch_width = float(self.info["pitch_width"])
        self.mirrored_periods = {
            period
            for period, side in enumerate(self.info["home_team_side"], start=1)
            if side == "right_to_left"
        }
        home_team_id = self.info["home_team"]["id"]
        self.roster: dict[int, RosterEntry] = {
            int(player["id"]): RosterEntry(
                "home" if player["team_id"] == home_team_id else "away",
                str(player["number"]),
            )
            for player in self.info["players"]
        }
        self.frame_ids: list[int] = []
        self.line_offsets: list[int] = []
        self.periods: list[int | None] = []
        self.position_of: dict[int, int] = {}
        self._corners: list[Corner] | None = None
        self._phases: list[PossessionPhase] | None = None
        if not self._load_cached_index():
            self._build_frame_index()
            self._save_cached_index()

    def _build_frame_index(self) -> None:
        """Record the byte offset, frame id and period of every line in the tracking file."""
        with self.tracking_path.open("rb") as handle:
            while True:
                offset = handle.tell()
                line = handle.readline()
                if not line:
                    break
                frame_match = _FRAME_ID_PATTERN.search(line)
                if frame_match is None:
                    continue
                frame_id = int(frame_match.group(1))
                if frame_id in self.position_of:
                    raise ValueError(f"duplicate frame {frame_id} in {self.tracking_path.name}")
                period_match = _PERIOD_PATTERN.search(line)
                period = None
                if period_match and period_match.group(1) != b"null":
                    period = int(period_match.group(1))
                self.position_of[frame_id] = len(self.frame_ids)
                self.frame_ids.append(frame_id)
                self.line_offsets.append(offset)
                self.periods.append(period)

    @property
    def _index_cache_path(self) -> Path:
        return INDEX_CACHE_DIR / f"{self.id}.json"

    def _load_cached_index(self) -> bool:
        cache = self._index_cache_path
        if not cache.exists():
            return False
        stat = self.tracking_path.stat()
        try:
            cached = json.loads(cache.read_text())
        except json.JSONDecodeError:
            return False
        if cached.get("size") != stat.st_size or cached.get("mtime_ns") != stat.st_mtime_ns:
            return False
        self.frame_ids = cached["ids"]
        self.line_offsets = cached["offsets"]
        self.periods = cached["periods"]
        self.position_of = {frame_id: position for position, frame_id in enumerate(self.frame_ids)}
        return True

    def _save_cached_index(self) -> None:
        stat = self.tracking_path.stat()
        cache = self._index_cache_path
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps({
            "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
            "ids": self.frame_ids,
            "offsets": self.line_offsets,
            "periods": self.periods,
        }))

    @property
    def label(self) -> str:
        return f"{self.home_team} v {self.away_team}"

    @property
    def _has_demo_corner(self) -> bool:
        return self.id == DEMO_MATCH_ID and DEMO_CORNER_FRAME_ID in self.position_of

    @property
    def default_frame_id(self) -> int:
        if self._has_demo_corner:
            return DEMO_CORNER_FRAME_ID
        return self.frame_ids[len(self.frame_ids) // 2]

    def summary(self) -> dict:
        period_spans: list[dict] = []
        for frame_id, period in zip(self.frame_ids, self.periods):
            if period is None:
                continue
            if not period_spans or period_spans[-1]["id"] != period:
                period_spans.append({"id": period, "minFrame": frame_id, "maxFrame": frame_id})
            else:
                period_spans[-1]["maxFrame"] = frame_id
        return {
            "id": self.id,
            "label": self.label,
            "date": self.info["date_time"][:10],
            "homeTeam": self.home_team,
            "awayTeam": self.away_team,
            "frameRate": FRAME_RATE,
            "minFrame": self.frame_ids[0],
            "maxFrame": self.frame_ids[-1],
            "defaultFrameId": self.default_frame_id,
            "pitch": {"length": self.pitch_length, "width": self.pitch_width},
            "periods": period_spans,
            "markers": (
                [{"frameId": DEMO_CORNER_FRAME_ID, "label": "Corner kick"}] if self._has_demo_corner else []
            ),
        }

    def _nearest_position(self, frame_id: int) -> int:
        """Position of `frame_id`, or of the closest frame id when it is missing."""
        if frame_id in self.position_of:
            return self.position_of[frame_id]
        ids = self.frame_ids
        low, high = 0, len(ids)
        while low < high:
            middle = (low + high) // 2
            if ids[middle] < frame_id:
                low = middle + 1
            else:
                high = middle
        if low <= 0:
            return 0
        if low >= len(ids):
            return len(ids) - 1
        before = low - 1
        if frame_id - ids[before] <= ids[low] - frame_id:
            return before
        return low

    def _read_line_at(self, position: int) -> dict:
        with self.tracking_path.open("rb") as handle:
            handle.seek(self.line_offsets[position])
            return json.loads(handle.readline())

    def attacking_side(self, frame_id: int) -> str | None:
        """The team taking the corner that covers this frame, else the team in possession.

        A corner covers the frames from `CORNER_LEAD_IN_FRAMES` before its first
        contact to the end of that possession. When several cover a frame, the
        nearest first contact at or after the frame wins. Outside corners, the
        side comes from SkillCorner's phases of play, and is None between phases.
        """
        if self._corners is None:
            self._corners = self._read_corners()
        covering = [
            corner
            for corner in self._corners
            if corner.first_contact_frame - CORNER_LEAD_IN_FRAMES <= frame_id <= corner.end_frame
        ]
        if not covering:
            return self._team_in_possession(frame_id)
        nearest = min(
            covering,
            key=lambda corner: (corner.first_contact_frame < frame_id, abs(corner.first_contact_frame - frame_id)),
        )
        return nearest.attacking

    def _team_in_possession(self, frame_id: int) -> str | None:
        if self._phases is None:
            self._phases = self._read_phases()
        for phase in self._phases:
            if phase.start_frame <= frame_id <= phase.end_frame:
                return phase.team_in_possession
        return None

    def _read_phases(self) -> list[PossessionPhase]:
        path = self.directory / f"{self.id}_phases_of_play.csv"
        if not path.exists():
            return []
        home_team_id = str(self.info["home_team"]["id"])
        with path.open(newline="") as handle:
            return [
                PossessionPhase(
                    int(row["frame_start"]),
                    int(row["frame_end"]),
                    "home" if row["team_in_possession_id"] == home_team_id else "away",
                )
                for row in csv.DictReader(handle)
                if row["frame_start"] and row["frame_end"] and row["team_in_possession_id"]
            ]

    def _read_corners(self) -> list[Corner]:
        """Corners from the dynamic events.

        A `corner_reception` is won by the team that took the corner. A
        `corner_interception` is won by the defending team.
        """
        path = self.directory / f"{self.id}_dynamic_events.csv"
        if not path.exists():
            return []
        home_team_id = str(self.info["home_team"]["id"])
        corners: list[Corner] = []
        with path.open(newline="") as handle:
            for row in csv.DictReader(handle):
                if row["event_type"] != "player_possession":
                    continue
                start_type = row["start_type"]
                if start_type not in {"corner_reception", "corner_interception"}:
                    continue
                possessor = "home" if row["team_id"] == home_team_id else "away"
                if start_type == "corner_reception":
                    attacking = possessor
                else:
                    attacking = "away" if possessor == "home" else "home"
                first_contact = int(row["frame_start"])
                end = int(row["frame_end"] or first_contact)
                corners.append(Corner(first_contact, max(first_contact, end), attacking))
        return corners

    def extract(self, frame_id: int) -> dict:
        """The tracking frame nearest `frame_id`, with velocities from the previous frame."""
        position = self._nearest_position(frame_id)
        raw = self._read_line_at(position)
        period = self.periods[position]
        orientation = -1.0 if period in self.mirrored_periods else 1.0

        has_previous = position > 0 and self.periods[position - 1] == period
        previous_by_id: dict[int, dict] = {}
        seconds_since_previous = None
        if has_previous:
            previous = self._read_line_at(position - 1)
            previous_by_id = {int(player["player_id"]): player for player in previous.get("player_data") or []}
            gap = self.frame_ids[position] - self.frame_ids[position - 1]
            seconds_since_previous = gap / FRAME_RATE if gap else None

        home: list[dict] = []
        away: list[dict] = []
        for player in raw.get("player_data") or []:
            if player.get("x") is None or player.get("y") is None:
                continue
            roster_entry = self.roster.get(int(player["player_id"]))
            if roster_entry is None:
                continue
            earlier = previous_by_id.get(int(player["player_id"]))
            vx = vy = 0.0
            if seconds_since_previous and earlier and earlier.get("x") is not None and earlier.get("y") is not None:
                vx = (player["x"] - earlier["x"]) / seconds_since_previous * orientation
                vy = (player["y"] - earlier["y"]) / seconds_since_previous * orientation
            row = {
                "id": roster_entry.shirt,
                "x": round(player["x"] * orientation, 2),
                "y": round(player["y"] * orientation, 2),
                "vx": round(vx, 2),
                "vy": round(vy, 2),
            }
            (home if roster_entry.side == "home" else away).append(row)
        home.sort(key=lambda row: int(row["id"]))
        away.sort(key=lambda row: int(row["id"]))

        raw_ball = raw.get("ball_data") or {}
        ball = None
        if raw_ball.get("x") is not None and raw_ball.get("y") is not None:
            ball = {
                "x": round(raw_ball["x"] * orientation, 2),
                "y": round(raw_ball["y"] * orientation, 2),
                "z": round(float(raw_ball.get("z") or 0.0), 2),
            }

        resolved_id = self.frame_ids[position]
        return {
            "gameId": self.id,
            "frameId": resolved_id,
            "requestedFrameId": frame_id,
            "period": period,
            "timestamp": raw.get("timestamp"),
            "clock": match_clock(raw.get("timestamp")),
            "nextFrameId": self.frame_ids[position + 1] if position + 1 < len(self.frame_ids) else None,
            "prevFrameId": self.frame_ids[position - 1] if position else None,
            "attackingSide": self.attacking_side(resolved_id),
            "frame": {
                "pitch_length": self.pitch_length,
                "pitch_width": self.pitch_width,
                "ball": ball,
                "home": home,
                "away": away,
            },
        }


def load_matches(root: Path = GAMES_DIR) -> dict[str, Match]:
    """Every subdirectory of `root` that has a match file and a tracking file."""
    matches: dict[str, Match] = {}
    if not root.exists():
        return matches
    for directory in sorted(path for path in root.iterdir() if path.is_dir()):
        if not any(directory.glob("*_match.json")) or not any(directory.glob("*_tracking_extrapolated.jsonl")):
            continue
        match = Match(directory)
        matches[match.id] = match
    return matches
