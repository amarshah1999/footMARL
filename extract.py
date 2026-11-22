"""Turn one SkillCorner open-data frame into the footMARL frame.

The tracking file is metres with the origin at the pitch centre (SkillCorner
Open Data README). ``home_team_side`` says which way home attacks in each
period. A ``right_to_left`` period is rotated 180 degrees so home attacks
increasing x, which is the databallpy frame the runner stores.

The default frame is Sydney's corner kick: match 1996435, frame 42677.
"""

from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path

FRAME_RATE = 10
DEMO_GAME_ID = "1996435"
CORNER_FRAME_ID = 42677
CORNER_LOOKBACK = 160
_FRAME_RE = re.compile(rb'"frame"\s*:\s*(\d+)')
_PERIOD_RE = re.compile(rb'"period"\s*:\s*(null|\d+)')
_CLOCK_RE = re.compile(r"(\d+):(\d+):(\d+)(?:\.(\d+))?")


def match_clock(timestamp: str | None) -> str | None:
    if not timestamp:
        return None
    parsed = _CLOCK_RE.fullmatch(timestamp)
    if parsed is None:
        return timestamp
    hours, minutes, seconds, _fraction = parsed.groups()
    total_minutes = int(hours) * 60 + int(minutes)
    return f"{total_minutes}:{int(seconds):02d}"


@dataclass
class RosterPlayer:
    side: str
    shirt: str


class Game:
    def __init__(self, directory: Path) -> None:
        self.directory = directory
        match_path = next(directory.glob("*_match.json"))
        tracking = next(directory.glob("*_tracking_extrapolated.jsonl"))
        self.tracking_path = tracking
        self.match = json.loads(match_path.read_text())
        self.id = str(self.match["id"])
        self.home_team = self.match["home_team"]["short_name"]
        self.away_team = self.match["away_team"]["short_name"]
        self.pitch_length = float(self.match["pitch_length"])
        self.pitch_width = float(self.match["pitch_width"])
        self.flip_periods = {
            period
            for period, side in enumerate(self.match["home_team_side"], start=1)
            if side == "right_to_left"
        }
        home_id = self.match["home_team"]["id"]
        self.roster: dict[int, RosterPlayer] = {}
        for player in self.match["players"]:
            side = "home" if player["team_id"] == home_id else "away"
            self.roster[int(player["id"])] = RosterPlayer(side, str(player["number"]))
        self.ids: list[int] = []
        self.offsets: list[int] = []
        self.periods: list[int | None] = []
        self.index_of: dict[int, int] = {}
        self._corners: list[tuple[int, int, str]] | None = None
        self._index(tracking)

    def _index(self, path: Path) -> None:
        if self._load_index(path):
            return
        with path.open("rb") as handle:
            while True:
                offset = handle.tell()
                line = handle.readline()
                if not line:
                    break
                found = _FRAME_RE.search(line)
                if found is None:
                    continue
                frame_id = int(found.group(1))
                if frame_id in self.index_of:
                    raise ValueError(f"duplicate frame {frame_id} in {path.name}")
                period_match = _PERIOD_RE.search(line)
                period = None
                if period_match and period_match.group(1) != b"null":
                    period = int(period_match.group(1))
                self.index_of[frame_id] = len(self.ids)
                self.ids.append(frame_id)
                self.offsets.append(offset)
                self.periods.append(period)
        self._save_index(path)

    def _index_cache(self) -> Path:
        return Path(__file__).resolve().parent / ".cache" / "frame-index" / f"{self.id}.json"

    def _load_index(self, path: Path) -> bool:
        cache = self._index_cache()
        if not cache.exists():
            return False
        stat = path.stat()
        try:
            payload = json.loads(cache.read_text())
        except json.JSONDecodeError:
            return False
        if payload.get("size") != stat.st_size or payload.get("mtime_ns") != stat.st_mtime_ns:
            return False
        self.ids = payload["ids"]
        self.offsets = payload["offsets"]
        self.periods = payload["periods"]
        self.index_of = {frame_id: index for index, frame_id in enumerate(self.ids)}
        return True

    def _save_index(self, path: Path) -> None:
        stat = path.stat()
        cache = self._index_cache()
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps({
            "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
            "ids": self.ids,
            "offsets": self.offsets,
            "periods": self.periods,
        }))

    @property
    def label(self) -> str:
        return f"{self.home_team} v {self.away_team}"

    @property
    def min_frame(self) -> int:
        return self.ids[0]

    @property
    def max_frame(self) -> int:
        return self.ids[-1]

    @property
    def default_frame_id(self) -> int:
        if self.id == DEMO_GAME_ID and CORNER_FRAME_ID in self.index_of:
            return CORNER_FRAME_ID
        return self.ids[len(self.ids) // 2]

    def summary(self) -> dict:
        spans: list[dict] = []
        for frame_id, period in zip(self.ids, self.periods):
            if period is None:
                continue
            if not spans or spans[-1]["id"] != period:
                spans.append({"id": period, "minFrame": frame_id, "maxFrame": frame_id})
            else:
                spans[-1]["maxFrame"] = frame_id
        return {
            "id": self.id,
            "label": self.label,
            "date": self.match["date_time"][:10],
            "homeTeam": self.home_team,
            "awayTeam": self.away_team,
            "frameRate": FRAME_RATE,
            "minFrame": self.min_frame,
            "maxFrame": self.max_frame,
            "defaultFrameId": self.default_frame_id,
            "pitch": {"length": self.pitch_length, "width": self.pitch_width},
            "periods": spans,
            "markers": (
                [{"frameId": CORNER_FRAME_ID, "label": "Corner kick"}]
                if self.id == DEMO_GAME_ID and CORNER_FRAME_ID in self.index_of
                else []
            ),
        }

    def _nearest(self, frame_id: int) -> int:
        if frame_id in self.index_of:
            return self.index_of[frame_id]
        ids = self.ids
        lo, hi = 0, len(ids)
        while lo < hi:
            mid = (lo + hi) // 2
            if ids[mid] < frame_id:
                lo = mid + 1
            else:
                hi = mid
        if lo <= 0:
            return 0
        if lo >= len(ids):
            return len(ids) - 1
        before = lo - 1
        if frame_id - ids[before] <= ids[lo] - frame_id:
            return before
        return lo

    def _read(self, position: int) -> dict:
        with self.tracking_path.open("rb") as handle:
            handle.seek(self.offsets[position])
            return json.loads(handle.readline())

    def attacking_side(self, frame_id: int) -> str | None:
        """Team taking the corner that covers this frame, or None in open play.

        A ``corner_reception`` is won by the team that took the corner. A
        ``corner_interception`` is won by the other team, so they were defending.
        The window runs from 16 seconds before the first contact through the
        end of that possession.
        """
        if self._corners is None:
            self._corners = self._read_corners()
        covering = [
            (contact, attacking)
            for contact, end, attacking in self._corners
            if contact - CORNER_LOOKBACK <= frame_id <= end
        ]
        if not covering:
            return None
        contact, attacking = min(covering, key=lambda item: (item[0] < frame_id, abs(item[0] - frame_id)))
        return attacking

    def _read_corners(self) -> list[tuple[int, int, str]]:
        path = self.directory / f"{self.id}_dynamic_events.csv"
        if not path.exists():
            return []
        home_id = str(self.match["home_team"]["id"])
        corners: list[tuple[int, int, str]] = []
        with path.open(newline="") as handle:
            for row in csv.DictReader(handle):
                if row["event_type"] != "player_possession":
                    continue
                start_type = row["start_type"]
                if start_type not in {"corner_reception", "corner_interception"}:
                    continue
                possessor = "home" if row["team_id"] == home_id else "away"
                attacking = possessor if start_type == "corner_reception" else (
                    "away" if possessor == "home" else "home"
                )
                contact = int(row["frame_start"])
                end = int(row["frame_end"] or contact)
                corners.append((contact, max(contact, end), attacking))
        return corners

    def extract(self, frame_id: int) -> dict:
        position = self._nearest(frame_id)
        raw = self._read(position)
        period = self.periods[position]
        sign = -1.0 if period in self.flip_periods else 1.0
        previous = self._read(position - 1) if position else None
        prev_period = self.periods[position - 1] if position else None
        same_period = previous is not None and prev_period == period
        prev_by_id = {}
        if same_period:
            prev_by_id = {
                int(player["player_id"]): player
                for player in previous.get("player_data") or []
            }
        gap = self.ids[position] - self.ids[position - 1] if same_period else 0
        dt = gap / FRAME_RATE if gap else None

        home: list[dict] = []
        away: list[dict] = []
        for player in raw.get("player_data") or []:
            if player.get("x") is None or player.get("y") is None:
                continue
            roster = self.roster.get(int(player["player_id"]))
            if roster is None:
                continue
            earlier = prev_by_id.get(int(player["player_id"]))
            vx = vy = 0.0
            if dt and earlier and earlier.get("x") is not None and earlier.get("y") is not None:
                vx = (player["x"] - earlier["x"]) / dt * sign
                vy = (player["y"] - earlier["y"]) / dt * sign
            row = {
                "id": roster.shirt,
                "x": round(player["x"] * sign, 2),
                "y": round(player["y"] * sign, 2),
                "vx": round(vx, 2),
                "vy": round(vy, 2),
            }
            (home if roster.side == "home" else away).append(row)
        home.sort(key=lambda row: int(row["id"]))
        away.sort(key=lambda row: int(row["id"]))

        ball_raw = raw.get("ball_data") or {}
        ball = None
        if ball_raw.get("x") is not None and ball_raw.get("y") is not None:
            ball = {
                "x": round(ball_raw["x"] * sign, 2),
                "y": round(ball_raw["y"] * sign, 2),
                "z": round(float(ball_raw.get("z") or 0.0), 2),
            }

        resolved = self.ids[position]
        return {
            "gameId": self.id,
            "frameId": resolved,
            "requestedFrameId": frame_id,
            "period": period,
            "timestamp": raw.get("timestamp"),
            "clock": match_clock(raw.get("timestamp")),
            "nextFrameId": self.ids[position + 1] if position + 1 < len(self.ids) else None,
            "prevFrameId": self.ids[position - 1] if position else None,
            "attackingSide": self.attacking_side(resolved),
            "frame": {
                "pitch_length": self.pitch_length,
                "pitch_width": self.pitch_width,
                "ball": ball,
                "home": home,
                "away": away,
            },
        }


def open_library(root: Path) -> dict[str, Game]:
    games: dict[str, Game] = {}
    if not root.exists():
        return games
    for directory in sorted(path for path in root.iterdir() if path.is_dir()):
        if not any(directory.glob("*_match.json")):
            continue
        if not any(directory.glob("*_tracking_extrapolated.jsonl")):
            continue
        game = Game(directory)
        games[game.id] = game
    return games
