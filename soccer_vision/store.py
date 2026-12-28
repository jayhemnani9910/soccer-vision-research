"""Save a finished analysis as one SQLite file, and read it back."""

import csv
import json
import os
import sqlite3
from collections.abc import Collection, Iterator
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np

from .detect import ROLES
from .match import Match, frames_at_ball
from .track import rows_by
from .weights import WEIGHTS

try:
    import fcntl
except ImportError:  # Windows
    fcntl = None

FILE = "match.db"
ANNOTATED = "annotated.mp4"
CLIPS = "clips"
TABLES = """
CREATE TABLE info (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE cuts (frame INTEGER, time REAL);
CREATE TABLE players (player INTEGER PRIMARY KEY, role TEXT, team TEXT, shirt_number INTEGER, first_seen REAL, last_seen REAL, frames INTEGER);
CREATE TABLE positions (frame INTEGER, time REAL, player INTEGER, x1 REAL, y1 REAL, x2 REAL, y2 REAL, score REAL,
                        pitch_x REAL, pitch_y REAL);
CREATE TABLE ball (frame INTEGER PRIMARY KEY, time REAL, x REAL, y REAL, seen INTEGER, score REAL,
                   pitch_x REAL, pitch_y REAL, player INTEGER);
CREATE TABLE events (time REAL, event TEXT, score REAL, team TEXT, player INTEGER, pitch_x REAL, pitch_y REAL, goal_x REAL);
"""
EXPORTED = ("players", "positions", "ball", "events", "cuts")


def team_name(team: int) -> str | None:
    return "AB"[team] if team >= 0 else None


def shirt_hex(lab: np.ndarray) -> str:
    b, g, r = cv2.cvtColor(np.uint8([[np.clip(lab, 0, 255)]]), cv2.COLOR_LAB2BGR)[0, 0]
    return f"#{r:02x}{g:02x}{b:02x}"


def _num(value: float, digits: int = 2) -> float | None:
    return None if np.isnan(value) else round(float(value), digits)


def save(match: Match, source: str, folder: Path, notes: list[str], unused: Collection[str] = ()) -> Path:
    """`unused` names the models that had no part in this result."""
    clip, people, ball, fps = match.clip, match.people, match.ball, match.clip.fps
    info = {
        "source": source,
        "video": clip.path,
        "bytes": Path(clip.path).stat().st_size if Path(clip.path).is_file() else None,
        "size": [clip.width, clip.height],
        "fps": fps,
        "from_s": clip.start / fps,
        "to_s": clip.stop / fps,
        "frames": len(clip.numbers),
        "frames_with_pitch": len(match.on_pitch),
        "frames_with_ball": int(ball.seen.sum()),
        "shirts": None if match.colours is None else dict(zip("AB", map(shirt_hex, match.colours))),
        "frames_at_ball": dict(zip("AB", frames_at_ball(match))),
        "notes": notes,
        "models": {name: w.sha256 for name, w in WEIGHTS.items() if name not in unused},
    }

    def holder(n: int) -> int | None:
        player, _ = match.holder.get(n, (-1, -1))
        return player if player >= 0 else None

    path = folder / FILE
    part = folder / (FILE + ".part")
    part.unlink(missing_ok=True)
    db = sqlite3.connect(part)
    with db:
        db.executescript(TABLES)
        db.executemany("INSERT INTO info VALUES (?, ?)", [(k, json.dumps(v)) for k, v in info.items()])
        db.executemany("INSERT INTO cuts VALUES (?, ?)", [(n, n / fps) for n in match.cuts])
        for player, rows in rows_by(people.track).items():
            seen = people.frame[rows]
            row = (player, ROLES[match.role[player]], team_name(match.team[player]), int(match.shirt[player]) or None)
            row += (seen[0] / fps, seen[-1] / fps, len(seen))
            db.execute("INSERT INTO players VALUES (?, ?, ?, ?, ?, ?, ?)", row)
        db.executemany(
            "INSERT INTO positions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                (int(n), n / fps, int(who), *(round(float(v), 1) for v in box), round(float(score), 3), _num(x), _num(y))
                for n, who, box, score, (x, y) in zip(people.frame, people.track, people.box, people.score, match.place)
            ),
        )
        db.executemany(
            "INSERT INTO ball VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                (n, n / fps, round(px, 1), round(py, 1), int(seen), round(score, 3), _num(x), _num(y), holder(n))
                for n, (px, py), seen, score, (x, y) in zip(
                    ball.frame.tolist(), ball.xy.tolist(), ball.seen, ball.score.tolist(), match.ball_place
                )
            ),
        )
        db.executemany(
            "INSERT INTO events VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (round(e.time, 2), e.label, round(e.score, 3), team_name(e.team), e.player if e.player >= 0 else None)
                + (_num(e.x), _num(e.y), _num(e.goal_x))
                for e in match.events
            ],
        )
        db.execute("CREATE INDEX positions_player ON positions (player, frame)")
        db.execute("CREATE INDEX positions_frame ON positions (frame)")
    db.close()
    part.replace(path)
    return path


@contextmanager
def alone(folder: Path) -> Iterator[None]:
    """Two runs writing into one folder would mix their results. The lock goes when the run ends, however it ends."""
    folder.mkdir(parents=True, exist_ok=True)
    if fcntl is None:
        yield
        return
    held = os.open(folder, os.O_RDONLY)
    try:
        try:
            fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError(f"Another run is writing into {folder}: wait for it, or use another folder") from None
        except OSError:
            pass  # some network drives cannot lock
        yield
    finally:
        os.close(held)


def is_result(file: Path) -> bool:
    """Whether this is a match.db of ours. Other programs may use that name too."""
    try:
        db = open_result(file)
        try:
            return "frames_with_ball" in read_info(db)
        finally:
            db.close()
    except (sqlite3.Error, ValueError, TypeError):
        return False


def open_result(folder: str | Path) -> sqlite3.Connection:
    """The saved analysis in a folder (or the match.db file itself), read-only."""
    path = Path(folder)
    path = path / FILE if path.is_dir() else path
    if not path.is_file():
        raise ValueError(f"No analysis at {folder}: run `soccer-vision analyze` first")
    db = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    return db


def read_info(db: sqlite3.Connection) -> dict:
    return {key: json.loads(value) for key, value in db.execute("SELECT key, value FROM info")}


def export(db: sqlite3.Connection, folder: Path) -> list[Path]:
    """One CSV file per table."""
    folder.mkdir(parents=True, exist_ok=True)
    files = []
    for table in EXPORTED:
        rows = db.execute(f"SELECT * FROM {table}")
        files.append(folder / f"{table}.csv")
        with open(files[-1], "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([c[0] for c in rows.description])
            writer.writerows(rows)
    return files
