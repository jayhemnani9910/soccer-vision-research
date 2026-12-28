"""Command line: soccer-vision analyze, show, events, clips, export."""

import argparse
import contextlib
import sqlite3
import sys
from pathlib import Path


def clock(seconds: float) -> str:
    minutes, seconds = divmod(round(seconds, 1), 60)
    return f"{int(minutes):02d}:{seconds:04.1f}"


def _analyze(args) -> None:
    from .analyze import analyze
    from .draw import draw
    from .store import ANNOTATED, CLIPS, alone
    from .video import check_source

    check_source(args.source)
    out = Path(args.out)
    with alone(out):
        match, path = analyze(args.source, out, args.start, args.duration, args.device, args.quick)
        if not args.no_video:
            print("drawing ...", flush=True)
            draw(match, path.with_name(ANNOTATED))
    print()
    _show(argparse.Namespace(result=path))
    print(f"\nSaved in {out}")
    if (out / CLIPS).is_dir():
        print(f"{out / CLIPS} still holds clips of an earlier result")


def _show(args) -> None:
    from .store import open_result, read_info

    db = open_result(args.result)
    info = read_info(db)
    frames = max(1, info["frames"])
    print(f"Video     {info['source']}")
    print(f"Part      {clock(info['from_s'])} to {clock(info['to_s'])}, {info['frames']} frames, {_count(db, 'cuts')} camera cuts")
    print(f"Ball      seen in {info['frames_with_ball'] / frames:.0%} of frames")
    print(f"Pitch     placed in {info['frames_with_pitch'] / frames:.0%} of frames")
    at_ball = info["frames_at_ball"]
    known = sum(at_ball.values())
    for team, colour in (info["shirts"] or {}).items():
        tracks = db.execute("SELECT count(*) FROM players WHERE team = ?", (team,)).fetchone()[0]
        share = f", at the ball in {at_ball[team]} of {known} frames ({at_ball[team] / known:.0%})" if known else ""
        print(f"Team {team}    shirt {colour}, {tracks} tracks{share}")
        numbers = db.execute("SELECT DISTINCT shirt_number FROM players WHERE team = ? AND shirt_number > 0 ORDER BY 1", (team,)).fetchall()
        if numbers:
            print(f"          numbers read: {', '.join(str(n) for n, in numbers)}")
    counts = db.execute("SELECT event, count(*), sum(team = 'A'), sum(team = 'B') FROM events GROUP BY event ORDER BY 2 DESC, event").fetchall()
    for i, (event, n, a, b) in enumerate(counts or [("none", 0, 0, 0)]):
        of = f"{n:>4} {event:<12}A {a or 0:>4}   B {b or 0:>4}" if n else event  # the rest is by a team that could not be told
        print(f"{'' if i else 'Events':<10}{of}")
    for note in info["notes"]:
        print(f"Note      {note}")


def _count(db, table: str) -> int:
    return db.execute(f"SELECT count(*) FROM {table}").fetchone()[0]


def _find_events(db, args) -> list:
    query = "SELECT events.*, shirt_number FROM events LEFT JOIN players USING (player) WHERE score >= ?"
    values = [args.min_score]
    if args.type:
        query += f" AND event IN ({', '.join('?' * len(args.type))})"
        values += args.type
    if args.team:
        query += " AND events.team = ?"
        values.append(args.team)
    found = db.execute(query + " ORDER BY time", values).fetchall()
    everyone = len(found)
    unread = sum(e["shirt_number"] is None for e in found)
    if args.number is not None:
        found = [e for e in found if e["shirt_number"] == args.number]
    if not found:
        print("no such events", file=sys.stderr)
    if args.number is not None and unread:
        print(f"{unread} of the {everyone} events to choose from have no shirt number, so some can be missing", file=sys.stderr)
    return found


def _events(args) -> None:
    from .store import open_result

    for e in _find_events(open_result(args.result), args):
        who = f"{e['team'] or '-'}{e['player'] or ''}{' #' + str(e['shirt_number']) if e['shirt_number'] else ''}"
        where = "" if e["pitch_x"] is None else f"{e['pitch_x']:6.1f} {e['pitch_y']:6.1f} m"
        print(f"{clock(e['time'])}  {e['event']:<10} {who:<10} {e['score']:.2f}  {where}".rstrip())


def _clips(args) -> None:
    import cv2

    from .clips import cut_clips
    from .store import CLIPS, alone, open_result

    if args.before < 0 or args.after <= 0:
        raise ValueError("--before must be 0 or more seconds, --after more than 0")
    open_result(args.result).close()  # says so when there is none
    result = _folder(args.result).resolve()
    # a full path: ffmpeg takes a name like "derby-2:1" for a web address
    folder = Path(args.out).resolve() if args.out else result / CLIPS
    with contextlib.ExitStack() as held:
        if args.drawn:  # a new analysis replaces annotated.mp4
            held.enter_context(alone(result))
        db, video, skipped, mark = _video_of(args)  # says so when it is missing, before a folder is made
        opened = cv2.VideoCapture(str(video))
        if not opened.isOpened():
            raise ValueError(f"Cannot open {video} as a video")
        if not (args.drawn and folder == result):  # other clips would use the same names for unfinished files
            held.enter_context(alone(folder))
        size = int(opened.get(cv2.CAP_PROP_FRAME_WIDTH)), int(opened.get(cv2.CAP_PROP_FRAME_HEIGHT))
        for path in cut_clips(video, size, _find_events(db, args), folder, args.before, args.after, skipped, mark):
            print(path, flush=True)


def _video_of(args) -> tuple[sqlite3.Connection, Path, float, str]:
    """The result, the video to cut, how many seconds are missing at its start, and a mark for the names of the clips."""
    from .store import ANNOTATED, open_result, read_info

    db = open_result(args.result)
    info = read_info(db)
    if args.drawn:
        video = (_folder(args.result) / ANNOTATED).resolve()
        if not video.is_file():
            raise ValueError(f"There is no {ANNOTATED} in the results folder: run analyze again without --no-video")
        return db, video, info["from_s"], "drawn"
    video = Path(args.video).resolve() if args.video else Path(info["video"])
    if not video.is_file():
        raise ValueError(f"The video is no longer at {video}: say where it is with --video")
    if info.get("bytes") not in (None, video.stat().st_size):
        raise ValueError(f"{video} is not the video that was analysed: its size is different")
    return db, video, 0, ""


def _folder(result: str) -> Path:
    path = Path(result)
    return path if path.is_dir() else path.parent


def _export(args) -> None:
    from .store import alone, export, open_result

    open_result(args.result).close()  # says so when there is none
    result = _folder(args.result)
    folder = Path(args.out) if args.out else result / "csv"
    # a new analysis that ends meanwhile would take away some of the tables
    with alone(result) if folder.resolve() == (result / "csv").resolve() else contextlib.nullcontext():
        for path in export(open_result(args.result), folder):
            print(path)


def parser() -> argparse.ArgumentParser:
    from .match import SHOWN

    main = argparse.ArgumentParser(prog="soccer-vision", description="Players, ball, teams and events from a soccer video.")
    commands = main.add_subparsers(required=True, metavar="command")

    p = commands.add_parser("analyze", help="analyse a video file or link")
    p.add_argument("source", help="video file, or a YouTube link")
    p.add_argument("-o", "--out", required=True, help="folder for the results")
    p.add_argument("--start", type=float, default=0, metavar="S", help="start this many seconds in")
    p.add_argument("--duration", type=float, metavar="S", help="stop after this many seconds")
    p.add_argument("--device", help="cuda:0 or cpu (default: the graphics card if there is one)")
    p.add_argument("--quick", action="store_true", help="faster, but finds people and ball less often")
    p.add_argument("--no-video", action="store_true", help="do not write annotated.mp4")
    p.set_defaults(run=_analyze)

    p = commands.add_parser("show", help="summary of a finished analysis")
    p.add_argument("result", help="the results folder")
    p.set_defaults(run=_show)

    which = argparse.ArgumentParser(add_help=False)
    which.add_argument("result", help="the results folder")
    which.add_argument("--type", action="append", choices=sorted(SHOWN), help="only this event; can be repeated")
    which.add_argument("--team", choices=["A", "B"])
    which.add_argument("--number", type=int, metavar="N", help="only by the player with this number on the shirt, where it could be read")
    which.add_argument("--min-score", type=float, default=0, metavar="N", help="only events the model scored this high")

    p = commands.add_parser("events", parents=[which], help="list the events")
    p.set_defaults(run=_events)

    p = commands.add_parser("clips", parents=[which], help="cut the events out of the video, one file each")
    p.add_argument("--before", type=float, default=6, metavar="S", help="seconds before the event (default: 6)")
    p.add_argument("--after", type=float, default=4, metavar="S", help="seconds after it (default: 4)")
    source = p.add_mutually_exclusive_group()
    source.add_argument("--drawn", action="store_true", help="cut them out of annotated.mp4, with the rings and the pitch map")
    source.add_argument("--video", help="where the video is now, if it was moved")
    p.add_argument("-o", "--out", help="folder for the clips (default: clips inside the results folder)")
    p.set_defaults(run=_clips)

    p = commands.add_parser("export", help="write the tables as CSV files")
    p.add_argument("result", help="the results folder")
    p.add_argument("-o", "--out", help="folder for the files (default: csv inside the results folder)")
    p.set_defaults(run=_export)
    return main


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        args.run(args)
    except (ValueError, RuntimeError, OSError) as e:
        print(f"soccer-vision: {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        again = ". The same command goes on where it was, as far as that was saved" if args.run is _analyze else ""
        print(f"soccer-vision: stopped{again}", file=sys.stderr)
        return 130
    except sqlite3.Error as e:
        print(f"soccer-vision: the results could not be read or written ({e})", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
