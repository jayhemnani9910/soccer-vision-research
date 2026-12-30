"""Score `soccer-vision analyze` against hand-labelled broadcast clips (SoccerNet Game State Reconstruction).

    python evaluation/score.py CLIPS_FOLDER -o RESULTS_FOLDER SNGS-116 SNGS-118 ...

Each clip folder holds img1/*.jpg and Labels-GameState.json, as in the SoccerNet download
(https://github.com/SoccerNet/sn-gamestate). The clip is made into a video first, then analysed the way
a user would, and only the saved match.db is scored. The clips may not be shared, so they are not here.
"""

import argparse
import json
import subprocess
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from trackers.eval import compute_hota_metrics, compute_identity_metrics

from soccer_vision.analyze import analyze
from soccer_vision.match import PASSES
from soccer_vision.store import open_result, read_info

FPS = 25
ROLES = {1: "player", 2: "goalkeeper", 3: "referee"}
BALL = 4
MIN_IOU = 0.5
BALL_PX = 20  # on a 1920 wide frame
SHOT_S = 2.0  # the clip's own tag is about this exact
PASS_S = 0.5
SHOTS = ("Shots on target", "Shots off target", "Goal", "Penalty")


def read_labels(path: Path):
    """People per frame as (box, track, role, team, metres), ball per frame, and the tagged action."""
    data = json.loads(path.read_text())
    number = {image["image_id"]: int(Path(image["file_name"]).stem) - 1 for image in data["images"]}
    people, ball = defaultdict(list), {}
    for a in data["annotations"]:
        if a["category_id"] not in (*ROLES, BALL):
            continue
        b, n = a["bbox_image"], number[a["image_id"]]
        if a["category_id"] == BALL:
            ball[n] = (b["x"] + b["w"] / 2, b["y"] + b["h"] / 2)
            continue
        place = a.get("bbox_pitch")
        place = (place["x_bottom_middle"], place["y_bottom_middle"]) if place else (np.nan, np.nan)
        team = {"left": "A", "right": "B"}.get(a["attributes"]["team"])
        box = (b["x"], b["y"], b["x"] + b["w"], b["y"] + b["h"])
        people[n].append((box, a["track_id"], ROLES[a["category_id"]], team, place))
    info = data["info"]
    return people, ball, (info["action_class"], (int(info["action_position"]) - int(info["clip_start"])) / 1000), len(number)


def labelled_passes(people, ball) -> list[tuple[float, str]]:
    """(seconds, team) of passes that reached a team-mate, read off the labels: there are no hand-made pass tags.

    One player has the ball for 3 frames or more, it travels, and within 4 seconds another player has it.
    Passes that are cut out, or received where players are too close together to tell, are not in the list.
    """
    held = []
    for n in sorted(ball):
        players = [p for p in people.get(n, []) if p[2] != "referee"]
        if not players:
            continue
        box, xy = np.array([p[0] for p in players]), np.array(ball[n])
        height = box[:, 3] - box[:, 1]
        aside = np.maximum(0, np.maximum(box[:, 0] - xy[0], xy[0] - box[:, 2]))
        distance = np.hypot(aside, box[:, 3] - xy[1]) / height
        order = distance.argsort()
        if distance[order[0]] >= 0.45 or (len(order) > 1 and distance[order[1]] <= 1.3 * distance[order[0]]):
            continue
        _, track, _, team, _ = players[order[0]]
        if held and held[-1]["track"] == track and n - held[-1]["last"] <= 12:
            held[-1].update(last=n, frames=held[-1]["frames"] + 1, left=xy, height=height[order[0]])
        else:
            held.append(dict(track=track, team=team, first=n, last=n, frames=1, came=xy, left=xy, height=height[order[0]]))
    held = [h for h in held if h["frames"] >= 3]
    return [
        (a["last"] / FPS, a["team"])
        for a, b in zip(held, held[1:])
        if a["track"] != b["track"]
        and a["team"] == b["team"]
        and 0.2 <= (b["first"] - a["last"]) / FPS <= 4
        and np.linalg.norm(a["left"] - b["came"]) > 1.25 * a["height"]
    ]


def overlap(a, b) -> np.ndarray:
    a, b = np.array(a, float).reshape(-1, 4), np.array(b, float).reshape(-1, 4)
    low, high = np.maximum(a[:, None, :2], b[None, :, :2]), np.minimum(a[:, None, 2:], b[None, :, 2:])
    shared = np.prod(np.clip(high - low, 0, None), axis=2)
    size_a, size_b = (np.prod(x[:, 2:] - x[:, :2], axis=1) for x in (a, b))
    return shared / (size_a[:, None] + size_b[None] - shared)


def score(folder: Path, result: Path) -> dict:
    people, ball, (action, action_s), frames = read_labels(folder / "Labels-GameState.json")
    db = open_result(result)
    passes = labelled_passes(people, ball)
    # quick mode looks at every second frame, and only those can be judged
    used = range(0, frames, round(frames / read_info(db)["frames"]))
    people = {n: rows for n, rows in people.items() if n in used}
    ball = {n: xy for n, xy in ball.items() if n in used}
    found = defaultdict(list)
    query = "SELECT p.*, role, team FROM positions p JOIN players USING (player) ORDER BY frame"
    for row in db.execute(query):
        found[row["frame"]].append(row)
    pairs, truth_tracks, found_tracks, similar = [], [], [], []
    for n in used:
        truth, mine = people.get(n, []), found.get(n, [])
        iou = overlap([t[0] for t in truth], [(m["x1"], m["y1"], m["x2"], m["y2"]) for m in mine])
        # as many good pairs as possible, then the best overlap among those
        worth = np.where(iou >= MIN_IOU, 1000 + iou, 0)
        pairs += [(truth[i], mine[j]) for i, j in zip(*linear_sum_assignment(-worth)) if iou[i, j] >= MIN_IOU]
        truth_tracks.append(np.array([t[1] for t in truth], int))
        found_tracks.append(np.array([m["player"] for m in mine], int))
        similar.append(iou)
    in_team = [(t, m) for t, m in pairs if t[3]]
    same = [t[3] == m["team"] for t, m in in_team if m["team"]]
    # A and B are only names, so the better of the two ways round counts
    name = {"A": "B", "B": "A", None: None} if same and np.mean(same) < 0.5 else {"A": "A", "B": "B", None: None}
    keepers = [(t, m) for t, m in in_team if t[2] == "goalkeeper"]
    placed = [(t, m) for t, m in pairs if m["pitch_x"] is not None]
    error = np.array([np.hypot(m["pitch_x"] - t[4][0], m["pitch_y"] - t[4][1]) for t, m in placed])
    error = error[~np.isnan(error)]
    limit = BALL_PX * read_info(db)["size"][0] / 1920
    shown = {row["frame"]: (row["x"], row["y"]) for row in db.execute("SELECT frame, x, y FROM ball")}
    both = [n for n in ball if n in shown]
    hits = sum(np.hypot(shown[n][0] - ball[n][0], shown[n][1] - ball[n][1]) <= limit for n in both)
    shots = [row[0] for row in db.execute("SELECT time FROM events WHERE event = 'shot'")]
    kicks = db.execute(f"SELECT time, team FROM events WHERE event IN ({', '.join('?' * len(PASSES))})", PASSES).fetchall()
    apart = np.abs(np.subtract.outer([t for t, _ in passes], [t for t, _ in kicks])).reshape(len(passes), len(kicks))
    # one reported kick can only be one of the passes
    worth = np.where(apart <= PASS_S, 1000 - apart, 0)
    matched = [(i, j) for i, j in zip(*linear_sum_assignment(-worth)) if apart[i, j] <= PASS_S]
    return {
        "people_recall": share(len(pairs), sum(map(len, people.values()))),
        "people_precision": share(len(pairs), sum(map(len, found.values()))),
        "role_right": share(sum(t[2] == m["role"] for t, m in pairs), len(pairs)),
        # a person without a team counts as wrong
        "team_right": share(sum(t[3] == name[m["team"]] for t, m in in_team), len(in_team)),
        "keeper_boxes": len(keepers),
        "keeper_team_right": sum(t[3] == name[m["team"]] for t, m in keepers),
        "hota": compute_hota_metrics(truth_tracks, found_tracks, similar)["HOTA"],
        "idf1": compute_identity_metrics(truth_tracks, found_tracks, similar)["IDF1"],
        "ball_frames": len(ball),
        "ball_found": share(hits, len(ball)),
        "ball_right_when_shown": share(hits, len(both)),
        "ball_shown_without_label": len(shown) - len(both),
        "placed": share(len(placed), len(pairs)),
        "metres_median": np.median(error) if len(error) else None,
        "metres_p90": np.percentile(error, 90) if len(error) else None,
        "over_5_metres_off": share(int((error > 5).sum()), len(error)),
        "passes": len(passes),
        "passes_found": len(matched),
        "passes_with_right_team": sum(name[kicks[j][1]] == passes[i][1] for i, j in matched),
        "passes_with_wrong_team": sum(kicks[j][1] is not None and name[kicks[j][1]] != passes[i][1] for i, j in matched),
        "passes_reported": len(kicks),
        "action": action,
        "action_s": action_s,
        "shots": shots,
        "shot_found": any(abs(s - action_s) <= SHOT_S for s in shots) if action in SHOTS else None,
        "shots_elsewhere": sum(action not in SHOTS or abs(s - action_s) > SHOT_S for s in shots),
    }


def share(part: int, whole: int) -> float | None:
    return part / whole if whole else None


def make_video(folder: Path, path: Path) -> None:
    labels = json.loads((folder / "Labels-GameState.json").read_text())
    missing = [image["file_name"] for image in labels["images"] if not (folder / "img1" / image["file_name"]).is_file()]
    if missing:
        raise SystemExit(f"{folder} lacks {len(missing)} pictures, such as {missing[0]}: extract it again")
    if path.exists():
        return
    part = path.with_name("part." + path.name)
    command = ["ffmpeg", "-v", "error", "-y", "-framerate", str(FPS), "-i", str(folder / "img1" / "%06d.jpg")]
    command += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "16", "-pix_fmt", "yuv420p", str(part)]
    subprocess.run(command, stdin=subprocess.DEVNULL, check=True)
    part.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("clips", type=Path)
    parser.add_argument("names", nargs="+")
    parser.add_argument("-o", "--out", type=Path, required=True)
    parser.add_argument("--quick", action="store_true", help="score the quick mode")
    args = parser.parse_args()
    for name in args.names:
        out = args.out / name
        out.mkdir(parents=True, exist_ok=True)
        make_video(args.clips / name, out / "clip.mp4")
        _, saved = analyze(str(out / "clip.mp4"), out, quick=args.quick)
        result = score(args.clips / name, saved)
        result = {k: round(float(v), 3) if isinstance(v, (float, np.floating)) else v for k, v in result.items()}
        line = json.dumps(result, default=int, allow_nan=False)
        (out / "score.json").write_text(line + "\n")
        print(name, line, flush=True)


if __name__ == "__main__":
    main()
