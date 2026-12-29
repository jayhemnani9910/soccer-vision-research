"""Every number in the README's table comes from evaluation/score.py. Here the labels hold mistakes that were counted by hand."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
from conftest import FRAMES

from soccer_vision.match import assemble
from soccer_vision.spot import Hit
from soccer_vision.store import save

spec = importlib.util.spec_from_file_location("score", Path(__file__).parents[1] / "evaluation" / "score.py")
score = importlib.util.module_from_spec(spec)
spec.loader.exec_module(score)


def test_the_figures_are_those_counted_by_hand(clip, fits, squad, tmp_path):
    ball = {n: np.array([[320.0, 300, 0.8]]) for n in range(FRAMES)}
    saved = save(assemble(clip, squad, [], ball, fits, [Hit(2.0, "pass", 0.9), Hit(6.0, "shot", 0.6)]), "x", tmp_path, [])
    # 14 people were found: 13 of them are labelled, and one more who was not found
    standing = {i: (-40 + 3 * i, 5 * i - 15, "left", 1) for i in range(5)}
    standing |= {10 + i: (-25 + 3 * i, 5 * i - 12, "right", 1) for i in range(6)}
    standing |= {20: (-50, 0, "left", 2), 30: (0, 0, None, 3), 99: (40, 20, "right", 1)}
    labels = []
    for n in range(FRAMES):
        for track, (x, y, team, role) in standing.items():
            box = {"x": 16 * x + 945, "y": 16 * y + 460, "w": 30, "h": 80}
            team = "right" if track == 0 else team  # one in the other team
            role = 2 if track == 10 else role  # one in another role
            place = {"x_bottom_middle": x + 6 * (track == 11), "y_bottom_middle": y}  # one 6 metres off
            labels.append({"image_id": n, "track_id": track, "category_id": role, "bbox_image": box, "bbox_pitch": place, "attributes": {"team": team}})
        if n < 150:  # and for the last 50 of these the ball is elsewhere
            labels.append({"image_id": n, "category_id": 4, "bbox_image": {"x": 315 + 100 * (n >= 100), "y": 295, "w": 10, "h": 10}})
    images = [{"image_id": n, "file_name": f"{n + 1:06d}.jpg"} for n in range(FRAMES)]
    info = {"action_class": "Shots on target", "action_position": "16500", "clip_start": "10000"}
    (tmp_path / "Labels-GameState.json").write_text(json.dumps({"info": info, "images": images, "annotations": labels}))

    got = score.score(tmp_path, saved)
    right = {
        "people_recall": 13 / 14, "people_precision": 13 / 14, "role_right": 12 / 13, "team_right": 11 / 12,
        "keeper_boxes": 2 * FRAMES, "keeper_team_right": 2 * FRAMES, "idf1": 13 / 14,
        "ball_frames": 150, "ball_found": 100 / 150, "ball_right_when_shown": 100 / 150, "ball_shown_without_label": 50,
        "placed": 1, "over_5_metres_off": 1 / 13, "passes_reported": 1, "shot_found": True, "shots_elsewhere": 0,
    }
    assert {name: got[name] for name in right} == pytest.approx(right)
    assert got["metres_median"] < 0.1
    assert got["shots"] == [6.0]


@pytest.mark.parametrize("receiver, passes", [("A", [(10 / 25, "A")]), ("B", [])])
def test_a_pass_in_the_labels_reaches_a_team_mate(receiver, passes):
    both = [((100, 100, 130, 180), 1, "player", "A", (0, 0)), ((600, 100, 630, 180), 2, "player", receiver, (0, 0))]
    # it leaves after frame 9, and in frame 10 it is still within reach: 16 pixels away, with a limit of 36
    ball = {n: (115 + 500 * min(max(n - 9, 0) / 16, 1), 180) for n in range(35)}
    assert score.labelled_passes({n: both for n in ball}, ball) == passes
