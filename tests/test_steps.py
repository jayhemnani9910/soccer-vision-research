import hashlib

import pytest

from soccer_vision import weights
from soccer_vision.analyze import Steps
from soccer_vision.video import open_clip


def test_finished_step_is_not_run_again(video, tmp_path):
    runs = []
    work = lambda: runs.append(1) or len(runs)  # noqa: E731
    assert Steps(tmp_path / "s", open_clip(video)).run("pitch", work) == 1
    assert Steps(tmp_path / "s", open_clip(video)).run("pitch", work) == 1
    # another part of the video is other work
    assert Steps(tmp_path / "s", open_clip(video, 1)).run("pitch", work) == 2


def test_broken_step_file_is_done_again(video, tmp_path):
    steps = Steps(tmp_path / "s", open_clip(video))
    (tmp_path / "s" / "pitch.pkl").write_bytes(b"\x80")
    assert steps.run("pitch", lambda: 7) == 7


def test_model_file_must_match_its_hash(monkeypatch, tmp_path):
    monkeypatch.setenv("SOCCER_VISION_CACHE", str(tmp_path))
    good = hashlib.sha256(b"good").hexdigest()
    monkeypatch.setitem(weights.WEIGHTS, "x", weights.Weight("x.pt", "http://localhost:9", good, "", "the author"))
    with pytest.raises(RuntimeError, match="Could not download x.pt"):
        weights.fetch("x")
    (tmp_path / "x.pt").write_bytes(b"bad")
    with pytest.raises(RuntimeError, match="not the expected file"):
        weights.fetch("x")
    (tmp_path / "x.pt").write_bytes(b"good")
    assert weights.fetch("x") == tmp_path / "x.pt"
