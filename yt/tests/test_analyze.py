import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

YT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(YT))
import analyze_youtube_vlm as a  # noqa: E402


@pytest.fixture
def pan_clip(tmp_path):
    """3 s of a textured background sliding sideways, like a camera pan."""
    wide = np.random.default_rng(0).integers(0, 255, (120, 1200, 3), np.uint8)
    path = tmp_path / "pan.avi"
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 25, (160, 120))
    for i in range(75):
        out.write(wide[:, i * 10 : i * 10 + 160].copy())
    out.release()
    return path


@pytest.mark.parametrize("method", ["content-diff", "hist-threshold"])
def test_frame_files_match_scene_ids(pan_clip, tmp_path, method):
    frames = a.extract_frames(pan_clip, tmp_path, scene_change_method=method, fallback_every_n_seconds=1)
    assert len(frames) > 1
    for i, f in enumerate(frames):
        assert f["scene_id"] == i
        assert Path(f["image_path"]).name == f"scene_{i:04d}_frame_{f['frame_idx']:06d}.png"
        assert Path(f["image_path"]).exists()


def test_pan_keeps_a_gap_between_keyframes(pan_clip, tmp_path):
    frames = a.extract_frames(pan_clip, tmp_path)
    times = [f["timestamp_s"] for f in frames]
    assert times == [0.0, 1.0, 2.0]


def test_import_creates_nothing(tmp_path):
    code = f"import sys; sys.path.insert(0, {str(YT)!r}); import analyze_youtube_vlm"
    subprocess.run([sys.executable, "-c", code], cwd=tmp_path, check=True)
    assert list(tmp_path.iterdir()) == []


def test_qwen_prompt_goes_through_the_chat_template(tmp_path):
    from PIL import Image

    Image.new("RGB", (8, 8)).save(tmp_path / "f.png")
    seen = {}

    class Inputs(dict):
        def to(self, device):
            return self

    class Processor:
        def apply_chat_template(self, messages, **kwargs):
            seen["messages"] = messages
            return Inputs(input_ids=np.zeros((1, 3), int))

        def batch_decode(self, ids, **kwargs):
            seen["answer_ids"] = ids.tolist()
            return ["{}"]

    class Model:
        device = "cpu"

        def generate(self, **kwargs):
            return np.array([[0, 0, 0, 7, 8]])

    vlm = a.Qwen2VLBackend.__new__(a.Qwen2VLBackend)
    vlm.processor, vlm.model = Processor(), Model()
    assert a.run_agent(vlm, tmp_path / "f.png", "be careful", "what is this?") == {}

    system, user = seen["messages"]
    assert system["content"] == [{"type": "text", "text": "be careful"}]
    assert [c["type"] for c in user["content"]] == ["text", "image"]
    assert user["content"][1]["image"].size == (8, 8)
    assert seen["answer_ids"] == [[7, 8]]
