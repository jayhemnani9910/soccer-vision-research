"""The ready-made models this tool uses: where they come from, their licence, and a pinned hash.

Nothing is redistributed. Each file is downloaded once, from its author, on first use.
"""

import hashlib
import http.client
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path

DRIVE = "https://drive.usercontent.google.com/download?export=download&confirm=t&id="


@dataclass(frozen=True)
class Weight:
    file: str
    url: str
    sha256: str
    licence: str
    source: str


WEIGHTS = {
    "detector": Weight(
        "football-yolo26l.pt",
        "https://huggingface.co/mobadam/football-player-detection/resolve/a004ab8edffed6d80758e652fcae683881c7185d/player_detector.pt",
        "05ee5d6c1ed37d92b0425a4d98cbb656bd71869860615590dbfaae913d75087f",
        "Apache-2.0 on its page; built on Ultralytics YOLO26, which is AGPL-3.0",
        "https://huggingface.co/mobadam/football-player-detection",
    ),
    "small-ball": Weight(
        "yolov9-soccer-ball.pt",
        "https://huggingface.co/acatorcini/yolov9-soccer-ball/resolve/b30df5abc9f3eda4a9d326d953be12b3541a14b4/v9b_best.pt",
        "f953fd3114377265ed872de3d6ebe613647bc48aa858258a68ee1a19f4682b73",
        "AGPL-3.0",
        "https://huggingface.co/acatorcini/yolov9-soccer-ball",
    ),
    "ball-heatmap": Weight(
        "wasb_soccer.pth.tar",
        DRIVE + "1pg0MpMtKZ6ziYEr4oyfKYPOO3hjLw94l",
        "d0369572807c2baf751880d6cdf3cce9fc6283fa8d153f18af6baf4e64d2646c",
        "MIT, NTT Communications Corporation",
        "https://github.com/nttcom/WASB-SBDT",
    ),
    "pitch-points": Weight(
        "pnlcalib-SV_kp.pt",
        "https://github.com/mguti97/PnLCalib/releases/download/v1.0.0/SV_kp",
        "7ea78fa76aaf94976a8eca428d6e3c59697a93430cba1a4603e20284b61f5113",
        "CC BY 4.0, Marc Gutiérrez-Pérez",
        "https://github.com/mguti97/PnLCalib",
    ),
    "pitch-lines": Weight(
        "pnlcalib-SV_lines.pt",
        "https://github.com/mguti97/PnLCalib/releases/download/v1.0.0/SV_lines",
        "d72f4ed71734a2e3df9fa084f666e9b8adaef21bf69bac8952d6d3f970ff7455",
        "CC BY 4.0, Marc Gutiérrez-Pérez",
        "https://github.com/mguti97/PnLCalib",
    ),
    "shirt-numbers": Weight(
        "parseq-bb5792a6.pt",
        "https://github.com/baudm/parseq/releases/download/v1.0.0/parseq-bb5792a6.pt",
        "bb5792a68e367476abca029cbf8699abc805f3d3dc7e57aae45c8ec4f7b7cd00",
        "Apache-2.0, Darwin Bautista",
        "https://github.com/baudm/parseq",
    ),
    "ball-actions": Weight(
        "tdeed-SoccerNetBall_challenge2.pt",
        DRIVE + "1uCWam8EhAXt3z6QQAfhRfzHITUcml438",
        "8624c0a461ac32987a3f82807d1c73a2033c98378100544ec05421d7efb08763",
        "linked from a GPL-3.0 repository; the weights have no licence note of their own",
        "https://github.com/arturxe2/T-DEED",
    ),
    # Code, not weights: a small layer that T-DEED adapted from a repository without a licence,
    # so it is fetched like the weights and not copied into this repository.
    "gate-shift": Weight(
        "tdeed_gsf.py",
        "https://raw.githubusercontent.com/arturxe2/T-DEED/d953b4de8a2ad941c565e1683c5b07255cbe644e/model/impl/gsf.py",
        "e8e6e26f5ba446781cae82cd1162197c8bb7c36d0be97dae4d3730e0c6686733",
        "from a GPL-3.0 repository, adapted from https://github.com/swathikirans/GSF, which has no licence",
        "https://github.com/arturxe2/T-DEED",
    ),
}


class DownloadError(RuntimeError):
    """A model file could not be fetched."""


def cache_dir() -> Path:
    if custom := os.environ.get("SOCCER_VISION_CACHE"):
        return Path(custom)
    return Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "soccer-vision"


def _sha256(path: Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(name: str) -> Path:
    """Path to a model file, downloaded on first use and checked against its pinned hash."""
    w = WEIGHTS[name]
    path = cache_dir() / w.file
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(f"{path.name}.{os.getpid()}.part")
        print(f"Downloading {w.file} from {w.source}")
        try:
            request = urllib.request.Request(w.url, headers={"User-Agent": "soccer-vision"})
            with urllib.request.urlopen(request, timeout=60) as r, open(part, "wb") as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
            if _sha256(part) != w.sha256:
                # a full or moved download page answers with a web page instead of the file
                raise DownloadError(f"{w.url} did not give the expected {w.file}. Get it from {w.source} and save it as {path}")
            part.replace(path)
        except (OSError, http.client.HTTPException) as e:
            raise DownloadError(f"Could not download {w.file} ({e}). Get it from {w.source} and save it as {path}") from e
        finally:
            part.unlink(missing_ok=True)  # also after Ctrl-C: it is large, and the next run would not go on with it
    # .pt files are pickles, so a file that is not the one that was checked is never loaded
    if _sha256(path) != w.sha256:
        raise RuntimeError(f"{path} is not the expected file (wrong sha256). Delete it and try again.")
    return path
