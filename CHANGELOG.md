# Changelog

All notable changes to this project are documented here. The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added

- `soccer-vision`, one command line tool that finds players, ball, teams, pitch positions and ball events in a match video with ready-made models. Results go to SQLite, CSV and an annotated video.
- Three models look for the ball, and every candidate is weighed by its trail and the people around it. A yellow ball is found too.
- `--quick`: about 40% less time, for a ball that is found less often.
- A stopped run goes on where it was, with the same result.
- `evaluation/score.py`, which scores the tool on labelled broadcast clips: people, roles, teams, ball, positions and passes.
- Tests that need no model files, run in CI.
- `yt/`: YouTube video analysis. Downloads a video, picks keyframes with OpenCV, asks a vision-language model (Qwen2-VL or OpenAI) to describe them, and stores the results in SQLite. `query_video.py` searches the database.
- `yt/.env.example`, CONTRIBUTING.md, issue and PR templates.

### Changed

- README rewritten around the tool, with measured numbers only.
- `.gitignore` covers every `.env*` file except `.env.example`.
- `yt/requirements.txt` uses `opencv-python-headless`, so the tool imports on servers without libGL.

### Fixed

- `yt/`: Qwen2-VL now gets the image through its chat template; before, every frame failed.
- `yt/`: `content-diff` keeps a gap between keyframes instead of saving nearly every frame of a pan (#6), frame files are named by scene (#5), importing the module creates no folder (#7).
- `yt/`: the tracker gets the previous frame's scanner report, moved events keep their frame, scene cuts keep their reason, an empty OpenAI reply no longer crashes the run, first frame kept.
- `yt/query_video.py`: object and text queries filter before the limit, and the text query no longer lists frames with no matching text.

### Removed

- `package/`: the draft player recognition package, its demos, configs and chat transcripts. It had no trained weights, and most demos printed made-up numbers. Its last fixes (#8, #9) are in the history.
- `yt/demo_example.py`, whose example link was a placeholder.
