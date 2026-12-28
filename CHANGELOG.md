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
- CONTRIBUTING.md, issue and PR templates.

### Changed

- README rewritten around the tool, with measured numbers only.
- `.gitignore` covers every `.env*` file.

### Removed

- `package/`: the draft player recognition package, its demos, configs and chat transcripts. It had no trained weights, and most demos printed made-up numbers. Its last fixes (#8, #9) are in the history.
- `yt/`: the older experiment that had a vision-language model describe keyframes of a YouTube video. The soccer tool does not need it. Its last fixes (#5, #6, #7) are in the history.
