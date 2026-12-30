# Changelog

All notable changes to this project are documented here. The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Changed

- The team of a pass is taken from who had the ball in the 2.4 seconds before and after it, not from the last second before alone. A close call names no team and no player.
- `evaluation/score.py` counts passes given to the wrong team (`passes_with_wrong_team`) apart from those given to none.

## [0.2.0] - 2026-12-29

### Added

- `soccer-vision`, one command line tool that finds players, ball, teams, pitch positions and ball events in a match video with ready-made models. Results go to SQLite, CSV and an annotated video.
- Three models look for the ball, and every candidate is weighed by its trail and the people around it. A yellow ball is found too.
- Shirt numbers, read where they are large enough, and joined to players and events.
- `clips` cuts the moments out as short videos with sound, with `--drawn` also with rings and map. `events` and `clips` can be narrowed by type, team, shirt number and score.
- A summary per team in `show`, and the goal a team attacks (`goal_x`) with every event.
- `--quick`: a third to a half less time, for a ball that is found less often.
- A stopped run goes on where it was, with the same result. A link is fetched only once.
- Clear refusals for videos that would give wrong results: a frame rate that changes along the way, recordings joined into one file with a clock that starts again, live streams, playlists. Where ffmpeg can repair the file, the message says how.
- Only one run at a time can write to a folder (not on Windows), and a `match.db` of another program is left alone.
- `evaluation/score.py`, which scores the tool on labelled broadcast clips: people, roles, teams, ball, positions and passes.
- Tests that need no model files, run in CI.
- CONTRIBUTING.md, issue and PR templates.

### Changed

- README rewritten around the tool, with measured numbers only.
- `.gitignore` covers every `.env*` file.

### Removed

- `package/`: the draft player recognition package, its demos, configs and chat transcripts. It had no trained weights, and most demos printed made-up numbers. Issues #8 and #9 were about it.
- `yt/`: the older experiment that had a vision-language model describe keyframes of a YouTube video. The soccer tool does not need it. Issues #5, #6 and #7 were about it.
