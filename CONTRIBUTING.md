# Contributing

I try to reply to issues within a few days.

## Setup

```bash
git clone https://github.com/jayhemnani9910/soccer-vision-research
cd soccer-vision-research
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]" ruff==0.17.6
pip install -r yt/requirements.txt   # only if you work on yt/
```

A GPU is not needed for the tests. CPU PyTorch is enough.

## Tests and lint

```bash
ruff check --select E9,F63,F7,F82 .
python -m pytest -q
```

The tests use a made-up match with known answers and need no model files. When a change can alter what the tool finds, also run `evaluation/score.py` on labelled clips and put the before and after numbers in the PR.

## Style

Match the code around your change. Keep PRs small and about one thing. Do not add numbers that were not measured.

## Branches and PRs

Branch from `master`, open a PR against `master`, and say what you ran to check it. CI runs lint and the tests on every push.

## Bug reports

Open an issue with the steps, what you expected, what happened, your OS, Python and PyTorch versions, and whether you used a GPU.
