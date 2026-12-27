# soccer-vision-research

Give it a soccer match video. It finds the players, their teams, the ball, where they are on the pitch, and passes, shots and other ball events.

Everything runs on your own computer with free, ready-made models. Nothing is uploaded.

```bash
git clone https://github.com/jayhemnani9910/soccer-vision-research
cd soccer-vision-research
pip install -e .
soccer-vision analyze match.mp4 -o out
```

Project page: https://jayhemnani9910.github.io/soccer-vision-research/ (a rendered copy of this README).

## Usage

```bash
soccer-vision analyze match.mp4 -o out                          # a file
soccer-vision analyze "https://www.youtube.com/watch?v=..." -o out   # a link
soccer-vision analyze match.mp4 -o out --start 600 --duration 60     # one minute of it
soccer-vision show out                                          # the summary again
soccer-vision events out --type shot --team A                   # list events
soccer-vision export out                                        # CSV files
```

The folder then holds:

- `annotated.mp4`: the video with players, ball, events and a small pitch map drawn on it.
- `match.db`: SQLite with the tables `players`, `positions`, `ball`, `events`, `cuts` and `info`.
- `steps/`: the slow results, kept so a stopped run goes on where it was. Safe to delete.

You need Python 3.11 or newer. The models (about 800 MB) are downloaded on first use. A graphics card is not required, but without one it is very slow. On a laptop with an RTX 3070, a 4 minute video took about 14 minutes.

## What to expect

Use footage from one main camera high beside the pitch, as on TV. Then:

Scores on labelled match clips are being measured and will be listed here.

What it does not do:

- No names and no shirt numbers. A player number is one track, and a player who leaves the picture comes back with a new number.
- No goals, cards, corners or offsides. A model for those was tried and found none of the goals in the test clips, so it is not included.
- Close-ups and replays are not recognised as such. Events are left out when few people are in view.
- Worn or faint pitch lines mean no pitch positions. `show` says how many frames were placed.
- "Nearest to the ball" is not the official possession figure.

## How it works

1. A YOLO26 football detector finds people in every frame. For the ball, two more models help: one for tiny balls, and WASB, which looks at three frames at once. A yellow ball is noticed at the start and handled.
2. BoT-SORT follows people from frame to frame, starting again at each camera cut.
3. PnLCalib fits a camera to the pitch lines, which turns pixels into metres.
4. Shirt colours split the players into two teams. Broken tracks are joined when team, place and time fit. Goalkeepers and referees are told apart by shirt and place.
5. Every spot that may be the ball is weighed by its scores, by whether it moves like a ball, and by where the players' feet are. The ball is the one path that fits best. Short holes are filled in and marked, and weak stretches are left out.
6. T-DEED spots passes, drives, headers, crosses, throw-ins, free kicks and shots. Each goes to the player at the ball, or to nobody when two are equally near. Many passes are missed, more so on amateur wide-angle video than on TV pictures.

## Older experiment

`yt/` picks keyframes from a video and asks a vision-language model to describe them. It is separate from the tool above. See [yt/README.md](yt/README.md).

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

Copyright (C) 2026 Jay Hemnani. Licensed under the [GNU AGPL v3.0](LICENSE), because the tool is built on [Ultralytics](https://github.com/ultralytics/ultralytics), which is AGPL-3.0. Code under `soccer_vision/vendor/` keeps its own licence: PnLCalib is GPL-2.0-or-later, T-DEED is GPL-3.0, WASB is MIT.

The models are not part of this repository. Each is downloaded from its author:

| Model | Used for | Licence |
|---|---|---|
| [mobadam/football-player-detection](https://huggingface.co/mobadam/football-player-detection) | people and ball | Apache-2.0 on its page, built on AGPL-3.0 Ultralytics |
| [acatorcini/yolov9-soccer-ball](https://huggingface.co/acatorcini/yolov9-soccer-ball) | ball | AGPL-3.0 |
| [WASB](https://github.com/nttcom/WASB-SBDT) by NTT Communications | ball | MIT |
| [PnLCalib](https://github.com/mguti97/PnLCalib) by Marc Gutiérrez-Pérez | pitch lines | CC BY 4.0 |
| [T-DEED](https://github.com/arturxe2/T-DEED) by Artur Xarles | events | none stated for the weights; the code is GPL-3.0 |

One small T-DEED source file comes from [GSF](https://github.com/swathikirans/GSF), which has no licence, so it is downloaded too and not copied here. If the event model or one of the extra ball models cannot be downloaded, everything else still works.

