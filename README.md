# soccer-vision-research

Give it a soccer match video. It finds the players, their teams, the ball, where they are on the pitch, and passes, shots and other ball events.

Everything runs on your own computer with free, ready-made models. Nothing is uploaded.

![Players with team and number, the ball, the current event and a small pitch map drawn on a match video](docs/demo.gif)

*Real output of the tool, not touched up. Video: NK Nafta 1903, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/), via [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:NK_Nafta_1903_-_Kaposv%C3%A1ri_R%C3%A1k%C3%B3czi_3-2.webm), with rings, labels and map added.*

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
soccer-vision analyze match.mp4 -o out --quick                  # faster, finds the ball less often
soccer-vision show out                                          # the summary again: ball and events per team
soccer-vision events out --type shot --team A                   # list events
soccer-vision events out --number 10 --team A                   # those of one shirt number, where it was read
soccer-vision clips out --type shot                             # cut every shot out as a short video
soccer-vision clips out --type shot --drawn                     # the same with rings and map
soccer-vision export out                                        # CSV files
```

The folder then holds:

- `annotated.mp4`: the video with players, ball, events and a small pitch map drawn on it, with its sound.
- `match.db`: SQLite with the tables `players`, `positions`, `ball`, `events`, `cuts` and `info`.
- `steps/`: the slow results, kept so a stopped run goes on where it was. Safe to delete. Delete it first in a folder that someone sent you: these files can run code when `analyze` opens them.

YouTube changes often. If a link stops working, update yt-dlp (`pip install -U yt-dlp`), and install ffmpeg and [Deno](https://deno.com) or Node, which yt-dlp wants for YouTube.

`clips` cuts from the original video, from 6 seconds before an event to 4 after it (`--before`, `--after`), and needs ffmpeg. If you moved the video, say where it is with `--video`. The sound is kept. A video fetched from a link has sound if ffmpeg was there when it was fetched.

Places are in metres from the centre spot, as the main camera sees the pitch: `pitch_x` runs from -52.5 (left goal) to 52.5 (right goal), `pitch_y` from -34 (far side) to 34 (near side). Teams change ends at half-time, so an event also has `goal_x`, the goal its team attacks: a shot was taken `hypot(goal_x - pitch_x, pitch_y)` metres out.

You need Python 3.11 or newer. The models (about 900 MB) are downloaded on first use, to `~/.cache/soccer-vision` or the folder in `SOCCER_VISION_CACHE`. A graphics card is not required, but without one it is very slow and took 8.1 GB of memory in a test. `pip install -c constraints.txt -e .` installs the versions used for the numbers below.

Measured on a laptop with an RTX 3070 (8 GB):

| | Normal | `--quick` |
|---|---|---|
| 4 minutes of video | 8 min 9 s | 5 min 11 s |
| A whole match, 100 minutes | 2 h 39 min | 1 h 14 min, with the download |

The 4 minutes have 25 pictures a second and are the best of two runs, with other work going on on the laptop. The whole match was measured before shirt numbers were read, which took 8 minutes more in a later `--quick` run of the same match. The match is Portugal v Spain 2018, from FIFA's YouTube channel. It used at most 3.9 GB of memory and 6 GB of disk, nearly all of it for the annotated video. The slowest step, finding people and ball, is saved every five minutes of video, the others when they are done: a run stopped by force on the way went on where it was.

## What to expect

Use footage from one main camera high beside the pitch, as on TV.

These are averages over 28 labelled TV clips of 30 seconds, from [SoccerNet Game State Reconstruction](https://github.com/SoccerNet/sn-gamestate). The tool was tuned on 19 of them, and the others are partly from the same matches, so expect less on your video, above all for the ball: see the last two columns. On the 9 clips one early mistake was found and fixed, with the shirts of players in the shade. The three clips of the last column were scored once, when the tool was finished.

| | Normal | `--quick` | Normal, only the 9 clips not used for tuning | Normal, 3 more clips kept for one last test |
|---|---|---|---|---|
| People found | 93% | 92% | 93% | 92% |
| Boxes that are really a person | 95% | 96% | 95% | 94% |
| Right role (player, goalkeeper, referee) | 98% | 98% | 98% | 98% |
| Right team | 97% | 97% | 98% | 97% |
| Right team, goalkeepers only | 83% | 77% | 99% | 96% |
| Following a person (HOTA, 0 to 1) | 0.62 | 0.61 | 0.60 | 0.61 |
| Ball found | 73% | 67% | 64% | 70% |
| Ball in the right spot when shown | 91% | 91% | 87% | 83% |
| People given a place on the pitch | 98% | 98% | 100% | 100% |
| Error of that place, middle value | 0.6 m | 0.6 m | 0.6 m | 0.6 m |
| ... and 9 in 10 are within | 1.6 m | 1.6 m | 1.5 m | 1.7 m |
| Passes reported at the right moment | 51 of 60 | 49 of 60 | 12 of 14 | 10 of 10 |
| ... and for the right team | 41 of 60 | 43 of 60 | 6 of 14 | 4 of 10 |

- Clips differ a lot: the ball was found in 38% to 97% of its frames.
- The passes are not tagged by hand but worked out from the labelled players and ball, so they are the clear ones. The tool reported 139 for these 60.
- Frames where the ball is shown but has no label (286 of them) are not counted.
- **Do not rely on the team of a pass.** It was right for 35 of the 39 passes found in the clips the tool was tuned on, but only for 10 of the 22 in the 12 other clips.
- Shots are missed too: of 22 shots tagged in the 28 clips, 13 were listed, and 1 of 3 in the last three clips. 2 more were listed at moments without a tag.

Measure this table yourself with `evaluation/score.py`. The numbers below it were counted once, by hand or with scripts that are not kept here.

Two whole World Cup matches were run as well with `--quick`, Portugal v Spain and France v Argentina, both 2018. All 13 goals were in the lists of shots, with the right team. Other shots that were missed were not counted. The first match was used to fix how a shot gets its team, the second was new to the tool. The lists had 29 and 30 shots, all with the right team. Some of them are crosses or touches just before the shot; how many was not counted.

Highlights work too. In six videos of 3 to 10 minutes from La Liga, the Bundesliga, the Eredivisie and the Women's Super League, all 64 shots listed have the right team. Three of the six were used to correct mistakes in this, the other three were right at once.

Amateur wide-angle video is harder. On 12 minutes of it, from three [SoccerTrack](https://github.com/AtomScott/SoccerTrack) matches (two were used for tuning), 108 of the 134 reported passes were at a moment tagged by hand, while 313 were played. On 4 minutes of a fourth match, kept for the last test, it was 59 of 73, with 128 played. Of those 167 passes in all, 103 were given to the right team, 29 to the wrong one and 35 to none. Each video is a view cut out of a recording of the whole pitch, so that it follows the ball as a camera would. `--quick` did as well there. In low sun, white shirts seen from their shaded side are sometimes put in the darker team; `show` warns when a team often has more than 11 people.

What it does not do:

- No names. A player is one track, like `A73`, and gets a new one after leaving the picture or a camera cut.
- The number on the shirt (`A73 #10`, `shirt_number` in the table `players`) is only there when it could be read: for 190 of 439 players in 16 clips the tool was tuned on, and 180 of those 190 were right. In two highlights videos that were not used for this, 120 were checked by eye and 115 were right. In a whole match, 1,580 pieces of players' paths got a number, and 37 of those were numbers nobody on the pitch wore. The shape of the digits matters: Portugal's 11 was hardly ever read there, and sometimes taken for a 7. Only 410 of the 1,072 events there, and 5 of the 29 shots, have a number, so `--number` finds some of a player's events, not all; it says how many have none. It takes a few looks at someone's back. A 1 is never given: it was read often and was always half a number or a stripe. Where two players of a team were mixed up, the number can belong to the other one.
- No goals, cards, corners or offsides. A model for those was tried and found none of the goals in the test clips, so it is not included.
- Replays are not recognised as such, but events are left out when few people are in view, as in most replays. In two whole matches, one of about 60 listed shots was a replay.
- Worn or faint pitch lines mean no pitch positions. On TV clips nearly every frame was placed, over two whole matches with their close-ups 63% and 50%, on four amateur videos 72% to 89%, on a ground with faint lines 20%. `show` says how many.
- Metres are for a pitch of 105 x 68 m. On a smaller pitch they are wrong.
- One video at a time: no playlists, no live streams.
- "At the ball" is not the official possession figure.

## How it works

1. A YOLO26 football detector finds people in every frame. For the ball, two more models help: one for tiny balls, and WASB, which looks at three frames at once. They are left out of close-ups, so the ball is often not marked there. A yellow ball is noticed at the start and handled. An orange winter ball will mostly be missed: no real footage was at hand, but a yellow ball painted orange was hardly found.
2. BoT-SORT follows people from frame to frame, starting again at each camera cut.
3. PnLCalib fits a camera to the pitch lines, which turns pixels into metres.
4. PARSeq, a reader for any text, reads the numbers on the shirts. A number counts when several looks agree.
5. Shirt colours split the players into two teams, also when one plays in green. Broken tracks are joined when team, place and time fit. Goalkeepers and referees are told apart by shirt and place. Everyone's path on the pitch is smoothed over half a second, as a box that loses its feet for a moment would make a player jump.
6. Every spot that may be the ball is weighed by its scores, by whether it moves like a ball, and by where the players' feet are. The ball is the one path that fits best. Short holes are filled in and marked, and weak stretches are left out.
7. T-DEED spots passes, drives, headers, crosses, throw-ins, free kicks and shots. A pass goes to the team that had the ball in the seconds before and after it, or to neither when that is a close call, a shot to the team that attacks the goal in view, anything else to the player at the ball, or to nobody when two are equally near. Many passes are missed, more so on amateur wide-angle video than on TV pictures.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

Copyright (C) 2026 Jay Hemnani. Licensed under the [GNU AGPL v3.0](LICENSE), because the tool is built on [Ultralytics](https://github.com/ultralytics/ultralytics), which is AGPL-3.0. Code under `soccer_vision/vendor/` keeps its own licence: PnLCalib is GPL-2.0-or-later, T-DEED is GPL-3.0, WASB is MIT, PARSeq is Apache-2.0.

The models are not part of this repository. Each is downloaded from its author. What the football detector was trained on is not stated by its author:

| Model | Used for | Licence |
|---|---|---|
| [mobadam/football-player-detection](https://huggingface.co/mobadam/football-player-detection) | people and ball | Apache-2.0 on its page, built on AGPL-3.0 Ultralytics |
| [acatorcini/yolov9-soccer-ball](https://huggingface.co/acatorcini/yolov9-soccer-ball) | ball | AGPL-3.0 |
| [WASB](https://github.com/nttcom/WASB-SBDT) by NTT Communications | ball | MIT |
| [PnLCalib](https://github.com/mguti97/PnLCalib) by Marc Gutiérrez-Pérez | pitch lines | CC BY 4.0 |
| [PARSeq](https://github.com/baudm/parseq) by Darwin Bautista | shirt numbers | Apache-2.0 |
| [T-DEED](https://github.com/arturxe2/T-DEED) by Artur Xarles | events | none stated for the weights; the code is GPL-3.0 |

One small T-DEED source file comes from [GSF](https://github.com/swathikirans/GSF), which has no licence, so it is downloaded too and not copied here. If the event model, the number reader or one of the extra ball models cannot be downloaded, everything else still works.

The pitch and event models learned from [SoccerNet](https://www.soccer-net.org) videos. For the pitch model its author allows commercial use, with credit. The page of the event model says nothing about it: ask its author before you use this tool commercially.

