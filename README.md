[README.md](https://github.com/user-attachments/files/36533181/README.md)
# FB-qSQ — Reconstructing Off-Ball Shot Quality from Tracking Data

> PySport Analytics Cup 2026 · Basketball track · **Team Zp3**
> [▶ 3-minute submission video](https://youtu.be/KS4HT6_E6Dc) · [MIT License](LICENSE.md)

**What we did.** We extended shot quality (qSQ) — a 0–100 score of how good a
shooting opportunity is — from the ball handler to **every off-ball attacker on
the court**, using only tracking data and two logistic-regression models. For
any frame of a possession we can now score all five attackers: the handler with
our on-ball model and the other four with our new off-ball model, so coaches can
ask "was this the right pass?" and not only "was this the right shot?".

## Why we chose this problem

Official shot-quality models (the `shotQuality` field in the provided data)
only score the player who shoots. Off-ball movement is invisible to them.
In a five-on-five game that is a blind spot: after a pass, the receiver's shot
quality is unknown, so post-game review cannot tell whether a pass created a
good opportunity or wasted one. Reconstructing off-ball qSQ closes this gap and
makes every player's opportunity measurable at every moment.

## How we solved it

Two stages, both logistic regression (IRLS/Newton, no external ML frameworks):

1. **On-ball model (baseline).** 36 shot-moment features (distance, defender
   counts and distances, contest level, shot clock, 14 zone dummies, the
   shooter's season zone FG% …) predict the outcome (made/miss). This reproduces
   the official-style on-ball qSQ as P(made) × 100.
2. **Off-ball model (our contribution).** We take catch-and-shoot samples and
   label them with the qSQ the on-ball model gives them. The features, however,
   are frozen **at the pass moment** — the snapshot frame 40 ms before the pass
   is released — using the passer's position, the receiver's distance to the
   rim, defender counts and speeds, and the game clock. The model therefore
   learns "the state of the game when the ball is passed" → "the quality of the
   shot that follows", which accounts for the defensive shifts that happen
   while the ball is in the air. The 28 pass-moment features (32 with
   shot-moment attributes as an ablation) let us score off-ball attackers in
   real time, before they ever receive the ball.

Deployed over ten ACB 2025-26 games, the pipeline scored 371,243 on-ball frames
and 1,551,595 off-ball player-frame opportunities. The interactive 3-D court
viewer replays any possession with live qSQ labels per player.

## Results

| Model | Target | Test-set performance |
|---|---|---|
| On-ball (36 features) | made / missed | AUC 0.6000 · Brier 0.2469 · LogLoss 0.6895 · Acc 0.5352 |
| Off-ball (28 pass-moment features) | on-ball qSQ (continuous 0–100) | Pearson 0.816 · Spearman 0.747 · MAE 7.1 · RMSE 11.1 (baseline MAE 13.6) |

## Reproduce in a clean environment

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt                      # numpy, pandas, openpyxl
```

**Run the visualization out of the box** (no data required): open
`viz/shot_quality_court_3d.html` in a browser and load any game through the
"Load game data" button. The viewer accepts JSONL/JSON files whose records have
`frames` (each frame: `frameIdx`, `period`, `homePlayers`/`awayPlayers` with
`playerId`, `jersey`, `xyz`, `ball` with `xyz`) plus an optional `shot` object
(`shooterId`, `outcome`, `shotQuality`).

**Score new samples with the shipped models** — see the loading snippets in
[`docs/MODEL_NOTES.md`](docs/MODEL_NOTES.md).

**Retrain from scratch.** The source tracking data is excluded from this
repository (competition rules). Put your own files under `data/` (or point the
`FBQSQ_DATA` environment variable anywhere) and run, in order:

```bash
python build/onball_lr.py          # needs data/shot_tracking_snapshots.json + data/acb_2025_26_shot_zones.csv
python build/onball_a_nosq.py      # trains models/onball_lr_a_nosq.json
python build/FB_qSQ_build.py       # off-ball v1 (qSQ label)
python build/FB_qSQ_v2_build.py    # off-ball v2 deployment model
python build/deploy_offball_frames.py   # per-frame off-ball scoring for full games
```

Every script fails fast with a clear message when its input is missing.
`build/features.py` is shared geometry/feature engineering; expected input
schemas are documented in the two reports in `docs/`.

## Repository layout

```
FB-qSQ/
├── LICENSE.md            MIT
├── README.md             this file
├── requirements.txt
├── models/               trained models (on-ball JSON, off-ball pickle)
├── build/                all training / deployment / demo-building scripts
├── docs/                 technical reports + English model notes
└── viz/                  single-file 3-D court visualization (data-free)
```

## Implications and open-source potential

- **Coaching & scouting:** per-player off-ball opportunity profiles across whole
  seasons; pass-decision review ("was this pass worth it?") becomes quantitative.
- **Broadcast & fan analytics:** live "everyone's shot quality" overlays.
- **Reusable by the community:** the whole stack is dependency-light (NumPy
  only), the models are two small files, and the viewer runs in any browser.
  The pass-moment trick transfers to any tracking dataset that has pass events.
  Everything here is MIT-licensed — fork it, plug in your own league's data, and
  extend the feature set (screens, rotations, passer gravity) without
  restrictions. Issues and pull requests are welcome.

## Authors & credits

Weirong Qin (秦伟容) and Xing Wang (王星) · Team Zp3 · advised by Xing Wang.
Built for the PySport Analytics Cup 2026 with official ACB tracking data
(data not redistributed). Licensed under the [MIT License](LICENSE.md).
