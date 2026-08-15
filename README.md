# Automated football prediction

End-to-end pipeline for retrieving football data, engineering features,
predicting 1X2 outcomes, sizing bets, and evaluating results across Europe's
major leagues. The long-term aim is a fully automated trading device.

The first model follows the attached MSc thesis (team-level logistic regression,
Kelly + expected-value betting). We iterate from there to maximise calibrated
probability quality, then ROI.

## Why this shape

Football 1X2 is a noisy, low-scoring market. Bookmakers already bake a margin
into the odds, so beating them is a **probability calibration** problem, not
an accuracy contest. The thesis is a good starting point because it:

1. Trains one model across the Big 5 rather than five fragile league models.
2. Optimises **log-loss**, not accuracy — Kelly staking is only safe if `p` is
   honest.
3. Represents every feature as **home minus away**, which empirically beat
   concatenating the two teams.
4. Only bets when expected value clears a threshold (0.05), using Kelly to
   size the stake.

That is the loop this repo automates:

```
Understat + football-data.co.uk + ClubElo
        → data/processed/matches.csv
        → leak-free features (home − away)
        → logistic regression P(H), P(D), P(A)
        → EV filter + Kelly stake
        → evaluate vs bookmaker log-loss and ROI
```

## Data decision

**SportMonks is the production source. It does not fully replicate the thesis.**

The thesis scraped WhoScored (ratings + event stream), Understat (xG), and
football-data.co.uk (odds), then computed xG, VAEP, and PPDA from ~20 million
on-ball events. SportMonks can run the live system — fixtures, lineups,
stats, player ratings, xG from 2024/25, and 50+ bookmakers' odds — but:

- xG history starts **2024/25**, not 2018/19
- VAEP is **not computable** (no on-ball event stream)
- PPDA is not native (approximate, or use Pressure Index)
- seasons older than three years are a paid historical add-on

Full gap analysis: [docs/data-sources.md](docs/data-sources.md).

Recommended SportMonks setup for this project:

- Base plan covering the five thesis leagues (Premier League, La Liga,
  Ligue 1, Bundesliga, Serie A)
- Add-ons: **Odds**, **xG Basic**, **Pressure Index**
- Do **not** buy their Predictions add-on — that is a competing model

Training history (xG and odds before SportMonks coverage) will be backfilled
from football-data.co.uk and Understat/FBref, joined onto SportMonks IDs.

## Database

PostgreSQL is the system of record for fixtures, features, predictions, odds
snapshots, and bets. Predictions and stakes are a ledger: they need ACID
writes, relational joins, and JSONB for raw API payloads. SQLite is the wrong
durability story once money is involved.

```bash
docker compose up -d
```

Schema: [sql/001_schema.sql](sql/001_schema.sql).

## Setup

```bash
python3.10 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
PYTHONPATH=src pytest
```

## Train the first model (free data)

This is the current path. No API key. Understat supplies xG and PPDA, football-data.co.uk supplies Bet365 1X2 odds, ClubElo supplies pre-match ratings. Features for match *t* are built only from matches before *t*.

```bash
PYTHONPATH=src python scripts/ingest_free.py --start-season 2018 --end-season 2025
PYTHONPATH=src python scripts/ingest_match_metrics.py
PYTHONPATH=src python scripts/train_model.py --test-season 2025 --refit-all
```

Ingest caches raw files under `data/raw/` so re-runs are cheap. The joined panel lands in `data/processed/matches.csv`. Training writes `models/logistic_1x2.joblib` and `models/metrics.json`. `--refit-all` keeps the 2025/26 hold-out metrics, then refits the selected features on every season through 2025/26 so the saved model can score 2026/27.

Default split: train on 2018/19–2024/25, test on 2025/26. Log-loss is reported against de-vigged Bet365 odds on the same test matches — that is the number that matters. Training also prints a **Pinnacle vs Avg** split: football-data.co.uk dropped Pinnacle after January 2026, so Feb–May uses consensus Avg as the sharp-book proxy. Read the Pinnacle slice as the fair hold-out; the blended season number mixes the two.

## Predict upcoming fixtures

Needs the trained model plus a live 1X2 snapshot. Pinnacle implied probabilities are the model’s strongest features; Bet365 is the price Kelly is sized against. football-data.co.uk only publishes after the match.

```bash
# Optional: add ODDS_API_KEY to .env (The Odds API, 500 free calls/month)
PYTHONPATH=src python scripts/predict_upcoming.py --season 2026 --days 21
```

Without odds the script still lists fixtures, but it will skip scoring because the trained model is not the football-only model. Newly promoted clubs with no recent Big 5 history are skipped until they have seven completed matches. Lineups are filled with 0 until a live XI feed exists, so treat pre-lineup picks as provisional.

Understat often has no dates until the week of kickoff. In that case the script falls back to ClubElo’s next-few-days fixture list, filtered to the current Big 5 squads (so Championship / 2. Bundesliga rows are dropped).

Output: `data/processed/upcoming_predictions.csv`.

## Project layout

```
src/football_prediction/
  ingest/       Understat, football-data.co.uk, ClubElo, SportMonks client
  features/     leak-free panel, home-minus-away, Elo, momentum
  models/       multinomial logistic regression
  betting/      de-vig implied probs, EV, Kelly
  evaluate/     accuracy, log-loss, Brier, ROI
  training.py   season hold-out fit and bookmaker comparison
  pipeline.py   predict → bet → settle loop
```

## Thesis defaults encoded in config

| Parameter | Value | Why |
| --- | --- | --- |
| Lookback | 7 matches | Selected by forward selection on log-loss |
| Elo K | 50 | Tuned on the training seasons |
| EV threshold | 0.05 | Only stake when the market is mispriced enough |
| Feature encoding | home − away | Best of the representations they tried |
| Model | Logistic regression | Best log-loss of the classifiers they compared |

## Status

Free ingest, training, and an upcoming-fixture scorer are in place. The 2025/26 hold-out did **not** beat Bet365 log-loss, so keep this on paper until a live Pinnacle feed exists and a later season confirms an edge.
