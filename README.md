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
SportMonks (+ historical supplements)
        → PostgreSQL
        → features (general, rolling, Elo, momentum, ratings)
        → logistic regression P(H), P(D), P(A)
        → EV filter + Kelly stake
        → settle and evaluate (accuracy, log-loss, ROI)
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
cp .env.example .env   # add SPORTMONKS_API_TOKEN
docker compose up -d
PYTHONPATH=src python scripts/run_pipeline.py check-config
PYTHONPATH=src pytest
```

## Project layout

```
src/football_prediction/
  ingest/       SportMonks API client
  features/     home-minus-away, Elo, momentum, rolling means
  models/       multinomial logistic regression
  betting/      de-vig implied probs, EV, Kelly
  evaluate/     accuracy, log-loss, Brier, ROI
  db/           PostgreSQL connection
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

Scaffold: config, schema, SportMonks client, thesis feature maths, classifier,
Kelly/EV betting, evaluation, and tests. Next: ingest Big 5 history into
Postgres, build the feature store, train on a held-out season, then wire a
scheduler around upcoming fixtures.
