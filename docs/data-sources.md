# Data sources vs the thesis

The starting model is Jack Namukc's MSc thesis: a **team-level 1X2 classifier**
trained on the Big 5 European leagues (2018/19–2023/24), evaluated on accuracy,
log-loss, and betting ROI.

## What the thesis actually used

Three scraped sources, then derived metrics from ~20 million on-ball events:

| Source | Role |
| --- | --- |
| WhoScored | Player/team stats, match ratings, event stream |
| Understat | xG and shot data |
| football-data.co.uk | Results and historical bookmaker odds |

From the event stream it computed **xG**, **VAEP**, and **PPDA**. Features were
built in five families, always as **home minus away**:

1. General — rest days, travel distance, minute allocation, points
2. Rolling averages — xG / VAEP / PPDA / points over a lookback window
3. Elo — ratings updated on those same metrics (K = 50)
4. Momentum — slope and projection of a linear fit over the lookback
5. Player ratings — WhoScored ratings averaged to team level

Best model: **logistic regression**, lookback **7**, forward feature selection
optimising **log-loss**. Betting: **Kelly × EV ≥ 0.05**, Bet365 pre-match odds.

## Recommended stack (max signal, min spend)

Do not buy SportMonks until the model shows edge on free history. The thesis
features with the most weight — xG, odds, Elo, rest, momentum — have **more
seasons for free** than SportMonks sells.

| Phase | Sources | Cost | Why |
| --- | --- | --- | --- |
| Train / backtest | [Understat](https://understat.com) (xG + shots, Big 5 from 2014/15), [football-data.co.uk](https://www.football-data.co.uk/) (results + Bet365/Pinnacle odds), [ClubElo](http://clubelo.com) | £0 | This is the training signal. Use `soccerdata` to pull aligned frames. |
| Optional VAEP | WhoScored events via `soccerdata` → `socceraction` (VAEP/PPDA) | £0, fragile | Closest to the thesis. Scrape once, cache in Postgres. Do not poll live. |
| Live trading | [API-Football Pro](https://www.api-football.com/pricing) | **$19/mo** | Fixtures, lineups, stats, pre-match and in-play odds in one plan. Free tier (100 calls/day) is enough to prototype. |
| If the live feed is the bottleneck | SportMonks Starter + Odds | ~€43/mo | Better uptime and IDs. Still skip their xG/Predictions add-ons. |

Skip: SportMonks xG (€19–199/mo, only from 2024/25), SportMonks historical
add-on, The Odds API Business ($99/mo, shallower history than the free CSVs),
StatsBomb IQ / Wyscout / Opta (£3k+/year). FBref lost its Opta licence in
January 2026 — historical archive only, not a live advanced-stats feed.

## Can SportMonks supply that?

**As the live trading backbone, yes. As a 1:1 thesis replica, no.**

That is the right split. A fully automated device needs a contractual API with
stable IDs, fixtures, lineups, and odds — not scrapers. SportMonks is already
used in `fantasy-draft` for that reason.

| Thesis need | SportMonks | Verdict |
| --- | --- | --- |
| Big 5 fixtures, results, venues | Yes, all plans | Use as source of truth |
| Lineups, injuries, minutes | Yes | Use; thesis listed lineups as future work |
| Team/player match stats | Yes (shots, passes, tackles, possession) | Use |
| Player match ratings | Yes (`lineups.details`, rating ~0–10) | Proxy for WhoScored |
| Pre-match 1X2 odds, many books | Odds add-on, 50+ books | Better than football-data.co.uk for live trading |
| In-play odds | Same odds add-on | Later; thesis was pre-match only |
| xG | xG Basic add-on, **from 2024/25 only** | Live yes; history too short to train on |
| PPDA | Not native | Approximate from passes / (tackles + interceptions), or use Pressure Index |
| Pressure Index | Separate add-on, minute-level dominance | Useful, **not** PPDA |
| VAEP | No | Needs on-ball events (player, action, location, outcome). SportMonks `events` are goals/cards/subs. `ballCoordinates` is ball position only (~6 samples/min), no `player_id` |
| WhoScored event stream | No | Do not scrape for production |
| History older than 3 seasons | Paid historical add-on | Buy later, or backfill from open sources |

xG coverage does include the Big 5 plus UCL/UEL and several other top divisions,
but **only from 2024/25**. The thesis trained on six seasons of xG. That gap
dominates model quality more than the choice of classifier.

## Recommended data plan

**Primary (production):** SportMonks Football API v3

- Base plan with the five thesis leagues (IDs 8, 564, 301, 82, 384)
- Add-ons: **Odds**, **xG Basic**, **Pressure Index**
- Skip SportMonks' own Predictions add-on — that is a competing model
- Historical add-on only if we want SportMonks stats before the last 3 seasons

**Supplement (training history only):**

- [football-data.co.uk](https://www.football-data.co.uk/) for multi-season 1X2 odds
- Understat / FBref for xG before 2024/25, joined onto SportMonks fixture IDs

**Defer:** VAEP until there is a real event provider (StatsBomb, Wyscout/Hudl).
The thesis found momentum, venue xG, rest, and Elo-xG/VAEP were the top
coefficients — we can get three of those four without VAEP.

## Database

PostgreSQL is the prediction store, not SQLite.

Predictions, odds snapshots, and bets are a **ledger**. Rows must not disappear,
joins across fixtures/odds/features must stay consistent, and raw API payloads
belong in JSONB for replay. SQLite was fine for the fantasy-draft prototype;
it is the wrong durability story for automated staking.

Schema: `sql/001_schema.sql`. Bring it up with `docker compose up -d`.
