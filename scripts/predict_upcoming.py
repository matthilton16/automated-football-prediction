"""Score upcoming Big 5 fixtures with the trained 1X2 model."""

from __future__ import annotations

import argparse
import os
from datetime import datetime, timedelta
from pathlib import Path
from typing import List

import pandas as pd

from football_prediction.config import PROJECT_ROOT, load_config, load_env_file
from football_prediction.ingest.clubelo import (
    attach_elo,
    fetch_clubelo_histories,
    fetch_clubelo_upcoming_fixtures,
)
from football_prediction.ingest.http import make_session
from football_prediction.ingest.odds_api import attach_live_odds, fetch_live_odds, load_odds_csv
from football_prediction.ingest.understat import UNDERSTAT_SLUGS, fetch_upcoming_fixtures
from football_prediction.models.classifier import OutcomeClassifier
from football_prediction.predict import score_upcoming


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Predict upcoming Big 5 matches and apply Kelly vs Bet365"
    )
    parser.add_argument("--season", type=int, default=2026)
    parser.add_argument("--days", type=int, default=21)
    parser.add_argument(
        "--model",
        type=Path,
        default=PROJECT_ROOT / "models" / "logistic_1x2.joblib",
    )
    parser.add_argument("--odds-csv", type=Path, default=None)
    parser.add_argument(
        "--refresh-elo",
        action="store_true",
        help="Re-download ClubElo so ratings include the last completed season",
    )
    args = parser.parse_args(argv)

    load_env_file()
    panel_path: Path = PROJECT_ROOT / "data" / "processed" / "matches.csv"
    if not panel_path.exists():
        print(f"Missing {panel_path}. Run scripts/ingest_free.py first.")
        return 1
    if not args.model.exists():
        print(f"Missing {args.model}. Run scripts/train_model.py first.")
        return 1

    now: datetime = datetime.utcnow()
    cache_dir: Path = PROJECT_ROOT / "data" / "raw"
    output_dir: Path = PROJECT_ROOT / "data" / "processed"
    try:
        config = load_config()
        classifier: OutcomeClassifier = OutcomeClassifier.load(args.model)
        panel: pd.DataFrame = pd.read_csv(panel_path, parse_dates=["kickoff"])
        session = make_session()
        print(f"Fetching Understat fixtures for {args.season}/{args.season + 1}...", flush=True)
        upcoming: pd.DataFrame = fetch_upcoming_fixtures(
            leagues=list(UNDERSTAT_SLUGS.keys()),
            season=args.season,
            cache_dir=cache_dir,
            kickoff_from=pd.Timestamp(now),
            kickoff_to=pd.Timestamp(now + timedelta(days=args.days)),
            refresh=True,
            session=session,
        )
        if upcoming.empty:
            print(
                "Understat has no dates for that season yet; "
                "falling back to ClubElo’s near-term fixture dump.",
                flush=True,
            )
            upcoming = fetch_clubelo_upcoming_fixtures(
                season=args.season,
                cache_dir=cache_dir,
                kickoff_from=pd.Timestamp(now) - pd.Timedelta(days=1),
                kickoff_to=pd.Timestamp(now + timedelta(days=args.days)),
                refresh=True,
                session=session,
            )
        if upcoming.empty:
            print(
                "No upcoming Big 5 fixtures found. Understat usually fills "
                "dates in the week before kickoff; ClubElo only lists the next few days."
            )
            return 0
        print(f"Upcoming fixtures: {len(upcoming)}", flush=True)

        team_names: List[str] = sorted(
            set(upcoming["home_team"]).union(set(upcoming["away_team"]))
        )
        print(f"Attaching ClubElo for {len(team_names)} teams...", flush=True)
        elo_history: pd.DataFrame = fetch_clubelo_histories(
            team_names, cache_dir, refresh=args.refresh_elo, session=session
        )
        upcoming = attach_elo(upcoming, elo_history)

        odds_key: str = os.environ.get("ODDS_API_KEY", "").strip()
        odds: pd.DataFrame = pd.DataFrame()
        if args.odds_csv is not None:
            odds = load_odds_csv(str(args.odds_csv))
            print(f"Loaded {len(odds)} odds rows from {args.odds_csv}", flush=True)
        elif odds_key:
            print("Fetching live Pinnacle/Bet365 odds...", flush=True)
            odds = fetch_live_odds(list(UNDERSTAT_SLUGS.keys()), odds_key, session)
            print(f"Live odds events: {len(odds)}", flush=True)
        else:
            print(
                "No ODDS_API_KEY or --odds-csv. The trained model needs Pinnacle "
                "implied probabilities; fixtures without odds will be skipped.",
                flush=True,
            )
        if not odds.empty:
            upcoming = attach_live_odds(upcoming, odds)

        predictions: pd.DataFrame = score_upcoming(config, classifier, panel, upcoming)
    except Exception as exc:
        print(f"Upcoming prediction failed: {exc}")
        return 1

    output_dir.mkdir(parents=True, exist_ok=True)
    fixtures_path: Path = output_dir / "upcoming_fixtures.csv"
    predictions_path: Path = output_dir / "upcoming_predictions.csv"
    upcoming.to_csv(fixtures_path, index=False)
    predictions.to_csv(predictions_path, index=False)
    _print_predictions(predictions)
    print(f"Wrote {len(predictions)} rows to {predictions_path}")
    return 0


def _print_predictions(predictions: pd.DataFrame) -> None:
    if predictions.empty:
        print("No fixtures could be scored.")
        return
    display: pd.DataFrame = predictions.copy()
    for column in ("p_home", "p_draw", "p_away", "expected_value", "stake"):
        if column in display.columns:
            display[column] = pd.to_numeric(display[column], errors="coerce").round(3)
    keep: List[str] = [
        "kickoff",
        "league",
        "home_team",
        "away_team",
        "p_home",
        "p_draw",
        "p_away",
        "selection",
        "expected_value",
        "should_bet",
        "reason",
    ]
    present: List[str] = [col for col in keep if col in display.columns]
    print(display[present].to_string(index=False))
    n_bets: int = int(predictions["should_bet"].fillna(False).sum())
    n_scored: int = int(predictions["p_home"].notna().sum())
    print(f"scored={n_scored}/{len(predictions)} value_bets={n_bets}")


if __name__ == "__main__":
    raise SystemExit(main())
