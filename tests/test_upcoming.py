from __future__ import annotations

from datetime import datetime, timedelta

import pandas as pd

from football_prediction.config import AppConfig
from football_prediction.ingest.odds_api import attach_live_odds, _events_to_frame
from football_prediction.ingest.understat import _parse_upcoming_season
from football_prediction.models.classifier import OutcomeClassifier
from football_prediction.predict import score_upcoming


def test_parse_upcoming_skips_played_matches() -> None:
    payload = {
        "dates": [
            {
                "id": "1",
                "isResult": True,
                "datetime": "2026-08-10 15:00:00",
                "h": {"title": "Arsenal"},
                "a": {"title": "Chelsea"},
            },
            {
                "id": "2",
                "isResult": False,
                "datetime": "2026-08-22 15:00:00",
                "h": {"title": "Manchester City"},
                "a": {"title": "Coventry City"},
            },
        ]
    }
    rows = _parse_upcoming_season("ENG-Premier League", 2026, payload)
    assert len(rows) == 1
    assert rows[0]["home_team"] == "man city"
    assert rows[0]["away_team"] == "coventry"
    assert rows[0]["result"] is None


def test_attach_live_odds_matches_normalised_names() -> None:
    fixtures = pd.DataFrame(
        [
            {
                "source_id": 1,
                "home_team": "man city",
                "away_team": "coventry",
            }
        ]
    )
    events = [
        {
            "commence_time": "2026-08-22T14:00:00Z",
            "home_team": "Manchester City",
            "away_team": "Coventry City",
            "bookmakers": [
                {
                    "key": "pinnacle",
                    "markets": [
                        {
                            "key": "h2h",
                            "outcomes": [
                                {"name": "Manchester City", "price": 1.40},
                                {"name": "Draw", "price": 4.80},
                                {"name": "Coventry City", "price": 8.50},
                            ],
                        }
                    ],
                },
                {
                    "key": "bet365",
                    "markets": [
                        {
                            "key": "h2h",
                            "outcomes": [
                                {"name": "Manchester City", "price": 1.36},
                                {"name": "Draw", "price": 5.00},
                                {"name": "Coventry City", "price": 9.00},
                            ],
                        }
                    ],
                },
            ],
        }
    ]
    odds = _events_to_frame("ENG-Premier League", events)
    merged = attach_live_odds(fixtures, odds)
    assert float(merged.iloc[0]["pinnacle_home"]) == 1.40
    assert float(merged.iloc[0]["b365_home"]) == 1.36
    assert float(merged.iloc[0]["home_odds"]) == 1.36


def test_score_upcoming_flags_missing_odds_and_history() -> None:
    start: datetime = datetime(2024, 8, 17, 15, 0)
    history_rows: list[dict[str, object]] = []
    source_id: int = 1
    for week in range(8):
        kickoff: datetime = start + timedelta(days=7 * week)
        history_rows.append(
            {
                "source_id": source_id,
                "league": "ENG-Premier League",
                "season": 2024,
                "kickoff": kickoff,
                "home_team": "arsenal",
                "away_team": "chelsea",
                "home_goals": 1,
                "away_goals": 0,
                "result": "H",
                "home_xg": 1.2,
                "away_xg": 0.8,
                "home_xg_conceded": 0.8,
                "away_xg_conceded": 1.2,
                "home_elo": 1800.0,
                "away_elo": 1600.0,
                "home_odds": 1.80,
                "draw_odds": 3.50,
                "away_odds": 4.50,
            }
        )
        source_id += 1
        history_rows.append(
            {
                "source_id": source_id,
                "league": "ENG-Premier League",
                "season": 2024,
                "kickoff": kickoff + timedelta(hours=3),
                "home_team": "chelsea",
                "away_team": "arsenal",
                "home_goals": 0,
                "away_goals": 1,
                "result": "A",
                "home_xg": 0.7,
                "away_xg": 1.3,
                "home_xg_conceded": 1.3,
                "away_xg_conceded": 0.7,
                "home_elo": 1600.0,
                "away_elo": 1800.0,
                "home_odds": 4.50,
                "draw_odds": 3.50,
                "away_odds": 1.80,
            }
        )
        source_id += 1
    history = pd.DataFrame(history_rows)
    upcoming = pd.DataFrame(
        [
            {
                "source_id": 900,
                "league": "ENG-Premier League",
                "season": 2025,
                "kickoff": datetime(2025, 8, 16, 15, 0),
                "home_team": "arsenal",
                "away_team": "chelsea",
                "home_elo": 1800.0,
                "away_elo": 1600.0,
            },
            {
                "source_id": 901,
                "league": "ENG-Premier League",
                "season": 2025,
                "kickoff": datetime(2025, 8, 16, 17, 0),
                "home_team": "coventry",
                "away_team": "hull",
                "home_elo": 1500.0,
                "away_elo": 1480.0,
            },
        ]
    )
    classifier = OutcomeClassifier.create(lookback_matches=3)
    classifier.feature_names = ["diff_lookback_xg", "market_pinnacle_home"]
    config = AppConfig(
        sportmonks_api_token="",
        sportmonks_base_url="https://example.invalid",
        database_url="postgresql://football:football@localhost:5432/football_prediction",
        league_ids=[8],
        lookback_matches=3,
        elo_k=50.0,
        ev_threshold=0.05,
        kelly_fraction_cap=0.05,
        unit_stake=1.0,
    )
    scored = score_upcoming(config, classifier, history, upcoming)
    reasons = dict(zip(scored["source_id"], scored["reason"]))
    assert reasons[900] == "missing_odds"
    assert reasons[901] == "insufficient_history"


def test_clubelo_fixtures_keep_top_flight_only(tmp_path) -> None:
    csv_text = (
        "Date,Country,Home,Away\n"
        "2026-08-15,ESP,Sevilla,Rayo Vallecano\n"
        "2026-08-16,ENG,Burnley,West Ham\n"
        "2026-08-16,ESP,Santander,Villarreal\n"
        "2026-08-14,GER,Braunschweig,Bochum\n"
    )
    cache_dir = tmp_path / "raw"
    cache_path = cache_dir / "clubelo" / "fixtures.csv"
    cache_path.parent.mkdir(parents=True)
    cache_path.write_text(csv_text, encoding="utf-8")
    from football_prediction.ingest.clubelo import fetch_clubelo_upcoming_fixtures

    upcoming = fetch_clubelo_upcoming_fixtures(
        season=2026,
        cache_dir=cache_dir,
        refresh=False,
    )
    pairs = set(zip(upcoming["home_team"], upcoming["away_team"]))
    assert ("sevilla", "rayo") in pairs
    assert ("racing", "villarreal") in pairs
    assert ("burnley", "west ham") not in pairs
    assert ("braunschweig", "bochum") not in pairs
