from __future__ import annotations

from datetime import datetime, timedelta

import pandas as pd

from football_prediction.features.lineups import compute_lineup_features
from football_prediction.features.market import attach_market_features
from football_prediction.ingest.understat_match import parse_roster_players


def test_parse_roster_skips_unused_players_with_bad_ids() -> None:
    rows = parse_roster_players(
        1,
        {
            "h": {
                "1": {
                    "player_id": "10",
                    "position": "FW",
                    "time": "90",
                    "xGChain": "0.8",
                }
            },
            "a": {
                "1": {
                    "player_id": "11",
                    "position": "DC",
                    "time": "90",
                    "xGChain": "0.2",
                }
            },
        },
    )
    assert len(rows) == 2
    assert rows[0]["is_home"] is True
    assert rows[1]["player_id"] == 11


def test_xi_form_does_not_use_current_match_chain() -> None:
    start: datetime = datetime(2018, 8, 11)
    rows: list[dict[str, object]] = []
    source_id: int = 1
    for week in range(6):
        kickoff: datetime = start + timedelta(days=7 * week)
        current_chain: float = 9.0 if week == 5 else 0.4
        rows.append(
            {
                "source_id": source_id,
                "kickoff": kickoff,
                "team": "arsenal",
                "is_home": True,
                "player_id": 1,
                "position": "FW",
                "minutes": 90.0,
                "xg_chain": current_chain,
            }
        )
        rows.append(
            {
                "source_id": source_id,
                "kickoff": kickoff,
                "team": "chelsea",
                "is_home": False,
                "player_id": 2,
                "position": "DC",
                "minutes": 90.0,
                "xg_chain": 0.3,
            }
        )
        source_id += 1
    features = compute_lineup_features(pd.DataFrame(rows), form_lookback=3)
    last = features[features["source_id"] == 6].iloc[0]
    assert float(last["home_xi_form"]) < 1.0


def test_missing_regulars_counts_absent_starter() -> None:
    start: datetime = datetime(2018, 8, 11)
    rows: list[dict[str, object]] = []
    source_id: int = 1
    for week in range(6):
        kickoff: datetime = start + timedelta(days=7 * week)
        for player_id, minutes in ((1, 90.0), (2, 90.0 if week < 5 else 0.0)):
            if minutes <= 0.0:
                continue
            rows.append(
                {
                    "source_id": source_id,
                    "kickoff": kickoff,
                    "team": "arsenal",
                    "is_home": True,
                    "player_id": player_id,
                    "position": "DC",
                    "minutes": minutes,
                    "xg_chain": 0.2,
                }
            )
        rows.append(
            {
                "source_id": source_id,
                "kickoff": kickoff,
                "team": "chelsea",
                "is_home": False,
                "player_id": 9,
                "position": "FW",
                "minutes": 90.0,
                "xg_chain": 0.2,
            }
        )
        source_id += 1
    features = compute_lineup_features(pd.DataFrame(rows), form_lookback=3)
    last = features[features["source_id"] == 6].iloc[0]
    assert float(last["home_missing_regulars"]) >= 1.0


def test_market_features_use_pinnacle_and_line_move() -> None:
    panel = pd.DataFrame(
        [
            {
                "pinnacle_home": 2.10,
                "pinnacle_draw": 3.40,
                "pinnacle_away": 3.60,
                "pinnacle_home_close": 1.80,
                "pinnacle_draw_close": 3.60,
                "pinnacle_away_close": 4.50,
                "b365_home": 2.00,
                "b365_draw": 3.50,
                "b365_away": 3.80,
                "b365_home_close": 1.85,
                "b365_draw_close": 3.50,
                "b365_away_close": 4.20,
            }
        ]
    )
    out = attach_market_features(panel)
    assert float(out.iloc[0]["market_pinnacle_home"]) > 0.4
    assert float(out.iloc[0]["market_home_move"]) > 0.0
    assert out.iloc[0]["odds_source"] == "pinnacle"


def test_market_features_prefer_avg_over_bet365_when_pinnacle_missing() -> None:
    panel = pd.DataFrame(
        [
            {
                "avg_home": 1.90,
                "avg_draw": 3.40,
                "avg_away": 4.20,
                "b365_home": 1.80,
                "b365_draw": 3.50,
                "b365_away": 4.50,
            }
        ]
    )
    out = attach_market_features(panel)
    assert out.iloc[0]["odds_source"] == "avg"
    assert float(out.iloc[0]["market_pinnacle_minus_b365"]) != 0.0


def test_market_features_fall_back_to_bet365_when_pinnacle_and_avg_missing() -> None:
    panel = pd.DataFrame(
        [
            {
                "b365_home": 1.80,
                "b365_draw": 3.50,
                "b365_away": 4.50,
            }
        ]
    )
    out = attach_market_features(panel)
    assert float(out.iloc[0]["market_pinnacle_home"]) > 0.4
    assert float(out.iloc[0]["market_pinnacle_minus_b365"]) == 0.0
    assert out.iloc[0]["odds_source"] == "b365"
