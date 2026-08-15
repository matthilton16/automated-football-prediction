from __future__ import annotations

from datetime import datetime, timedelta

import pandas as pd

from football_prediction.features.panel import build_feature_table, upcoming_feature_table
from football_prediction.training import feature_columns, split_by_season


def _match(
    source_id: int,
    kickoff: datetime,
    home: str,
    away: str,
    result: str,
    home_xg: float,
    away_xg: float,
    season: int = 2018,
) -> dict[str, object]:
    return {
        "source_id": source_id,
        "league": "ENG-Premier League",
        "season": season,
        "kickoff": kickoff,
        "home_team": home,
        "away_team": away,
        "home_goals": 1 if result == "H" else 0,
        "away_goals": 1 if result == "A" else 0,
        "result": result,
        "home_xg": home_xg,
        "away_xg": away_xg,
        "home_xg_conceded": away_xg,
        "away_xg_conceded": home_xg,
        "home_ppda": 10.0,
        "away_ppda": 12.0,
        "home_npxg": home_xg,
        "away_npxg": away_xg,
        "home_xa": home_xg * 0.4,
        "away_xa": away_xg * 0.4,
        "home_xa_conceded": away_xg * 0.4,
        "away_xa_conceded": home_xg * 0.4,
        "home_xg_chain": home_xg * 0.6,
        "away_xg_chain": away_xg * 0.6,
        "home_xg_chain_conceded": away_xg * 0.6,
        "away_xg_chain_conceded": home_xg * 0.6,
        "home_xg_buildup": home_xg * 0.3,
        "away_xg_buildup": away_xg * 0.3,
        "home_deep": 8.0,
        "away_deep": 5.0,
        "home_elo": 1800.0,
        "away_elo": 1600.0,
        "home_odds": 1.80,
        "draw_odds": 3.50,
        "away_odds": 4.50,
    }


def test_features_do_not_leak_current_match_xg() -> None:
    start: datetime = datetime(2018, 8, 11, 15, 0)
    rows: list[dict[str, object]] = []
    source_id: int = 1
    for week in range(8):
        kickoff: datetime = start + timedelta(days=7 * week)
        home_xg: float = 9.0 if week == 7 else 1.0
        rows.append(
            _match(source_id, kickoff, "arsenal", "chelsea", "H", home_xg, 0.8)
        )
        source_id += 1
        rows.append(
            _match(
                source_id,
                kickoff + timedelta(hours=3),
                "liverpool",
                "everton",
                "A",
                0.9,
                1.1,
            )
        )
        source_id += 1
    # Give each side enough prior games by playing the inverse fixtures too.
    for week in range(8):
        kickoff = start + timedelta(days=3 + 7 * week)
        rows.append(_match(source_id, kickoff, "chelsea", "arsenal", "D", 1.0, 1.0))
        source_id += 1
        rows.append(
            _match(
                source_id,
                kickoff + timedelta(hours=3),
                "everton",
                "liverpool",
                "H",
                1.0,
                1.0,
            )
        )
        source_id += 1

    panel = pd.DataFrame(rows)
    features = build_feature_table(panel, lookback_matches=3)
    leaked = features[
        (features["home_team"] == "arsenal")
        & (features["away_team"] == "chelsea")
        & (features["kickoff"] == start + timedelta(days=49))
    ]
    assert not leaked.empty
    # Current-match home xG was 9.0; lookback must stay near 1.0.
    assert float(leaked.iloc[0]["diff_lookback_xg"]) < 2.0
    assert float(leaked.iloc[0]["diff_lookback_xg_chain"]) < 2.0
    assert "diff_xg_elo" in leaked.columns
    assert "diff_chain_elo" in leaked.columns


def test_season_split_is_temporal() -> None:
    start = datetime(2018, 8, 11, 15, 0)
    rows: list[dict[str, object]] = []
    source_id = 1
    for season in (2018, 2019):
        for week in range(10):
            kickoff = start.replace(year=season) + timedelta(days=7 * week)
            rows.append(_match(source_id, kickoff, "arsenal", "chelsea", "H", 1.2, 0.8, season))
            source_id += 1
            rows.append(
                _match(
                    source_id,
                    kickoff + timedelta(hours=2),
                    "chelsea",
                    "arsenal",
                    "A",
                    0.7,
                    1.3,
                    season,
                )
            )
            source_id += 1
    features = build_feature_table(pd.DataFrame(rows), lookback_matches=3)
    train, test = split_by_season(features, test_season=2019)
    assert train["season"].max() == 2018
    assert set(test["season"].tolist()) == {2019}
    assert feature_columns(train)
    assert all(
        col.startswith("diff_") or col.startswith("market_") for col in feature_columns(train)
    )
    assert "diff_lookback_xg_chain" in feature_columns(train)
    assert "diff_xg_elo" in feature_columns(train)


def _history_panel(n_weeks: int = 8) -> pd.DataFrame:
    start: datetime = datetime(2024, 8, 17, 15, 0)
    rows: list[dict[str, object]] = []
    source_id: int = 1
    for week in range(n_weeks):
        kickoff: datetime = start + timedelta(days=7 * week)
        rows.append(_match(source_id, kickoff, "arsenal", "chelsea", "H", 1.2, 0.8, 2024))
        source_id += 1
        rows.append(
            _match(
                source_id,
                kickoff + timedelta(hours=3),
                "chelsea",
                "arsenal",
                "A",
                0.7,
                1.3,
                2024,
            )
        )
        source_id += 1
    return pd.DataFrame(rows)


def test_unplayed_fixture_uses_prior_history_only() -> None:
    history = _history_panel()
    upcoming = pd.DataFrame(
        [
            {
                "source_id": 99,
                "league": "ENG-Premier League",
                "season": 2025,
                "kickoff": datetime(2025, 8, 16, 15, 0),
                "home_team": "arsenal",
                "away_team": "chelsea",
                "result": None,
                "home_elo": 1800.0,
                "away_elo": 1600.0,
                "home_odds": 1.80,
                "draw_odds": 3.50,
                "away_odds": 4.50,
                "pinnacle_home": 1.85,
                "pinnacle_draw": 3.60,
                "pinnacle_away": 4.40,
            }
        ]
    )
    features = upcoming_feature_table(history, upcoming, lookback_matches=3)
    assert len(features) == 1
    assert features.iloc[0]["result"] is None
    assert float(features.iloc[0]["diff_lookback_xg"]) != 0.0


def test_stale_history_is_not_treated_as_current_form() -> None:
    start: datetime = datetime(2018, 8, 11, 15, 0)
    rows: list[dict[str, object]] = []
    source_id: int = 1
    for week in range(8):
        kickoff: datetime = start + timedelta(days=7 * week)
        rows.append(_match(source_id, kickoff, "paderborn", "bayern", "A", 0.6, 2.0, 2018))
        source_id += 1
        rows.append(_match(source_id, kickoff + timedelta(hours=2), "bayern", "paderborn", "H", 2.1, 0.5, 2018))
        source_id += 1
    history = pd.DataFrame(rows)
    upcoming = pd.DataFrame(
        [
            {
                "source_id": 500,
                "league": "GER-Bundesliga",
                "season": 2026,
                "kickoff": datetime(2026, 8, 22, 15, 0),
                "home_team": "paderborn",
                "away_team": "bayern",
                "result": None,
                "home_elo": 1500.0,
                "away_elo": 2000.0,
            }
        ]
    )
    features = upcoming_feature_table(history, upcoming, lookback_matches=3)
    assert features.empty
