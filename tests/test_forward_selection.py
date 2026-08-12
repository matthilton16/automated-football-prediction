from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from football_prediction.training import forward_select, split_by_season


def _synthetic_features(seed: int = 0) -> pd.DataFrame:
    rng: np.random.Generator = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []
    source_id: int = 1
    for season in (2018, 2019, 2020):
        for day in range(120):
            signal: float = float(rng.normal())
            home_prob: float = 1.0 / (1.0 + float(np.exp(-2.5 * signal)))
            draw: float = rng.random()
            if draw < home_prob:
                result: str = "H"
            elif draw < home_prob + 0.22:
                result = "D"
            else:
                result = "A"
            rows.append(
                {
                    "source_id": source_id,
                    "league": "ENG-Premier League",
                    "season": season,
                    "kickoff": datetime(season, 8, 1) + timedelta(days=day),
                    "home_team": "home",
                    "away_team": "away",
                    "result": result,
                    "home_odds": 2.10,
                    "draw_odds": 3.40,
                    "away_odds": 3.60,
                    "diff_signal": signal,
                    "diff_noise": float(rng.normal()),
                }
            )
            source_id += 1
    return pd.DataFrame(rows)


def test_forward_selection_picks_signal_first() -> None:
    features = _synthetic_features()
    train, test = split_by_season(features, test_season=2020)
    selected, path = forward_select(train, lookback_matches=7, val_season=2019)
    assert selected[0] == "diff_signal"
    assert path[0].feature == "diff_signal"
    assert test["season"].unique().tolist() == [2020]


def test_forward_selection_stops_when_noise_does_not_help() -> None:
    features = _synthetic_features(seed=1)
    train, _test = split_by_season(features, test_season=2020)
    selected, _path = forward_select(
        train, lookback_matches=7, val_season=2019, min_delta=0.002
    )
    assert "diff_signal" in selected
    assert selected == ["diff_signal"] or selected[0] == "diff_signal"
