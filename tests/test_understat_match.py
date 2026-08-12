from __future__ import annotations

from football_prediction.ingest.understat_match import aggregate_roster


def test_aggregate_roster_weights_chain_by_minutes() -> None:
    rosters = {
        "h": {
            "1": {
                "time": "90",
                "xA": "0.4",
                "xGChain": "0.8",
                "xGBuildup": "0.5",
                "key_passes": "2",
            },
            "2": {
                "time": "30",
                "xA": "0.1",
                "xGChain": "0.2",
                "xGBuildup": "0.1",
                "key_passes": "1",
            },
            "3": {
                "time": "0",
                "xA": "9.0",
                "xGChain": "9.0",
                "xGBuildup": "9.0",
                "key_passes": "9",
            },
        },
        "a": {
            "1": {
                "time": "90",
                "xA": "0.2",
                "xGChain": "0.3",
                "xGBuildup": "0.1",
                "key_passes": "0",
            }
        },
    }
    metrics = aggregate_roster(rosters)
    assert metrics["home_xa"] == 0.5
    assert metrics["home_key_passes"] == 3.0
    assert metrics["away_xa"] == 0.2
    expected_chain: float = (0.8 * 90.0 + 0.2 * 30.0) / 120.0
    assert abs(metrics["home_xg_chain"] - expected_chain) < 1e-9
    assert metrics["away_xg_chain"] == 0.3
