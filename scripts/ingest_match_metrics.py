"""Attach Understat xA / xGChain / xGBuildup onto the existing match panel."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import pandas as pd

from football_prediction.config import PROJECT_ROOT
from football_prediction.ingest.understat_match import fetch_match_metrics, load_player_matches
from football_prediction.features.lineups import compute_lineup_features
from football_prediction.features.market import attach_market_features


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Download Understat match rosters and merge possession-value stats"
    )
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args(argv)

    panel_path: Path = PROJECT_ROOT / "data" / "processed" / "matches.csv"
    if not panel_path.exists():
        print(f"Missing {panel_path}. Run scripts/ingest_free.py first.")
        return 1

    try:
        panel: pd.DataFrame = pd.read_csv(panel_path, parse_dates=["kickoff"])
        metrics, failed = fetch_match_metrics(
            panel["source_id"].tolist(),
            cache_dir=PROJECT_ROOT / "data" / "raw",
            refresh=args.refresh,
        )
        drop_cols: List[str] = [
            col for col in metrics.columns if col != "source_id" and col in panel.columns
        ]
        if drop_cols:
            panel = panel.drop(columns=drop_cols)
        merged: pd.DataFrame = panel.merge(metrics, on="source_id", how="left")
        merged["home_xa_conceded"] = merged["away_xa"]
        merged["away_xa_conceded"] = merged["home_xa"]
        merged["home_xg_chain_conceded"] = merged["away_xg_chain"]
        merged["away_xg_chain_conceded"] = merged["home_xg_chain"]
        merged["home_xg_buildup_conceded"] = merged["away_xg_buildup"]
        merged["away_xg_buildup_conceded"] = merged["home_xg_buildup"]

        print("Building lineup features from cached rosters...", flush=True)
        players: pd.DataFrame = load_player_matches(
            merged["source_id"].tolist(), PROJECT_ROOT / "data" / "raw"
        )
        players = players.merge(
            merged[["source_id", "kickoff", "home_team", "away_team"]],
            on="source_id",
            how="inner",
        )
        players["team"] = players["home_team"].where(players["is_home"], players["away_team"])
        lineup: pd.DataFrame = compute_lineup_features(players)
        lineup_cols: List[str] = [col for col in lineup.columns if col != "source_id"]
        merged = merged.drop(columns=[col for col in lineup_cols if col in merged.columns])
        merged = merged.merge(lineup, on="source_id", how="left")
        merged = attach_market_features(merged)
        player_path: Path = PROJECT_ROOT / "data" / "processed" / "player_matches.csv"
        players.to_csv(player_path, index=False)
    except Exception as exc:
        print(f"Match-metric ingest failed: {exc}")
        return 1

    coverage: float = float(merged["home_xg_chain"].notna().mean()) if not merged.empty else 0.0
    xi_coverage: float = (
        float(merged["home_xi_form"].notna().mean()) if "home_xi_form" in merged.columns else 0.0
    )
    merged.to_csv(panel_path, index=False)
    print(
        f"Wrote {len(merged)} matches with chain coverage {coverage:.1%} "
        f"and XI-form coverage {xi_coverage:.1%} ({len(failed)} failed) to {panel_path}"
    )
    if failed:
        print(f"Failed match ids (first 12): {failed[:12]}")
    if coverage < 0.85:
        print("Chain coverage dropped below 85% — check Understat match downloads")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
