"""Download free Big 5 history and write a joined match panel."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

from football_prediction.config import PROJECT_ROOT
from football_prediction.ingest.join import build_match_panel
from football_prediction.ingest.understat import UNDERSTAT_SLUGS


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Ingest Understat xG, football-data.co.uk odds, and ClubElo"
    )
    parser.add_argument("--start-season", type=int, default=2018)
    parser.add_argument("--end-season", type=int, default=2025)
    parser.add_argument(
        "--leagues",
        nargs="*",
        default=list(UNDERSTAT_SLUGS.keys()),
    )
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument(
        "--refresh-elo",
        action="store_true",
        help="Re-download ClubElo histories even when season JSON/CSV caches exist",
    )
    args = parser.parse_args(argv)

    cache_dir: Path = PROJECT_ROOT / "data" / "raw"
    output_dir: Path = PROJECT_ROOT / "data" / "processed"
    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        panel, coverage = build_match_panel(
            leagues=args.leagues,
            start_season=args.start_season,
            end_season=args.end_season,
            cache_dir=cache_dir,
            refresh=args.refresh,
            refresh_elo=args.refresh_elo,
        )
    except Exception as exc:
        print(f"Ingest failed: {exc}")
        return 1

    panel_path: Path = output_dir / "matches.csv"
    coverage_path: Path = output_dir / "ingest_coverage.csv"
    panel.to_csv(panel_path, index=False)
    coverage.to_csv(coverage_path, index=False)
    print(coverage.to_string(index=False))
    print(f"Wrote {len(panel)} joined matches to {panel_path}")
    worst_rate: float = float(coverage["join_rate"].min()) if not coverage.empty else 0.0
    if worst_rate < 0.85:
        print(f"Join rate dropped to {worst_rate:.1%} — check team-name aliases")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
