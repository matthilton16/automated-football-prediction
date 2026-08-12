"""CLI entry points for local development."""

from __future__ import annotations

import argparse
from typing import List

from football_prediction.config import load_config
from football_prediction.ingest.sportmonks import BIG_FIVE_LEAGUE_IDS


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Football prediction pipeline")
    parser.add_argument(
        "command",
        choices=["check-config", "leagues"],
        help="check-config validates env; leagues prints the Big 5 SportMonks IDs",
    )
    args = parser.parse_args(argv)
    try:
        config = load_config()
    except ValueError as exc:
        print(f"Invalid configuration: {exc}")
        return 1

    if args.command == "check-config":
        token_state: str = "set" if config.sportmonks_api_token else "missing"
        print(f"SportMonks token: {token_state}")
        print(f"Database URL: {config.database_url}")
        print(f"Leagues: {config.league_ids}")
        print(
            "Lookback={0} Elo K={1} EV threshold={2}".format(
                config.lookback_matches,
                config.elo_k,
                config.ev_threshold,
            )
        )
        return 0

    for name, league_id in BIG_FIVE_LEAGUE_IDS.items():
        print(f"{name}: {league_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
