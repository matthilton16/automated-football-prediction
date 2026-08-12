"""Load environment configuration for the prediction pipeline."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import List

from dotenv import load_dotenv

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]


def load_env_file() -> None:
    env_path: Path = PROJECT_ROOT / ".env"
    if env_path.exists():
        load_dotenv(env_path)


@dataclass(frozen=True)
class AppConfig:
    sportmonks_api_token: str
    sportmonks_base_url: str
    database_url: str
    league_ids: List[int]
    lookback_matches: int
    elo_k: float
    ev_threshold: float
    kelly_fraction_cap: float
    unit_stake: float


def load_config() -> AppConfig:
    load_env_file()
    token: str = os.environ.get("SPORTMONKS_API_TOKEN", "").strip()
    database_url: str = os.environ.get(
        "DATABASE_URL",
        "postgresql://football:football@localhost:5432/football_prediction",
    ).strip()
    league_raw: str = os.environ.get("LEAGUE_IDS", "8,564,301,82,384")
    try:
        league_ids: List[int] = [
            int(part.strip()) for part in league_raw.split(",") if part.strip()
        ]
        lookback_matches: int = int(os.environ.get("LOOKBACK_MATCHES", "7"))
        elo_k: float = float(os.environ.get("ELO_K", "50.0"))
        ev_threshold: float = float(os.environ.get("EV_THRESHOLD", "0.05"))
        kelly_fraction_cap: float = float(os.environ.get("KELLY_FRACTION_CAP", "0.05"))
        unit_stake: float = float(os.environ.get("UNIT_STAKE", "1.0"))
    except ValueError as exc:
        raise ValueError("Numeric configuration values are invalid") from exc

    return AppConfig(
        sportmonks_api_token=token,
        sportmonks_base_url=os.environ.get(
            "SPORTMONKS_BASE_URL",
            "https://api.sportmonks.com/v3/football",
        ).rstrip("/"),
        database_url=database_url,
        league_ids=league_ids,
        lookback_matches=lookback_matches,
        elo_k=elo_k,
        ev_threshold=ev_threshold,
        kelly_fraction_cap=kelly_fraction_cap,
        unit_stake=unit_stake,
    )
