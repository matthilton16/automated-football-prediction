"""Join Understat xG/PPDA onto football-data.co.uk odds, then attach ClubElo."""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import pandas as pd
from requests import Session

from football_prediction.ingest.clubelo import attach_elo, fetch_clubelo_histories
from football_prediction.ingest.football_data import fetch_odds_matches
from football_prediction.ingest.http import make_session
from football_prediction.ingest.understat import fetch_understat_matches

JOIN_KEYS: List[str] = ["league", "season", "home_team", "away_team"]


def build_match_panel(
    leagues: List[str],
    start_season: int,
    end_season: int,
    cache_dir: Path,
    refresh: bool = False,
    refresh_elo: bool = False,
    session: Session | None = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    http: Session = session or make_session()
    print("Downloading Understat xG/PPDA...", flush=True)
    understat: pd.DataFrame = fetch_understat_matches(
        leagues, start_season, end_season, cache_dir, refresh, http
    )
    print(f"Understat: {len(understat)} matches", flush=True)
    print("Downloading football-data.co.uk odds...", flush=True)
    odds: pd.DataFrame = fetch_odds_matches(
        leagues, start_season, end_season, cache_dir, refresh, http
    )
    print(f"Odds: {len(odds)} matches", flush=True)
    merged: pd.DataFrame = understat.merge(
        odds,
        on=JOIN_KEYS,
        how="inner",
        suffixes=("_us", "_fd"),
    )
    if merged.empty:
        raise RuntimeError("Understat and football-data.co.uk joined to zero matches")

    merged["kickoff"] = pd.to_datetime(merged["kickoff_us"])
    merged["home_goals"] = pd.to_numeric(merged["home_goals_us"], errors="coerce")
    merged["away_goals"] = pd.to_numeric(merged["away_goals_us"], errors="coerce")
    merged["result"] = merged["result"].astype(str)
    print(f"Joined Understat to odds: {len(merged)} matches", flush=True)
    team_names: List[str] = sorted(
        set(merged["home_team"]).union(set(merged["away_team"]))
    )
    print(f"Downloading ClubElo histories for {len(team_names)} teams...", flush=True)
    elo_history: pd.DataFrame = fetch_clubelo_histories(
        team_names, cache_dir, refresh or refresh_elo, http
    )
    print("Attaching ClubElo ratings (day before kickoff)...", flush=True)
    with_elo: pd.DataFrame = attach_elo(merged, elo_history)
    with_elo["home_xg_conceded"] = with_elo["away_xg"]
    with_elo["away_xg_conceded"] = with_elo["home_xg"]
    if "home_xg_against" in with_elo.columns:
        with_elo["home_xg_conceded"] = with_elo["home_xg_against"].combine_first(
            with_elo["home_xg_conceded"]
        )
        with_elo["away_xg_conceded"] = with_elo["away_xg_against"].combine_first(
            with_elo["away_xg_conceded"]
        )

    keep: List[str] = [
        "source_id",
        "league",
        "season",
        "kickoff",
        "home_team",
        "away_team",
        "home_goals",
        "away_goals",
        "result",
        "home_xg",
        "away_xg",
        "home_xg_conceded",
        "away_xg_conceded",
        "home_npxg",
        "away_npxg",
        "home_ppda",
        "away_ppda",
        "home_deep",
        "away_deep",
        "home_xpts",
        "away_xpts",
        "home_elo",
        "away_elo",
        "home_odds",
        "draw_odds",
        "away_odds",
        "b365_home",
        "b365_draw",
        "b365_away",
        "b365_home_close",
        "b365_draw_close",
        "b365_away_close",
        "pinnacle_home",
        "pinnacle_draw",
        "pinnacle_away",
        "pinnacle_home_close",
        "pinnacle_draw_close",
        "pinnacle_away_close",
        "avg_home",
        "avg_draw",
        "avg_away",
        "avg_home_close",
        "avg_draw_close",
        "avg_away_close",
    ]
    present: List[str] = [col for col in keep if col in with_elo.columns]
    panel: pd.DataFrame = with_elo[present].copy()
    panel["home_goals"] = pd.to_numeric(panel["home_goals"], errors="coerce")
    panel["away_goals"] = pd.to_numeric(panel["away_goals"], errors="coerce")
    panel = panel.dropna(
        subset=["home_xg", "away_xg", "home_odds", "draw_odds", "away_odds", "result"]
    )
    panel = panel.sort_values("kickoff").reset_index(drop=True)

    coverage: pd.DataFrame = _coverage_report(understat, odds, panel)
    return panel, coverage


def _coverage_report(
    understat: pd.DataFrame,
    odds: pd.DataFrame,
    panel: pd.DataFrame,
) -> pd.DataFrame:
    rows: List[dict[str, object]] = []
    for league in sorted(set(understat["league"]).union(odds["league"])):
        us_n: int = int((understat["league"] == league).sum())
        fd_n: int = int((odds["league"] == league).sum())
        joined_n: int = int((panel["league"] == league).sum())
        rows.append(
            {
                "league": league,
                "understat_matches": us_n,
                "odds_matches": fd_n,
                "joined_matches": joined_n,
                "join_rate": joined_n / us_n if us_n else 0.0,
            }
        )
    return pd.DataFrame(rows)
