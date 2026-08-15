"""football-data.co.uk CSVs: results and 1X2 odds."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Dict, List

import pandas as pd
from requests import Session

from football_prediction.ingest.http import cached_get, make_session
from football_prediction.ingest.team_names import normalize_team_name

FOOTBALL_DATA_CODES: Dict[str, str] = {
    "ENG-Premier League": "E0",
    "ESP-La Liga": "SP1",
    "GER-Bundesliga": "D1",
    "ITA-Serie A": "I1",
    "FRA-Ligue 1": "F1",
}


def season_code(season_start_year: int) -> str:
    return f"{season_start_year % 100:02d}{(season_start_year + 1) % 100:02d}"


def fetch_odds_matches(
    leagues: List[str],
    start_season: int,
    end_season: int,
    cache_dir: Path,
    refresh: bool = False,
    session: Session | None = None,
) -> pd.DataFrame:
    http: Session = session or make_session()
    frames: List[pd.DataFrame] = []
    for league in leagues:
        div: str = FOOTBALL_DATA_CODES[league]
        for season in range(start_season, end_season + 1):
            code: str = season_code(season)
            url: str = f"https://www.football-data.co.uk/mmz4281/{code}/{div}.csv"
            cache_path: Path = cache_dir / "football_data" / f"{div}_{code}.csv"
            raw: bytes = cached_get(http, url, cache_path, refresh=refresh)
            encoding: str = "utf-8-sig" if season >= 2024 else "latin-1"
            try:
                frame: pd.DataFrame = pd.read_csv(io.BytesIO(raw), encoding=encoding)
            except Exception as exc:
                raise RuntimeError(f"Could not parse odds CSV {div} {code}") from exc
            frame["league"] = league
            frame["season"] = season
            frames.append(frame)
    if not frames:
        raise RuntimeError("football-data.co.uk returned no matches")
    combined: pd.DataFrame = pd.concat(frames, ignore_index=True, sort=False)
    return _standardise(combined)


def _standardise(frame: pd.DataFrame) -> pd.DataFrame:
    renamed: pd.DataFrame = frame.rename(
        columns={
            "HomeTeam": "home_team_raw",
            "AwayTeam": "away_team_raw",
            "FTHG": "home_goals",
            "FTAG": "away_goals",
            "FTR": "result",
            "B365H": "b365_home",
            "B365D": "b365_draw",
            "B365A": "b365_away",
            "B365CH": "b365_home_close",
            "B365CD": "b365_draw_close",
            "B365CA": "b365_away_close",
            "AvgH": "avg_home",
            "AvgD": "avg_draw",
            "AvgA": "avg_away",
            "AvgCH": "avg_home_close",
            "AvgCD": "avg_draw_close",
            "AvgCA": "avg_away_close",
            "PSH": "pinnacle_home",
            "PSD": "pinnacle_draw",
            "PSA": "pinnacle_away",
            "PSCH": "pinnacle_home_close",
            "PSCD": "pinnacle_draw_close",
            "PSCA": "pinnacle_away_close",
        }
    )
    renamed = renamed.dropna(subset=["home_team_raw", "away_team_raw", "result"])
    renamed["home_team"] = renamed["home_team_raw"].map(normalize_team_name)
    renamed["away_team"] = renamed["away_team_raw"].map(normalize_team_name)
    kickoff_time: pd.Series = (
        renamed["Time"].fillna("15:00") if "Time" in renamed.columns else "15:00"
    )
    renamed["kickoff"] = pd.to_datetime(
        renamed["Date"].astype(str) + " " + pd.Series(kickoff_time, index=renamed.index).astype(str),
        dayfirst=True,
        format="mixed",
    )
    renamed["home_odds"] = _first_odds(
        renamed, ["b365_home_close", "b365_home", "avg_home", "pinnacle_home"]
    )
    renamed["draw_odds"] = _first_odds(
        renamed, ["b365_draw_close", "b365_draw", "avg_draw", "pinnacle_draw"]
    )
    renamed["away_odds"] = _first_odds(
        renamed, ["b365_away_close", "b365_away", "avg_away", "pinnacle_away"]
    )
    keep: List[str] = [
        "league",
        "season",
        "kickoff",
        "home_team",
        "away_team",
        "home_team_raw",
        "away_team_raw",
        "home_goals",
        "away_goals",
        "result",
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
    present: List[str] = [col for col in keep if col in renamed.columns]
    out: pd.DataFrame = renamed[present].copy()
    for column in present:
        if column in {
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
        }:
            out[column] = pd.to_numeric(out[column], errors="coerce")
    return out


def _first_odds(frame: pd.DataFrame, columns: List[str]) -> pd.Series:
    series: pd.Series | None = None
    for column in columns:
        if column not in frame.columns:
            continue
        numeric: pd.Series = pd.to_numeric(frame[column], errors="coerce")
        series = numeric if series is None else series.combine_first(numeric)
    if series is None:
        raise RuntimeError("Odds CSV has no 1X2 odds columns")
    return series
