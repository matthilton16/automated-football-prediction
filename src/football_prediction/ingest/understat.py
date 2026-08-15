"""Understat league dump: xG, npxG, PPDA, and results for the Big 5."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
from requests import Session

from football_prediction.ingest.http import cached_get, make_session
from football_prediction.ingest.team_names import normalize_team_name

UNDERSTAT_SLUGS: Dict[str, str] = {
    "ENG-Premier League": "EPL",
    "ESP-La Liga": "La_liga",
    "GER-Bundesliga": "Bundesliga",
    "ITA-Serie A": "Serie_A",
    "FRA-Ligue 1": "Ligue_1",
}


def _ppda_value(ppda: Dict[str, Any]) -> float:
    attacking_passes: float = float(ppda.get("att") or 0.0)
    defensive_actions: float = float(ppda.get("def") or 0.0)
    if defensive_actions == 0.0:
        return float("nan")
    return attacking_passes / defensive_actions


def fetch_understat_matches(
    leagues: List[str],
    start_season: int,
    end_season: int,
    cache_dir: Path,
    refresh: bool = False,
    session: Session | None = None,
) -> pd.DataFrame:
    http: Session = session or make_session()
    needs_download: bool = refresh or any(
        not (cache_dir / "understat" / f"{UNDERSTAT_SLUGS[league]}_{season}.json").exists()
        for league in leagues
        for season in range(start_season, end_season + 1)
    )
    if needs_download:
        try:
            http.get("https://understat.com", timeout=30)
        except Exception as exc:
            raise RuntimeError(
                "Could not open Understat homepage for session cookies"
            ) from exc

    rows: List[Dict[str, Any]] = []
    for league in leagues:
        slug: str = UNDERSTAT_SLUGS[league]
        for season in range(start_season, end_season + 1):
            payload: Dict[str, Any] = _load_league_season(
                http, cache_dir, slug, season, refresh
            )
            rows.extend(_parse_league_season(league, season, payload))
    if not rows:
        raise RuntimeError("Understat returned no matches")
    frame: pd.DataFrame = pd.DataFrame(rows)
    frame["kickoff"] = pd.to_datetime(frame["kickoff"])
    return frame.sort_values("kickoff").reset_index(drop=True)


def _load_league_season(
    session: Session,
    cache_dir: Path,
    slug: str,
    season: int,
    refresh: bool,
) -> Dict[str, Any]:
    url: str = f"https://understat.com/getLeagueData/{slug}/{season}"
    cache_path: Path = cache_dir / "understat" / f"{slug}_{season}.json"
    raw: bytes = cached_get(
        session,
        url,
        cache_path,
        extra_headers={"X-Requested-With": "XMLHttpRequest"},
        refresh=refresh,
    )
    try:
        payload: Dict[str, Any] = json.loads(raw.decode("utf-8"))
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Understat JSON was invalid for {slug} {season}") from exc
    return payload


def _parse_league_season(
    league: str,
    season: int,
    payload: Dict[str, Any],
) -> List[Dict[str, Any]]:
    dates: List[Dict[str, Any]] = payload.get("dates") or []
    teams: Dict[str, Any] = payload.get("teams") or {}
    match_by_id: Dict[str, Dict[str, Any]] = {}
    for match in dates:
        if not match.get("isResult"):
            continue
        match_id: str = str(match["id"])
        match_by_id[match_id] = {
            "source_id": int(match_id),
            "league": league,
            "season": season,
            "kickoff": match["datetime"],
            "home_team": normalize_team_name(str(match["h"]["title"])),
            "away_team": normalize_team_name(str(match["a"]["title"])),
            "home_team_raw": str(match["h"]["title"]),
            "away_team_raw": str(match["a"]["title"]),
            "home_goals": int(match["goals"]["h"]),
            "away_goals": int(match["goals"]["a"]),
            "home_xg": float(match["xG"]["h"]),
            "away_xg": float(match["xG"]["a"]),
        }

    date_team_to_match: Dict[tuple[str, str], str] = {}
    for match in dates:
        match_id = str(match["id"])
        date_team_to_match[(str(match["datetime"]), str(match["h"]["id"]))] = match_id
        date_team_to_match[(str(match["datetime"]), str(match["a"]["id"]))] = match_id

    for team in teams.values():
        team_id: str = str(team["id"])
        for game in team.get("history") or []:
            match_id = date_team_to_match.get((str(game["date"]), team_id), "")
            if match_id not in match_by_id:
                continue
            prefix: str = "home" if game["h_a"] == "h" else "away"
            match_by_id[match_id][f"{prefix}_npxg"] = float(game["npxG"])
            match_by_id[match_id][f"{prefix}_xg_against"] = float(game["xGA"])
            match_by_id[match_id][f"{prefix}_ppda"] = _ppda_value(game["ppda"])
            match_by_id[match_id][f"{prefix}_deep"] = float(game["deep"])
            match_by_id[match_id][f"{prefix}_xpts"] = float(game["xpts"])

    return list(match_by_id.values())


def fetch_upcoming_fixtures(
    leagues: List[str],
    season: int,
    cache_dir: Path,
    kickoff_from: pd.Timestamp | None = None,
    kickoff_to: pd.Timestamp | None = None,
    refresh: bool = True,
    session: Session | None = None,
) -> pd.DataFrame:
    """Unplayed Understat fixtures for a season, optionally clipped to a window."""
    http: Session = session or make_session()
    try:
        http.get("https://understat.com", timeout=30)
    except Exception as exc:
        raise RuntimeError("Could not open Understat homepage for session cookies") from exc

    rows: List[Dict[str, Any]] = []
    for league in leagues:
        slug: str = UNDERSTAT_SLUGS[league]
        payload: Dict[str, Any] = _load_league_season(http, cache_dir, slug, season, refresh)
        rows.extend(_parse_upcoming_season(league, season, payload))
    frame: pd.DataFrame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    frame["kickoff"] = pd.to_datetime(frame["kickoff"])
    if kickoff_from is not None:
        frame = frame[frame["kickoff"] >= pd.Timestamp(kickoff_from)]
    if kickoff_to is not None:
        frame = frame[frame["kickoff"] <= pd.Timestamp(kickoff_to)]
    return frame.sort_values("kickoff").reset_index(drop=True)


def _parse_upcoming_season(
    league: str,
    season: int,
    payload: Dict[str, Any],
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for match in payload.get("dates") or []:
        if match.get("isResult"):
            continue
        home: Dict[str, Any] = match.get("h") or {}
        away: Dict[str, Any] = match.get("a") or {}
        home_title: str = str(home.get("title") or "")
        away_title: str = str(away.get("title") or "")
        if not home_title or not away_title:
            continue
        rows.append(
            {
                "source_id": int(match["id"]),
                "league": league,
                "season": season,
                "kickoff": match["datetime"],
                "home_team": normalize_team_name(home_title),
                "away_team": normalize_team_name(away_title),
                "home_team_raw": home_title,
                "away_team_raw": away_title,
                "result": None,
            }
        )
    return rows
