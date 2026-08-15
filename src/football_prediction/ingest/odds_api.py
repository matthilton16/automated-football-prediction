"""Live 1X2 odds from The Odds API (Pinnacle + Bet365).

The trained model’s first features are Pinnacle implied probabilities, and
Kelly is sized against Bet365. football-data.co.uk only publishes after the
match, so upcoming predictions need a live snapshot. The Odds API free tier
is 500 requests/month: https://the-odds-api.com/
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import pandas as pd
from requests import Session

from football_prediction.betting.kelly import implied_probabilities
from football_prediction.ingest.http import make_session
from football_prediction.ingest.team_names import normalize_team_name

ODDS_API_BASE: str = "https://api.the-odds-api.com/v4"
ODDS_SPORT_KEYS: Dict[str, str] = {
    "ENG-Premier League": "soccer_epl",
    "ESP-La Liga": "soccer_spain_la_liga",
    "GER-Bundesliga": "soccer_germany_bundesliga",
    "ITA-Serie A": "soccer_italy_serie_a",
    "FRA-Ligue 1": "soccer_france_ligue_one",
}
PINNACLE_KEY: str = "pinnacle"
BET365_KEY: str = "bet365"


def fetch_live_odds(
    leagues: List[str],
    api_key: str,
    session: Session | None = None,
) -> pd.DataFrame:
    if not api_key.strip():
        raise ValueError("The Odds API key is empty")
    http: Session = session or make_session()
    frames: List[pd.DataFrame] = []
    for league in leagues:
        sport_key: str = ODDS_SPORT_KEYS[league]
        url: str = f"{ODDS_API_BASE}/sports/{sport_key}/odds"
        try:
            response = http.get(
                url,
                params={
                    "apiKey": api_key,
                    "regions": "uk,eu",
                    "markets": "h2h",
                    "oddsFormat": "decimal",
                    "bookmakers": f"{PINNACLE_KEY},{BET365_KEY}",
                },
                timeout=30,
            )
            response.raise_for_status()
            payload: Any = response.json()
        except Exception as exc:
            raise RuntimeError(f"The Odds API request failed for {league}") from exc
        if not isinstance(payload, list):
            raise RuntimeError(f"The Odds API returned an unexpected payload for {league}")
        frames.append(_events_to_frame(league, payload))
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def attach_live_odds(fixtures: pd.DataFrame, odds: pd.DataFrame) -> pd.DataFrame:
    """Join live Pinnacle/Bet365 onto upcoming fixtures by normalised team names."""
    out: pd.DataFrame = fixtures.copy()
    if odds.empty:
        return out
    left: pd.DataFrame = out.copy()
    left["_home_key"] = left["home_team"].map(normalize_team_name)
    left["_away_key"] = left["away_team"].map(normalize_team_name)
    right: pd.DataFrame = odds.copy()
    right["_home_key"] = right["home_team"].map(normalize_team_name)
    right["_away_key"] = right["away_team"].map(normalize_team_name)
    keep: List[str] = [
        "_home_key",
        "_away_key",
        "pinnacle_home",
        "pinnacle_draw",
        "pinnacle_away",
        "b365_home",
        "b365_draw",
        "b365_away",
        "home_odds",
        "draw_odds",
        "away_odds",
    ]
    present: List[str] = [col for col in keep if col in right.columns]
    merged: pd.DataFrame = left.merge(
        right[present],
        on=["_home_key", "_away_key"],
        how="left",
        suffixes=("", "_odds"),
    )
    for column in (
        "pinnacle_home",
        "pinnacle_draw",
        "pinnacle_away",
        "b365_home",
        "b365_draw",
        "b365_away",
        "home_odds",
        "draw_odds",
        "away_odds",
    ):
        odds_col: str = f"{column}_odds"
        if odds_col in merged.columns:
            if column in merged.columns:
                merged[column] = merged[column].combine_first(merged[odds_col])
            else:
                merged[column] = merged[odds_col]
            merged = merged.drop(columns=[odds_col])
    return merged.drop(columns=["_home_key", "_away_key"])


def load_odds_csv(path: str) -> pd.DataFrame:
    try:
        frame: pd.DataFrame = pd.read_csv(path)
    except Exception as exc:
        raise RuntimeError(f"Could not read odds CSV {path}") from exc
    required: List[str] = ["home_team", "away_team"]
    missing: List[str] = [col for col in required if col not in frame.columns]
    if missing:
        raise ValueError(f"Odds CSV missing columns: {missing}")
    frame["home_team"] = frame["home_team"].map(normalize_team_name)
    frame["away_team"] = frame["away_team"].map(normalize_team_name)
    if "home_odds" not in frame.columns and "b365_home" in frame.columns:
        frame["home_odds"] = frame["b365_home"]
        frame["draw_odds"] = frame["b365_draw"]
        frame["away_odds"] = frame["b365_away"]
    return frame


def market_from_live_odds(
    pinnacle_home: float,
    pinnacle_draw: float,
    pinnacle_away: float,
    b365_home: float,
    b365_draw: float,
    b365_away: float,
) -> Dict[str, float]:
    pin_home, pin_draw, _pin_away = implied_probabilities(
        pinnacle_home, pinnacle_draw, pinnacle_away
    )
    b365_h, _b365_d, _b365_a = implied_probabilities(b365_home, b365_draw, b365_away)
    return {
        "market_pinnacle_home": pin_home,
        "market_pinnacle_draw": pin_draw,
        "market_home_move": 0.0,
        "market_pinnacle_minus_b365": pin_home - b365_h,
    }


def _events_to_frame(league: str, events: List[Dict[str, Any]]) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for event in events:
        home_raw: str = str(event.get("home_team") or "")
        away_raw: str = str(event.get("away_team") or "")
        if not home_raw or not away_raw:
            continue
        pin: Optional[Dict[str, float]] = _h2h_prices(event, PINNACLE_KEY, home_raw, away_raw)
        b365: Optional[Dict[str, float]] = _h2h_prices(event, BET365_KEY, home_raw, away_raw)
        if pin is None and b365 is None:
            continue
        row: Dict[str, Any] = {
            "league": league,
            "kickoff": event.get("commence_time"),
            "home_team": normalize_team_name(home_raw),
            "away_team": normalize_team_name(away_raw),
            "home_team_raw": home_raw,
            "away_team_raw": away_raw,
        }
        if pin is not None:
            row["pinnacle_home"] = pin["home"]
            row["pinnacle_draw"] = pin["draw"]
            row["pinnacle_away"] = pin["away"]
        if b365 is not None:
            row["b365_home"] = b365["home"]
            row["b365_draw"] = b365["draw"]
            row["b365_away"] = b365["away"]
            row["home_odds"] = b365["home"]
            row["draw_odds"] = b365["draw"]
            row["away_odds"] = b365["away"]
        elif pin is not None:
            row["home_odds"] = pin["home"]
            row["draw_odds"] = pin["draw"]
            row["away_odds"] = pin["away"]
        rows.append(row)
    return pd.DataFrame(rows)


def _h2h_prices(
    event: Dict[str, Any],
    bookmaker_key: str,
    home_raw: str,
    away_raw: str,
) -> Optional[Dict[str, float]]:
    for bookmaker in event.get("bookmakers") or []:
        if str(bookmaker.get("key")) != bookmaker_key:
            continue
        for market in bookmaker.get("markets") or []:
            if str(market.get("key")) != "h2h":
                continue
            prices: Dict[str, float] = {}
            for outcome in market.get("outcomes") or []:
                name: str = str(outcome.get("name") or "")
                try:
                    price: float = float(outcome.get("price"))
                except (TypeError, ValueError):
                    continue
                if name.lower() == "draw":
                    prices["draw"] = price
                elif normalize_team_name(name) == normalize_team_name(home_raw):
                    prices["home"] = price
                elif normalize_team_name(name) == normalize_team_name(away_raw):
                    prices["away"] = price
            if {"home", "draw", "away"}.issubset(prices):
                return prices
    return None
