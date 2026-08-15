"""ClubElo ratings as-of the day before kickoff (no same-day leakage)."""

from __future__ import annotations

import hashlib
import io
from datetime import date
from pathlib import Path
from typing import Iterable, List, Optional

import pandas as pd
from requests import Session

from football_prediction.ingest.http import cached_get, make_session
from football_prediction.ingest.squads import CLUBELO_COUNTRY_TO_LEAGUE, squad_for_season
from football_prediction.ingest.team_names import clubelo_slug, normalize_team_name


def fetch_clubelo_histories(
    team_names: Iterable[str],
    cache_dir: Path,
    refresh: bool = False,
    session: Session | None = None,
) -> pd.DataFrame:
    http: Session = session or make_session()
    frames: List[pd.DataFrame] = []
    missing: List[str] = []
    for name in sorted(set(team_names)):
        slug: Optional[str] = clubelo_slug(name)
        if slug is None:
            missing.append(name)
            continue
        url: str = f"http://api.clubelo.com/{slug}"
        cache_path: Path = cache_dir / "clubelo" / f"{slug}.csv"
        try:
            raw: bytes = cached_get(http, url, cache_path, refresh=refresh)
            history: pd.DataFrame = pd.read_csv(io.BytesIO(raw))
        except Exception:
            missing.append(name)
            continue
        if history.empty or "Elo" not in history.columns:
            if cache_path.exists() and cache_path.stat().st_size < 200:
                cache_path.unlink()
            missing.append(name)
            continue
        history["team"] = name
        frames.append(history)
    if missing:
        print(f"ClubElo missing {len(missing)} teams: {missing[:12]}")
    if not frames:
        raise RuntimeError("No ClubElo histories downloaded")
    combined: pd.DataFrame = pd.concat(frames, ignore_index=True)
    combined["From"] = pd.to_datetime(combined["From"])
    combined["To"] = pd.to_datetime(combined["To"])
    combined["elo"] = pd.to_numeric(combined["Elo"], errors="coerce")
    return combined[["team", "From", "To", "elo"]].dropna(subset=["elo"])


def attach_elo(matches: pd.DataFrame, history: pd.DataFrame) -> pd.DataFrame:
    """Join the ClubElo rating in force the day before each kickoff."""
    out: pd.DataFrame = matches.copy()
    out["kickoff"] = pd.to_datetime(out["kickoff"])
    as_of: pd.Series = out["kickoff"] - pd.Timedelta(days=1)
    ranked: pd.DataFrame = history.sort_values(["team", "From"])
    out["home_elo"] = _lookup_elo(out["home_team"], as_of, ranked)
    out["away_elo"] = _lookup_elo(out["away_team"], as_of, ranked)
    return out


def _lookup_elo(
    teams: pd.Series,
    as_of: pd.Series,
    history: pd.DataFrame,
) -> pd.Series:
    left: pd.DataFrame = pd.DataFrame(
        {"team": teams.to_numpy(), "as_of": pd.to_datetime(as_of).to_numpy()}
    )
    left["row_id"] = range(len(left))
    history_by_team: dict[str, pd.DataFrame] = {
        str(team): group.sort_values("From") for team, group in history.groupby("team")
    }
    pieces: List[pd.DataFrame] = []
    for team, group in left.groupby("team", sort=False):
        ordered: pd.DataFrame = group.sort_values("as_of")
        team_history: Optional[pd.DataFrame] = history_by_team.get(str(team))
        if team_history is None or team_history.empty:
            missing: pd.DataFrame = ordered.copy()
            missing["elo"] = pd.NA
            pieces.append(missing)
            continue
        pieces.append(
            pd.merge_asof(
                ordered,
                team_history,
                left_on="as_of",
                right_on="From",
                direction="backward",
            )
        )
    combined: pd.DataFrame = pd.concat(pieces, ignore_index=True)
    return combined.sort_values("row_id")["elo"].reset_index(drop=True)


def elo_on_date(
    team_history: Optional[pd.DataFrame],
    as_of: date,
) -> Optional[float]:
    """Rating in force the day before `as_of`, so today's result cannot leak in."""
    if team_history is None or team_history.empty:
        return None
    cutoff: pd.Timestamp = pd.Timestamp(as_of) - pd.Timedelta(days=1)
    active: pd.DataFrame = team_history[
        (team_history["From"] <= cutoff) & (team_history["To"] >= cutoff)
    ]
    if active.empty:
        earlier: pd.DataFrame = team_history[team_history["From"] <= cutoff]
        if earlier.empty:
            return None
        return float(earlier.iloc[-1]["elo"])
    return float(active.iloc[-1]["elo"])


def fetch_clubelo_upcoming_fixtures(
    season: int,
    cache_dir: Path,
    kickoff_from: pd.Timestamp | None = None,
    kickoff_to: pd.Timestamp | None = None,
    refresh: bool = True,
    session: Session | None = None,
) -> pd.DataFrame:
    """Near-term ClubElo fixtures, restricted to the current Big 5 squads.

    ClubElo’s /Fixtures dump mixes top flights with second divisions and
    only covers the next few days. Squad filtering drops Championship /
    2. Bundesliga rows.
    """
    http: Session = session or make_session()
    cache_path: Path = cache_dir / "clubelo" / "fixtures.csv"
    raw: bytes = cached_get(
        http,
        "http://api.clubelo.com/Fixtures",
        cache_path,
        refresh=refresh,
    )
    try:
        frame: pd.DataFrame = pd.read_csv(io.BytesIO(raw))
    except Exception as exc:
        raise RuntimeError("Could not parse ClubElo fixtures CSV") from exc
    if frame.empty:
        return frame

    squads = squad_for_season(season)
    rows: List[dict[str, object]] = []
    for row in frame.itertuples(index=False):
        league: str | None = CLUBELO_COUNTRY_TO_LEAGUE.get(str(row.Country))
        if league is None:
            continue
        home_team: str = normalize_team_name(str(row.Home))
        away_team: str = normalize_team_name(str(row.Away))
        allowed: set[str] = squads[league]
        if home_team not in allowed or away_team not in allowed:
            continue
        kickoff: pd.Timestamp = pd.to_datetime(str(row.Date)) + pd.Timedelta(hours=15)
        source_key: str = f"{league}|{kickoff.date()}|{home_team}|{away_team}"
        source_id: int = int(hashlib.sha1(source_key.encode("utf-8")).hexdigest()[:8], 16)
        rows.append(
            {
                "source_id": source_id,
                "league": league,
                "season": season,
                "kickoff": kickoff,
                "home_team": home_team,
                "away_team": away_team,
                "home_team_raw": str(row.Home),
                "away_team_raw": str(row.Away),
                "result": None,
            }
        )
    upcoming: pd.DataFrame = pd.DataFrame(rows)
    if upcoming.empty:
        return upcoming
    if kickoff_from is not None:
        upcoming = upcoming[upcoming["kickoff"] >= pd.Timestamp(kickoff_from)]
    if kickoff_to is not None:
        upcoming = upcoming[upcoming["kickoff"] <= pd.Timestamp(kickoff_to)]
    return upcoming.sort_values("kickoff").reset_index(drop=True)
