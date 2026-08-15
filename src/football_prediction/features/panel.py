"""Leak-free thesis features from a chronological match panel.

History for a team is updated only *after* that team's features are computed,
so rolling xG, rest, and momentum never see the match being predicted.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List

import pandas as pd

from football_prediction.features.transforms import (
    difference_feature_row,
    expected_score,
    home_minus_away,
    momentum_slope_and_projection,
    rolling_mean,
    update_elo,
)
from football_prediction.features.market import attach_market_features

ELO_K: float = 50.0
INITIAL_METRIC_ELO: float = 1500.0


@dataclass
class PriorGame:
    kickoff: datetime
    is_home: bool
    xg_for: float
    xg_against: float
    npxg_for: float
    xa_for: float
    xa_against: float
    xg_chain: float
    xg_chain_against: float
    xg_buildup: float
    ppda: float
    deep: float
    points: int
    season: int


@dataclass
class MetricElo:
    xg: float = INITIAL_METRIC_ELO
    chain: float = INITIAL_METRIC_ELO


def result_points(result: str, is_home: bool) -> int:
    if result == "D":
        return 1
    if result == "H":
        return 3 if is_home else 0
    if result == "A":
        return 0 if is_home else 3
    raise ValueError(f"Unknown result {result}")


def build_feature_table(panel: pd.DataFrame, lookback_matches: int) -> pd.DataFrame:
    if lookback_matches < 2:
        raise ValueError("lookback_matches must be at least 2 for momentum features")
    working: pd.DataFrame = panel
    if any(
        col in panel.columns
        for col in ("pinnacle_home", "b365_home", "pinnacle_home_close", "avg_home")
    ):
        working = attach_market_features(panel)
    ordered: pd.DataFrame = working.sort_values("kickoff").reset_index(drop=True)
    history: Dict[str, List[PriorGame]] = {}
    metric_elo: Dict[str, MetricElo] = {}
    rows: List[Dict[str, object]] = []

    for row in ordered.itertuples(index=False):
        kickoff: datetime = pd.Timestamp(row.kickoff).to_pydatetime()
        home_priors: List[PriorGame] = history.get(row.home_team, [])
        away_priors: List[PriorGame] = history.get(row.away_team, [])
        season: int = int(row.season)
        if (
            len(home_priors) >= lookback_matches
            and len(away_priors) >= lookback_matches
            and _history_is_current(home_priors, season)
            and _history_is_current(away_priors, season)
            and _has_elo(row)
        ):
            try:
                home_feats: Dict[str, float] = _team_features(
                    home_priors, kickoff, season, lookback_matches, venue="home"
                )
                away_feats: Dict[str, float] = _team_features(
                    away_priors, kickoff, season, lookback_matches, venue="away"
                )
                diffs: Dict[str, float] = difference_feature_row(home_feats, away_feats)
                diffs["diff_elo"] = home_minus_away(float(row.home_elo), float(row.away_elo))
                home_state: MetricElo = metric_elo.get(row.home_team, MetricElo())
                away_state: MetricElo = metric_elo.get(row.away_team, MetricElo())
                diffs["diff_xg_elo"] = home_minus_away(home_state.xg, away_state.xg)
                diffs["diff_chain_elo"] = home_minus_away(home_state.chain, away_state.chain)
                _add_lineup_diffs(diffs, row)
                completed: bool = _is_completed(row)
                feature_row: Dict[str, object] = {
                    "source_id": int(row.source_id),
                    "league": row.league,
                    "season": season,
                    "kickoff": kickoff,
                    "home_team": row.home_team,
                    "away_team": row.away_team,
                    "result": str(row.result) if completed else None,
                    "home_odds": _optional_float(getattr(row, "home_odds", None)),
                    "draw_odds": _optional_float(getattr(row, "draw_odds", None)),
                    "away_odds": _optional_float(getattr(row, "away_odds", None)),
                    **diffs,
                }
                _add_market_columns(feature_row, row)
                rows.append(feature_row)
            except ValueError:
                pass

        if not _is_completed(row):
            continue
        history.setdefault(row.home_team, []).append(_prior_from_row(row, is_home=True))
        history.setdefault(row.away_team, []).append(_prior_from_row(row, is_home=False))
        _update_metric_elo(
            metric_elo,
            str(row.home_team),
            str(row.away_team),
            _optional_float(getattr(row, "home_xg", None)),
            _optional_float(getattr(row, "away_xg", None)),
            attr="xg",
        )
        _update_metric_elo(
            metric_elo,
            str(row.home_team),
            str(row.away_team),
            _optional_float(getattr(row, "home_xg_chain", None)),
            _optional_float(getattr(row, "away_xg_chain", None)),
            attr="chain",
        )

    if not rows:
        raise RuntimeError("No matches had enough prior history to build features")
    return pd.DataFrame(rows)


def upcoming_feature_table(
    history_panel: pd.DataFrame,
    upcoming: pd.DataFrame,
    lookback_matches: int,
) -> pd.DataFrame:
    """Build leak-free features for unplayed fixtures from completed history."""
    if upcoming.empty:
        return upcoming.copy()
    combined: pd.DataFrame = pd.concat(
        [history_panel, upcoming], ignore_index=True, sort=False
    )
    features: pd.DataFrame = build_feature_table(combined, lookback_matches)
    upcoming_ids: set[int] = {int(match_id) for match_id in upcoming["source_id"].tolist()}
    scored: pd.DataFrame = features[features["source_id"].map(int).isin(upcoming_ids)].copy()
    return scored.reset_index(drop=True)


def _prior_from_row(row: object, is_home: bool) -> PriorGame:
    kickoff: datetime = pd.Timestamp(getattr(row, "kickoff")).to_pydatetime()
    prefix: str = "home" if is_home else "away"
    return PriorGame(
        kickoff=kickoff,
        is_home=is_home,
        xg_for=float(getattr(row, f"{prefix}_xg")),
        xg_against=float(getattr(row, f"{prefix}_xg_conceded")),
        npxg_for=_optional_float(getattr(row, f"{prefix}_npxg", None)),
        xa_for=_optional_float(getattr(row, f"{prefix}_xa", None)),
        xa_against=_optional_float(getattr(row, f"{prefix}_xa_conceded", None)),
        xg_chain=_optional_float(getattr(row, f"{prefix}_xg_chain", None)),
        xg_chain_against=_optional_float(getattr(row, f"{prefix}_xg_chain_conceded", None)),
        xg_buildup=_optional_float(getattr(row, f"{prefix}_xg_buildup", None)),
        ppda=_optional_float(getattr(row, f"{prefix}_ppda", None)),
        deep=_optional_float(getattr(row, f"{prefix}_deep", None)),
        points=result_points(str(row.result), is_home),
        season=int(row.season),
    )


def _is_completed(row: object) -> bool:
    result: object = getattr(row, "result", None)
    if result not in {"H", "D", "A"}:
        return False
    return pd.notna(_optional_float(getattr(row, "home_xg", None))) and pd.notna(
        _optional_float(getattr(row, "away_xg", None))
    )


def _history_is_current(priors: List[PriorGame], season: int) -> bool:
    """Skip sides whose last panel game is more than one season away.

    Newly promoted clubs with no Big 5 history are already dropped by the
    lookback check. This stops a 2019 Paderborn row being treated as form
    for 2026/27.
    """
    return bool(priors) and priors[-1].season >= season - 2


def _has_elo(row: object) -> bool:
    home_elo: object = getattr(row, "home_elo", None)
    away_elo: object = getattr(row, "away_elo", None)
    return pd.notna(home_elo) and pd.notna(away_elo)


def _add_lineup_diffs(diffs: Dict[str, float], row: object) -> None:
    pairs: List[tuple[str, str, str]] = [
        ("diff_xi_form", "home_xi_form", "away_xi_form"),
        ("diff_xi_attack_form", "home_xi_attack_form", "away_xi_attack_form"),
        ("diff_xi_defence_form", "home_xi_defence_form", "away_xi_defence_form"),
        ("diff_missing_regulars", "home_missing_regulars", "away_missing_regulars"),
    ]
    for dest, home_name, away_name in pairs:
        home_value: float = _optional_float(getattr(row, home_name, None))
        away_value: float = _optional_float(getattr(row, away_name, None))
        if pd.isna(home_value):
            home_value = 0.0
        if pd.isna(away_value):
            away_value = 0.0
        diffs[dest] = home_minus_away(home_value, away_value)


def _add_market_columns(feature_row: Dict[str, object], row: object) -> None:
    for name in (
        "market_pinnacle_home",
        "market_pinnacle_draw",
        "market_home_move",
        "market_pinnacle_minus_b365",
    ):
        value: float = _optional_float(getattr(row, name, None))
        feature_row[name] = value
    source: object = getattr(row, "odds_source", None)
    if source is not None and not (isinstance(source, float) and pd.isna(source)):
        label: str = str(source)
        if label and label != "nan":
            feature_row["odds_source"] = label


def _optional_float(value: object) -> float:
    try:
        number: float = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return float("nan")
    if pd.isna(number):
        return float("nan")
    return number


def _update_metric_elo(
    ratings: Dict[str, MetricElo],
    home_team: str,
    away_team: str,
    home_value: float,
    away_value: float,
    attr: str,
) -> None:
    if pd.isna(home_value) or pd.isna(away_value) or (home_value + away_value) <= 0.0:
        return
    home_state: MetricElo = ratings.setdefault(home_team, MetricElo())
    away_state: MetricElo = ratings.setdefault(away_team, MetricElo())
    home_rating: float = float(getattr(home_state, attr))
    away_rating: float = float(getattr(away_state, attr))
    actual_home: float = home_value / (home_value + away_value)
    setattr(
        home_state,
        attr,
        update_elo(home_rating, actual_home, expected_score(home_rating, away_rating), ELO_K),
    )
    setattr(
        away_state,
        attr,
        update_elo(
            away_rating,
            1.0 - actual_home,
            expected_score(away_rating, home_rating),
            ELO_K,
        ),
    )


def _team_features(
    priors: List[PriorGame],
    kickoff: datetime,
    season: int,
    lookback_matches: int,
    venue: str,
) -> Dict[str, float]:
    window: List[PriorGame] = priors[-lookback_matches:]
    last_game: PriorGame = priors[-1]
    rest_days: float = float((kickoff.date() - last_game.kickoff.date()).days)
    season_points: float = float(sum(game.points for game in priors if game.season == season))
    lookback_xg: float = rolling_mean(game.xg_for for game in window)
    lookback_xg_conceded: float = rolling_mean(game.xg_against for game in window)
    lookback_npxg: float = _mean_or_fallback(window, "npxg_for", lookback_xg)
    lookback_xa: float = _mean_or_fallback(window, "xa_for", lookback_xg)
    lookback_xa_conceded: float = _mean_or_fallback(window, "xa_against", lookback_xg_conceded)
    lookback_xg_chain: float = _mean_or_fallback(window, "xg_chain", lookback_xg)
    lookback_xg_chain_conceded: float = _mean_or_fallback(
        window, "xg_chain_against", lookback_xg_conceded
    )
    lookback_xg_buildup: float = _mean_or_fallback(window, "xg_buildup", lookback_xg)
    lookback_deep: float = _mean_or_fallback(window, "deep", lookback_xg)
    ppda_values: List[float] = [game.ppda for game in window if pd.notna(game.ppda)]
    lookback_ppda: float = rolling_mean(ppda_values) if ppda_values else lookback_xg
    lookback_points: float = rolling_mean(float(game.points) for game in window)

    venue_games: List[PriorGame] = [
        game for game in priors if game.is_home == (venue == "home")
    ][-lookback_matches:]
    if len(venue_games) < 2:
        venue_games = window
    venue_xg: float = rolling_mean(game.xg_for for game in venue_games)
    venue_xg_conceded: float = rolling_mean(game.xg_against for game in venue_games)
    venue_xg_chain: float = _mean_or_fallback(venue_games, "xg_chain", venue_xg)
    venue_xa: float = _mean_or_fallback(venue_games, "xa_for", venue_xg)

    first_kickoff: datetime = window[0].kickoff
    days_from_start: List[float] = [
        float((game.kickoff.date() - first_kickoff.date()).days) for game in window
    ]
    days_to_next: float = float((kickoff.date() - first_kickoff.date()).days)
    xg_slope, xg_proj = momentum_slope_and_projection(
        [game.xg_for for game in window], days_from_start, days_to_next
    )
    xga_slope, xga_proj = momentum_slope_and_projection(
        [game.xg_against for game in window], days_from_start, days_to_next
    )
    chain_values: List[float] = _filled(window, "xg_chain", lookback_xg)
    xa_values: List[float] = _filled(window, "xa_for", lookback_xa)
    chain_slope, chain_proj = momentum_slope_and_projection(
        chain_values, days_from_start, days_to_next
    )
    xa_slope, xa_proj = momentum_slope_and_projection(xa_values, days_from_start, days_to_next)
    return {
        "rest_days": rest_days,
        "season_points": season_points,
        "lookback_points": lookback_points,
        "lookback_xg": lookback_xg,
        "lookback_xg_conceded": lookback_xg_conceded,
        "lookback_npxg": lookback_npxg,
        "lookback_xa": lookback_xa,
        "lookback_xa_conceded": lookback_xa_conceded,
        "lookback_xg_chain": lookback_xg_chain,
        "lookback_xg_chain_conceded": lookback_xg_chain_conceded,
        "lookback_xg_buildup": lookback_xg_buildup,
        "lookback_deep": lookback_deep,
        "lookback_ppda": lookback_ppda,
        "venue_xg": venue_xg,
        "venue_xg_conceded": venue_xg_conceded,
        "venue_xg_chain": venue_xg_chain,
        "venue_xa": venue_xa,
        "xg_slope": xg_slope,
        "xg_projected": xg_proj,
        "xg_conceded_slope": xga_slope,
        "xg_conceded_projected": xga_proj,
        "xg_chain_slope": chain_slope,
        "xg_chain_projected": chain_proj,
        "xa_slope": xa_slope,
        "xa_projected": xa_proj,
    }


def _mean_or_fallback(games: List[PriorGame], attr: str, fallback: float) -> float:
    values: List[float] = [
        float(getattr(game, attr)) for game in games if pd.notna(getattr(game, attr))
    ]
    if not values:
        return fallback
    return rolling_mean(values)


def _filled(games: List[PriorGame], attr: str, fallback: float) -> List[float]:
    filled: List[float] = []
    for game in games:
        value: float = float(getattr(game, attr))
        filled.append(fallback if pd.isna(value) else value)
    return filled
