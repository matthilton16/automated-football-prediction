"""Market features from Pinnacle, consensus Avg, and Bet365 lines.

These are available at betting time, so they are not outcome leakage.
Pinnacle is the sharp book; Bet365 is the one we bet. football-data.co.uk
dropped Pinnacle after January 2026, so consensus Avg is the next-best
proxy, then Bet365. Line movement is a cheap proxy for late news
(lineups, injuries) without a paid injury feed.
"""

from __future__ import annotations

from typing import Tuple

import pandas as pd

from football_prediction.betting.kelly import implied_probabilities

ImpliedTriple = Tuple[pd.Series, pd.Series, pd.Series]


def attach_market_features(panel: pd.DataFrame) -> pd.DataFrame:
    out: pd.DataFrame = panel.copy()
    pin_close = _implied_triple(
        out, "pinnacle_home_close", "pinnacle_draw_close", "pinnacle_away_close"
    )
    pin_open = _implied_triple(out, "pinnacle_home", "pinnacle_draw", "pinnacle_away")
    avg_close = _implied_triple(
        out, "avg_home_close", "avg_draw_close", "avg_away_close"
    )
    avg_open = _implied_triple(out, "avg_home", "avg_draw", "avg_away")
    b365_close = _implied_triple(
        out, "b365_home_close", "b365_draw_close", "b365_away_close"
    )
    b365_open = _implied_triple(out, "b365_home", "b365_draw", "b365_away")

    pin_any = _coalesce_triples(pin_close, pin_open)
    avg_any = _coalesce_triples(avg_close, avg_open)
    b365_any = _coalesce_triples(b365_close, b365_open)
    sharp = _coalesce_triples(_coalesce_triples(pin_any, avg_any), b365_any)
    pin_home, pin_draw, _pin_away = sharp
    b365_home, _b365_draw, _b365_away = b365_any
    move_home, _move_draw, _move_away = _coalesce_triples(
        _coalesce_triples(
            _triple_delta(pin_close, pin_open),
            _triple_delta(avg_close, avg_open),
        ),
        _triple_delta(b365_close, b365_open),
    )
    out["market_pinnacle_home"] = pin_home
    out["market_pinnacle_draw"] = pin_draw
    out["market_home_move"] = move_home.fillna(0.0)
    out["market_pinnacle_minus_b365"] = (pin_home - b365_home).fillna(0.0)
    out["odds_source"] = _odds_source(pin_any, avg_any, b365_any)
    return out


def _odds_source(pin: ImpliedTriple, avg: ImpliedTriple, b365: ImpliedTriple) -> pd.Series:
    source: pd.Series = pd.Series("missing", index=pin[0].index, dtype=object)
    source = source.mask(b365[0].notna(), "b365")
    source = source.mask(avg[0].notna(), "avg")
    source = source.mask(pin[0].notna(), "pinnacle")
    return source


def _implied_triple(
    frame: pd.DataFrame, home_col: str, draw_col: str, away_col: str
) -> ImpliedTriple:
    n: int = len(frame)
    home = pd.Series([float("nan")] * n, index=frame.index, dtype=float)
    draw = pd.Series([float("nan")] * n, index=frame.index, dtype=float)
    away = pd.Series([float("nan")] * n, index=frame.index, dtype=float)
    if not {home_col, draw_col, away_col}.issubset(frame.columns):
        return home, draw, away
    for idx, row in frame[[home_col, draw_col, away_col]].iterrows():
        try:
            h, d, a = implied_probabilities(
                float(row[home_col]), float(row[draw_col]), float(row[away_col])
            )
        except (TypeError, ValueError):
            continue
        home.at[idx] = h
        draw.at[idx] = d
        away.at[idx] = a
    return home, draw, away


def _coalesce_triples(primary: ImpliedTriple, fallback: ImpliedTriple) -> ImpliedTriple:
    return (
        primary[0].combine_first(fallback[0]),
        primary[1].combine_first(fallback[1]),
        primary[2].combine_first(fallback[2]),
    )


def _triple_delta(close: ImpliedTriple, opening: ImpliedTriple) -> ImpliedTriple:
    return close[0] - opening[0], close[1] - opening[1], close[2] - opening[2]
