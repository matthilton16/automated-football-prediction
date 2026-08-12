"""Market features from Pinnacle and Bet365 opening vs closing lines.

These are available at betting time, so they are not outcome leakage.
Pinnacle is the sharp book; Bet365 is the one we bet. Line movement is a
cheap proxy for late news (lineups, injuries) without a paid injury feed.
"""

from __future__ import annotations

from typing import Tuple

import pandas as pd

from football_prediction.betting.kelly import implied_probabilities


def attach_market_features(panel: pd.DataFrame) -> pd.DataFrame:
    out: pd.DataFrame = panel.copy()
    pin_close = _implied_triple(
        out, "pinnacle_home_close", "pinnacle_draw_close", "pinnacle_away_close"
    )
    pin_open = _implied_triple(out, "pinnacle_home", "pinnacle_draw", "pinnacle_away")
    b365_close = _implied_triple(
        out, "b365_home_close", "b365_draw_close", "b365_away_close"
    )
    b365_open = _implied_triple(out, "b365_home", "b365_draw", "b365_away")

    pin_home, pin_draw, _pin_away = _coalesce_triples(pin_close, pin_open)
    b365_home, _b365_draw, _b365_away = _coalesce_triples(b365_close, b365_open)
    move_home, _move_draw, _move_away = _coalesce_triples(
        _triple_delta(pin_close, pin_open),
        _triple_delta(b365_close, b365_open),
    )
    out["market_pinnacle_home"] = pin_home
    out["market_pinnacle_draw"] = pin_draw
    out["market_home_move"] = move_home.fillna(0.0)
    out["market_pinnacle_minus_b365"] = (pin_home - b365_home).fillna(0.0)
    return out


def _implied_triple(
    frame: pd.DataFrame, home_col: str, draw_col: str, away_col: str
) -> Tuple[pd.Series, pd.Series, pd.Series]:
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


def _coalesce_triples(
    primary: Tuple[pd.Series, pd.Series, pd.Series],
    fallback: Tuple[pd.Series, pd.Series, pd.Series],
) -> Tuple[pd.Series, pd.Series, pd.Series]:
    return (
        primary[0].combine_first(fallback[0]),
        primary[1].combine_first(fallback[1]),
        primary[2].combine_first(fallback[2]),
    )


def _triple_delta(
    close: Tuple[pd.Series, pd.Series, pd.Series],
    opening: Tuple[pd.Series, pd.Series, pd.Series],
) -> Tuple[pd.Series, pd.Series, pd.Series]:
    return close[0] - opening[0], close[1] - opening[1], close[2] - opening[2]
