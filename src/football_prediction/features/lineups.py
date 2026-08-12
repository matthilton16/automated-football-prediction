"""Leak-free lineup quality and missing-regulars from Understat rosters.

Who is in the XI is known before kickoff. Each player's form uses only
*previous* matches, so this match's xGChain cannot leak in. Missing regulars
are a free injury/rotation proxy: starters from the last five games who do
not appear today.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Dict, List, Set

import pandas as pd

STARTER_MINUTES: float = 60.0
FORM_LOOKBACK: int = 7
REGULAR_WINDOW: int = 5
REGULAR_STARTS: int = 3
ATTACK_PREFIXES: tuple[str, ...] = ("FW", "AML", "AMR")
DEFENCE_PREFIXES: tuple[str, ...] = ("GK", "DC", "DL", "DR")


def compute_lineup_features(
    players: pd.DataFrame, form_lookback: int = FORM_LOOKBACK
) -> pd.DataFrame:
    if players.empty:
        raise ValueError("Cannot compute lineup features from an empty player table")
    ordered: pd.DataFrame = players.sort_values(
        ["player_id", "kickoff", "source_id"]
    ).reset_index(drop=True)
    ordered["chain_shifted"] = ordered.groupby("player_id")["xg_chain"].shift(1)
    ordered["form_chain"] = ordered.groupby("player_id")["chain_shifted"].transform(
        lambda series: series.rolling(form_lookback, min_periods=2).mean()
    )
    starters: pd.DataFrame = ordered[ordered["minutes"] >= STARTER_MINUTES].copy()
    xi_rows: List[Dict[str, object]] = []
    for (source_id, is_home), group in starters.groupby(["source_id", "is_home"], sort=False):
        stats: Dict[str, float] = _xi_stats(group)
        stats["source_id"] = int(source_id)
        stats["is_home"] = bool(is_home)
        xi_rows.append(stats)
    xi: pd.DataFrame = pd.DataFrame(xi_rows)
    missing: pd.DataFrame = _missing_regulars_table(ordered)
    merged: pd.DataFrame = xi.merge(missing, on=["source_id", "is_home"], how="left")
    merged["missing_regulars"] = merged["missing_regulars"].fillna(0.0)
    home: pd.DataFrame = _side_wide(merged, is_home=True, prefix="home")
    away: pd.DataFrame = _side_wide(merged, is_home=False, prefix="away")
    return home.merge(away, on="source_id", how="outer")


def _xi_stats(group: pd.DataFrame) -> Dict[str, float]:
    usable: pd.DataFrame = group[group["form_chain"].notna()]
    attack: pd.DataFrame = usable[usable["position"].map(_is_attack)]
    defence: pd.DataFrame = usable[usable["position"].map(_is_defence)]
    return {
        "xi_form": float(usable["form_chain"].mean()) if not usable.empty else float("nan"),
        "xi_attack_form": (
            float(attack["form_chain"].mean()) if not attack.empty else float("nan")
        ),
        "xi_defence_form": (
            float(defence["form_chain"].mean()) if not defence.empty else float("nan")
        ),
        "xi_starters_with_form": float(len(usable)),
    }


def _is_attack(position: object) -> bool:
    label: str = str(position)
    return any(label.startswith(prefix) for prefix in ATTACK_PREFIXES)


def _is_defence(position: object) -> bool:
    label: str = str(position)
    return any(label.startswith(prefix) for prefix in DEFENCE_PREFIXES)


def _missing_regulars_table(players: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for _team, group in players.groupby("team", sort=False):
        ordered_matches: pd.DataFrame = group.sort_values("kickoff")
        match_ids: List[int] = ordered_matches["source_id"].drop_duplicates().tolist()
        home_flag: Dict[int, bool] = {
            int(row.source_id): bool(row.is_home)
            for row in ordered_matches.drop_duplicates("source_id").itertuples(index=False)
        }
        starters_by_match: Dict[int, Set[int]] = defaultdict(set)
        appeared_by_match: Dict[int, Set[int]] = defaultdict(set)
        for row in group.itertuples(index=False):
            player_id: int = int(row.player_id)
            match_id: int = int(row.source_id)
            appeared_by_match[match_id].add(player_id)
            if float(row.minutes) >= STARTER_MINUTES:
                starters_by_match[match_id].add(player_id)
        for index, match_id in enumerate(match_ids):
            prior_ids: List[int] = match_ids[max(0, index - REGULAR_WINDOW) : index]
            if len(prior_ids) < REGULAR_WINDOW:
                missing_count: float = 0.0
            else:
                counts: Counter[int] = Counter()
                for prior_id in prior_ids:
                    counts.update(starters_by_match[prior_id])
                regulars: Set[int] = {
                    player_id
                    for player_id, starts in counts.items()
                    if starts >= REGULAR_STARTS
                }
                missing_count = float(len(regulars - appeared_by_match[match_id]))
            rows.append(
                {
                    "source_id": match_id,
                    "is_home": home_flag[match_id],
                    "missing_regulars": missing_count,
                }
            )
    return pd.DataFrame(rows)


def _side_wide(frame: pd.DataFrame, is_home: bool, prefix: str) -> pd.DataFrame:
    side: pd.DataFrame = frame[frame["is_home"] == is_home].copy()
    renamed: pd.DataFrame = side.rename(
        columns={
            "xi_form": f"{prefix}_xi_form",
            "xi_attack_form": f"{prefix}_xi_attack_form",
            "xi_defence_form": f"{prefix}_xi_defence_form",
            "xi_starters_with_form": f"{prefix}_xi_starters_with_form",
            "missing_regulars": f"{prefix}_missing_regulars",
        }
    )
    keep: List[str] = [
        "source_id",
        f"{prefix}_xi_form",
        f"{prefix}_xi_attack_form",
        f"{prefix}_xi_defence_form",
        f"{prefix}_xi_starters_with_form",
        f"{prefix}_missing_regulars",
    ]
    present: List[str] = [col for col in keep if col in renamed.columns]
    return renamed[present]
