"""Per-match Understat rosters: xA, xGChain, and xGBuildup.

True VAEP needs a WhoScored/Opta event stream. Understat's possession-value
metrics are the free substitute: xGChain is xG of possessions a player was
involved in, xGBuildup is that chain excluding the shot and key pass.
"""

from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import pandas as pd
from requests import Session

from football_prediction.ingest.http import cached_get, make_session

MATCH_CACHE_DIR: str = "understat_matches"
_THREAD_STATE = threading.local()


def fetch_match_metrics(
    match_ids: Iterable[int],
    cache_dir: Path,
    refresh: bool = False,
    session: Session | None = None,
    pause_seconds: float = 0.05,
    workers: int = 6,
) -> Tuple[pd.DataFrame, List[int]]:
    unique_ids: List[int] = sorted({int(match_id) for match_id in match_ids})
    cached_ids: List[int] = [
        match_id
        for match_id in unique_ids
        if not refresh and _cache_path(cache_dir, match_id).exists()
    ]
    missing_ids: List[int] = [match_id for match_id in unique_ids if match_id not in set(cached_ids)]
    rows: List[Dict[str, Any]] = []
    failed: List[int] = []

    disk_session: Session = session or make_session()
    for match_id in cached_ids:
        try:
            payload: Dict[str, Any] = _load_match(
                disk_session, cache_dir, match_id, refresh=False, pause_seconds=0.0
            )
            metrics: Dict[str, float] = aggregate_roster(payload.get("rosters") or {})
            metrics["source_id"] = float(match_id)
            rows.append(metrics)
        except Exception:
            failed.append(match_id)
            missing_ids.append(match_id)

    if missing_ids:
        print(
            f"Downloading Understat match rosters: {len(missing_ids)} missing "
            f"of {len(unique_ids)}",
            flush=True,
        )
        completed: int = 0
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(
                    _download_one, match_id, cache_dir, refresh, pause_seconds
                ): match_id
                for match_id in missing_ids
            }
            for future in as_completed(futures):
                match_id = futures[future]
                completed += 1
                try:
                    rows.append(future.result())
                except Exception:
                    failed.append(match_id)
                if completed % 100 == 0 or completed == len(missing_ids):
                    print(
                        f"Understat downloads {completed}/{len(missing_ids)} "
                        f"(failed {len(failed)})",
                        flush=True,
                    )

    if not rows:
        raise RuntimeError("Understat returned no match rosters")
    return pd.DataFrame(rows), sorted(set(failed))


def _thread_session() -> Session:
    http: Session | None = getattr(_THREAD_STATE, "http", None)
    if http is None:
        http = make_session()
        try:
            http.get("https://understat.com", timeout=30)
        except Exception as exc:
            raise RuntimeError(
                "Could not open Understat homepage for session cookies"
            ) from exc
        _THREAD_STATE.http = http
    return http


def _download_one(
    match_id: int,
    cache_dir: Path,
    refresh: bool,
    pause_seconds: float,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = _load_match(
        _thread_session(), cache_dir, match_id, refresh, pause_seconds
    )
    metrics: Dict[str, float] = aggregate_roster(payload.get("rosters") or {})
    metrics["source_id"] = float(match_id)
    return metrics


def parse_roster_players(match_id: int, rosters: Dict[str, Any]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for side, is_home in (("h", True), ("a", False)):
        for player in (rosters.get(side) or {}).values():
            try:
                player_id: int = int(player["player_id"])
            except (KeyError, TypeError, ValueError):
                continue
            rows.append(
                {
                    "source_id": match_id,
                    "is_home": is_home,
                    "player_id": player_id,
                    "position": str(player.get("position") or ""),
                    "minutes": _as_float(player.get("time")),
                    "xg_chain": _as_float(player.get("xGChain")),
                }
            )
    return rows


def load_player_matches(match_ids: Iterable[int], cache_dir: Path) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    session: Session = make_session()
    for match_id in sorted({int(item) for item in match_ids}):
        cache_file: Path = _cache_path(cache_dir, match_id)
        if not cache_file.exists():
            continue
        try:
            payload: Dict[str, Any] = _load_match(
                session, cache_dir, match_id, refresh=False, pause_seconds=0.0
            )
            rows.extend(parse_roster_players(match_id, payload.get("rosters") or {}))
        except Exception:
            continue
    if not rows:
        raise RuntimeError("No Understat player rows found in the match cache")
    return pd.DataFrame(rows)


def aggregate_roster(rosters: Dict[str, Any]) -> Dict[str, float]:
    home: Dict[str, float] = _side_metrics(rosters.get("h") or {})
    away: Dict[str, float] = _side_metrics(rosters.get("a") or {})
    return {
        "home_xa": home["xa"],
        "away_xa": away["xa"],
        "home_xg_chain": home["xg_chain"],
        "away_xg_chain": away["xg_chain"],
        "home_xg_buildup": home["xg_buildup"],
        "away_xg_buildup": away["xg_buildup"],
        "home_key_passes": home["key_passes"],
        "away_key_passes": away["key_passes"],
    }


def _side_metrics(players: Dict[str, Any]) -> Dict[str, float]:
    """Minutes-weighted means for overlapping chain stats; sums for additive ones."""
    minutes: List[float] = []
    chains: List[float] = []
    buildups: List[float] = []
    xa_total: float = 0.0
    key_passes_total: float = 0.0
    for player in players.values():
        played: float = _as_float(player.get("time"))
        if played <= 0.0:
            continue
        minutes.append(played)
        chains.append(_as_float(player.get("xGChain")))
        buildups.append(_as_float(player.get("xGBuildup")))
        xa_total += _as_float(player.get("xA"))
        key_passes_total += _as_float(player.get("key_passes"))
    return {
        "xa": xa_total,
        "key_passes": key_passes_total,
        "xg_chain": _weighted_mean(chains, minutes),
        "xg_buildup": _weighted_mean(buildups, minutes),
    }


def _weighted_mean(values: List[float], weights: List[float]) -> float:
    if not values or not weights or sum(weights) <= 0.0:
        return float("nan")
    weighted: float = sum(value * weight for value, weight in zip(values, weights))
    return weighted / sum(weights)


def _as_float(value: object) -> float:
    try:
        number: float = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return 0.0
    if pd.isna(number):
        return 0.0
    return number


def _cache_path(cache_dir: Path, match_id: int) -> Path:
    return cache_dir / MATCH_CACHE_DIR / f"{match_id}.json"


def _load_match(
    session: Session,
    cache_dir: Path,
    match_id: int,
    refresh: bool,
    pause_seconds: float,
) -> Dict[str, Any]:
    url: str = f"https://understat.com/getMatchData/{match_id}"
    raw: bytes = cached_get(
        session,
        url,
        _cache_path(cache_dir, match_id),
        extra_headers={"X-Requested-With": "XMLHttpRequest"},
        refresh=refresh,
        pause_seconds=pause_seconds,
    )
    try:
        payload: Dict[str, Any] = json.loads(raw.decode("utf-8"))
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Understat match JSON was invalid for {match_id}") from exc
    if "rosters" not in payload:
        raise RuntimeError(f"Understat match {match_id} had no rosters")
    return payload
