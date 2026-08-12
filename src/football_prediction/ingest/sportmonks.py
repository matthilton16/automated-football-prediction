"""Thin SportMonks Football API v3 client.

The client is intentionally small: one authenticated GET, plus a paginator.
Higher-level ingest jobs decide which includes and filters to request.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import requests
from requests import Response

from football_prediction.config import AppConfig

BIG_FIVE_LEAGUE_IDS: Dict[str, int] = {
    "premier_league": 8,
    "bundesliga": 82,
    "ligue_1": 301,
    "serie_a": 384,
    "la_liga": 564,
}


@dataclass(frozen=True)
class SportMonksClient:
    config: AppConfig

    def _build_url(self, endpoint: str) -> str:
        base_path: str = self.config.sportmonks_base_url.rstrip("/")
        endpoint_path: str = endpoint.lstrip("/")
        return f"{base_path}/{endpoint_path}"

    def get(self, endpoint: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        if not self.config.sportmonks_api_token:
            raise ValueError("SPORTMONKS_API_TOKEN is required")
        request_url: str = self._build_url(endpoint)
        request_params: Dict[str, Any] = {
            "api_token": self.config.sportmonks_api_token,
            **(params or {}),
        }
        try:
            response: Response = requests.get(request_url, params=request_params, timeout=30)
            response.raise_for_status()
            payload_json: Dict[str, Any] = response.json()
            return payload_json
        except requests.RequestException as exc:
            raise RuntimeError(f"SportMonks request failed: {endpoint}") from exc
        except ValueError as exc:
            raise RuntimeError(f"SportMonks response was not valid JSON: {endpoint}") from exc

    def get_all_pages(
        self,
        endpoint: str,
        params: Optional[Dict[str, Any]] = None,
        per_page: int = 50,
    ) -> List[Dict[str, Any]]:
        items: List[Dict[str, Any]] = []
        page: int = 1
        while True:
            payload: Dict[str, Any] = self.get(
                endpoint,
                params={**(params or {}), "per_page": per_page, "page": page},
            )
            page_items: Any = payload.get("data", [])
            if isinstance(page_items, list):
                items.extend(page_items)
            elif isinstance(page_items, dict):
                items.append(page_items)
            pagination: Dict[str, Any] = payload.get("pagination") or {}
            if not pagination.get("has_more"):
                break
            page += 1
        return items

    def fetch_fixture(self, fixture_id: int) -> Dict[str, Any]:
        includes: str = (
            "participants;scores;statistics;lineups.details;"
            "xgFixture;pressure;odds"
        )
        payload: Dict[str, Any] = self.get(
            f"fixtures/{fixture_id}",
            params={"include": includes},
        )
        data: Any = payload.get("data")
        if not isinstance(data, dict):
            raise RuntimeError(f"Unexpected fixture payload for {fixture_id}")
        return data
