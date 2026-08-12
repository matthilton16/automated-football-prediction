"""Small HTTP helper with on-disk cache so re-runs do not hammer free sources."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

import requests
from requests import Response, Session

DEFAULT_HEADERS: dict[str, str] = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    )
}


def make_session() -> Session:
    session: Session = requests.Session()
    session.headers.update(DEFAULT_HEADERS)
    return session


def cached_get(
    session: Session,
    url: str,
    cache_path: Path,
    extra_headers: Optional[dict[str, str]] = None,
    refresh: bool = False,
    pause_seconds: float = 0.25,
) -> bytes:
    if cache_path.exists() and not refresh:
        return cache_path.read_bytes()
    try:
        time.sleep(pause_seconds)
        response: Response = session.get(
            url,
            headers=extra_headers or {},
            timeout=30,
        )
        response.raise_for_status()
    except requests.RequestException as exc:
        raise RuntimeError(f"Download failed: {url}") from exc
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_bytes(response.content)
    return response.content
