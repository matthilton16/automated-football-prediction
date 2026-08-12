"""PostgreSQL connection helpers."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

import psycopg
from psycopg.rows import dict_row

from football_prediction.config import AppConfig


@contextmanager
def get_connection(config: AppConfig) -> Iterator[psycopg.Connection]:
    try:
        connection: psycopg.Connection = psycopg.connect(
            config.database_url,
            row_factory=dict_row,
        )
    except psycopg.Error as exc:
        raise RuntimeError("Failed to connect to PostgreSQL") from exc
    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def ping_database(config: AppConfig) -> bool:
    try:
        with get_connection(config) as connection:
            with connection.cursor() as cursor:
                cursor.execute("SELECT 1 AS ok")
                row = cursor.fetchone()
                return bool(row and row["ok"] == 1)
    except Exception as exc:
        raise RuntimeError("PostgreSQL health check failed") from exc
