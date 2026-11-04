import json
import sqlite3
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any


class ResponseCache:
    """SQLite cache of JSON API responses with a per-entry TTL."""

    def __init__(self, path: str | Path = ":memory:", *, clock: Callable[[], float] = time.time):
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._clock = clock
        self._db = sqlite3.connect(str(path))
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS responses ("
            "key TEXT PRIMARY KEY, body TEXT NOT NULL, expires_at REAL NOT NULL)"
        )
        self._db.commit()

    def get(self, key: str) -> Any | None:
        row = self._db.execute(
            "SELECT body, expires_at FROM responses WHERE key = ?", (key,)
        ).fetchone()
        if row is None:
            return None
        body, expires_at = row
        if expires_at <= self._clock():
            self._db.execute("DELETE FROM responses WHERE key = ?", (key,))
            self._db.commit()
            return None
        return json.loads(body)

    def set(self, key: str, value: Any, ttl: float) -> None:
        self._db.execute(
            "INSERT OR REPLACE INTO responses (key, body, expires_at) VALUES (?, ?, ?)",
            (key, json.dumps(value), self._clock() + ttl),
        )
        self._db.commit()

    def close(self) -> None:
        self._db.close()
