"""Persistent cache of model outputs (SQLite).

Every model call is stored under a hash of (model fingerprint, call kind, request,
epoch). Re-running a duel, adding a third contestant or resuming after a crash
therefore never pays twice for the same answer.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

from .util import home_dir, stable_hash


class Cache:
    def __init__(self, path: Path | None = None, enabled: bool = True):
        self.enabled = enabled
        self.path = Path(path) if path else home_dir() / "cache.sqlite"
        self.hits = 0
        self.misses = 0
        self._lock = threading.Lock()
        self._db: sqlite3.Connection | None = None
        if enabled:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._db = sqlite3.connect(self.path, check_same_thread=False, timeout=30)
            self._db.execute("PRAGMA journal_mode=WAL")
            self._db.execute(
                "CREATE TABLE IF NOT EXISTS outputs (key TEXT PRIMARY KEY, model TEXT, kind TEXT, "
                "value TEXT NOT NULL, created REAL NOT NULL)"
            )
            self._db.commit()

    @staticmethod
    def key(fingerprint: dict, kind: str, request: dict, epoch: int) -> str:
        return stable_hash({"model": fingerprint, "kind": kind, "request": request, "epoch": epoch})

    def get(self, key: str) -> dict | None:
        if not self._db:
            return None
        with self._lock:
            row = self._db.execute("SELECT value FROM outputs WHERE key = ?", (key,)).fetchone()
        if row is None:
            self.misses += 1
            return None
        self.hits += 1
        return json.loads(row[0])

    def put(self, key: str, model: str, kind: str, value: Any) -> None:
        if not self._db:
            return
        data = json.dumps(value, ensure_ascii=False)
        with self._lock:
            self._db.execute(
                "INSERT OR REPLACE INTO outputs (key, model, kind, value, created) VALUES (?, ?, ?, ?, ?)",
                (key, model, kind, data, time.time()),
            )
            self._db.commit()

    def stats(self) -> dict:
        if not self._db:
            return {"enabled": False}
        with self._lock:
            n, size = self._db.execute("SELECT COUNT(*), COALESCE(SUM(LENGTH(value)), 0) FROM outputs").fetchone()
            per_model = self._db.execute(
                "SELECT model, COUNT(*) FROM outputs GROUP BY model ORDER BY COUNT(*) DESC LIMIT 50"
            ).fetchall()
        return {"enabled": True, "path": str(self.path), "entries": n, "bytes": size, "models": per_model}

    def clear(self, model_like: str | None = None) -> int:
        if not self._db:
            return 0
        with self._lock:
            if model_like:
                cur = self._db.execute("DELETE FROM outputs WHERE model LIKE ?", (f"%{model_like}%",))
            else:
                cur = self._db.execute("DELETE FROM outputs")
            self._db.commit()
            return cur.rowcount

    def close(self) -> None:
        if self._db:
            with self._lock:
                self._db.close()
            self._db = None
