"""SQLite-backed cache for text-to-vector responses.

Keys are sha256 digests of the normalized text plus the model name, so a
rerun of an embedding job only pays for strings the cache has not seen.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Sequence

DEFAULT_MODEL = "hash-embed-v1"
DEFAULT_DB = "cache.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS vectors (
    key        TEXT PRIMARY KEY,
    text       TEXT NOT NULL,
    model      TEXT NOT NULL,
    dim        INTEGER NOT NULL,
    vector     TEXT NOT NULL,
    created_at REAL NOT NULL,
    hits       INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_vectors_created ON vectors (created_at);
"""


class CacheError(Exception):
    """Raised for malformed entries or unusable payloads."""


class CacheMiss(CacheError):
    """Raised when the requested text has no cached vector."""

    def __init__(self, key: str) -> None:
        super().__init__(f"cache miss: {key}")
        self.key = key


def normalize(text: str) -> str:
    """Collapse whitespace and lowercase so trivial edits still hit."""
    return " ".join(text.split()).lower()


def cache_key(text: str, model: str = DEFAULT_MODEL) -> str:
    payload = f"{model}\x00{normalize(text)}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def parse_vector(raw: str) -> tuple[float, ...]:
    """Accept a JSON array or a comma separated list of floats."""
    raw = raw.strip()
    if not raw:
        raise CacheError("empty vector")
    if raw.startswith("["):
        try:
            values = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise CacheError(f"bad json vector: {exc}") from exc
    else:
        values = raw.split(",")
    try:
        vector = tuple(float(v) for v in values)
    except (TypeError, ValueError) as exc:
        raise CacheError(f"bad vector value: {exc}") from exc
    if not vector:
        raise CacheError("empty vector")
    return vector


@dataclass(frozen=True)
class Entry:
    """One cached response: the text, its vector, and bookkeeping."""

    key: str
    text: str
    model: str
    vector: tuple[float, ...]
    created_at: float
    hits: int = 0

    @property
    def dim(self) -> int:
        return len(self.vector)

    def to_row(self) -> tuple:
        return (
            self.key,
            self.text,
            self.model,
            self.dim,
            json.dumps(list(self.vector)),
            self.created_at,
            self.hits,
        )

    @classmethod
    def from_row(cls, row: Sequence) -> "Entry":
        key, text, model, dim, vector, created_at, hits = row
        values = tuple(float(v) for v in json.loads(vector))
        if len(values) != int(dim):
            raise CacheError(f"dim mismatch on {key}: {len(values)} != {dim}")
        return cls(key, text, model, values, float(created_at), int(hits))

    def as_dict(self) -> dict:
        return {
            "key": self.key,
            "text": self.text,
            "model": self.model,
            "dim": self.dim,
            "vector": list(self.vector),
            "created_at": self.created_at,
            "hits": self.hits,
        }


def build_entry(
    text: str,
    vector: Sequence[float],
    model: str = DEFAULT_MODEL,
    created_at: float | None = None,
) -> Entry:
    values = tuple(float(v) for v in vector)
    if not values:
        raise CacheError("vector must not be empty")
    stamp = time.time() if created_at is None else float(created_at)
    return Entry(cache_key(text, model), text, model, values, stamp)


class Store:
    """Thin wrapper over a single SQLite file."""

    def __init__(self, path: str | Path = DEFAULT_DB) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.path)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(SCHEMA)

    def __enter__(self) -> "Store":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    def close(self) -> None:
        self._conn.close()

    def put(self, entry: Entry) -> Entry:
        with self._conn:
            self._conn.execute(
                "INSERT INTO vectors (key, text, model, dim, vector, created_at, hits) "
                "VALUES (?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(key) DO UPDATE SET "
                "vector = excluded.vector, dim = excluded.dim, created_at = excluded.created_at",
                entry.to_row(),
            )
        return entry

    def get(self, text: str, model: str = DEFAULT_MODEL, touch: bool = True) -> Entry:
        key = cache_key(text, model)
        row = self._conn.execute(
            "SELECT key, text, model, dim, vector, created_at, hits FROM vectors WHERE key = ?",
            (key,),
        ).fetchone()
        if row is None:
            raise CacheMiss(key)
        entry = Entry.from_row(tuple(row))
        if touch:
            with self._conn:
                self._conn.execute("UPDATE vectors SET hits = hits + 1 WHERE key = ?", (key,))
            entry = replace(entry, hits=entry.hits + 1)
        return entry

    def delete(self, text: str, model: str = DEFAULT_MODEL) -> bool:
        key = cache_key(text, model)
        with self._conn:
            cur = self._conn.execute("DELETE FROM vectors WHERE key = ?", (key,))
        return cur.rowcount > 0

    def purge(self, older_than_days: float) -> int:
        if older_than_days < 0:
            raise CacheError("older_than_days must be >= 0")
        cutoff = time.time() - older_than_days * 86400.0
        with self._conn:
            cur = self._conn.execute("DELETE FROM vectors WHERE created_at < ?", (cutoff,))
        return cur.rowcount

    def stats(self) -> dict:
        row = self._conn.execute(
            "SELECT COUNT(*) AS total, COALESCE(SUM(hits), 0) AS hits, "
            "COALESCE(AVG(dim), 0) AS avg_dim FROM vectors"
        ).fetchone()
        models = [r[0] for r in self._conn.execute("SELECT DISTINCT model FROM vectors ORDER BY model")]
        return {
            "total": int(row["total"]),
            "hits": int(row["hits"]),
            "avg_dim": round(float(row["avg_dim"]), 2),
            "models": models,
        }
