"""
Persistent cache of computed signal results (the heatmap rows).

Why: the first load of the app is slow because every stock is fetched from Yahoo
and backtested. That work is idempotent per (universe, period), so we persist the
final rows to Supabase (with a local-file fallback). The dashboard can then render
yesterday's results in a blink while a background worker recomputes today's and
writes them back -- the "show old data instantly, refresh in the background" loop.

Schema (created on demand, like the watchlist table):
    CREATE TABLE IF NOT EXISTS signal_cache (
        cache_key   TEXT PRIMARY KEY,           -- e.g. "<ticker1>,<ticker2>|3y"
        payload     TEXT NOT NULL,              -- JSON list of row dicts
        computed_at TIMESTAMPTZ NOT NULL DEFAULT now()
    );

File fallback (when Supabase credentials are absent or the DB is down):
    .cache/signal_cache_<key>.json
"""
from __future__ import annotations

import hashlib
import json
import os
import time

from . import config
from . import watchlist_db

TABLE = "signal_cache"


def available() -> bool:
    return watchlist_db.available()


def _with_conn(fn):
    """Reuse the shared watchlist_db connection (one ~2s connect per process)."""
    return watchlist_db._with_conn(fn)  # noqa: SLF001 - same package, same creds


def _ensure_table(conn) -> None:
    cur = conn.cursor()
    cur.execute(
        f"CREATE TABLE IF NOT EXISTS {TABLE} ("
        f"cache_key TEXT PRIMARY KEY, "
        f"payload TEXT NOT NULL, "
        f"computed_at TIMESTAMPTZ NOT NULL DEFAULT now())")


def load_cached(cache_key: str, max_age: float = 300.0) -> dict | None:
    """
    Return cached rows as {'rows': [...], 'computed_at': unix_ts, 'stale': bool},
    or None when nothing is cached for this key. 'stale' is True when the cache
    is older than `max_age` seconds (i.e. a background refresh is due).
    """
    if available():
        try:
            def _q(conn):
                _ensure_table(conn)
                cur = conn.cursor()
                cur.execute(
                    f"SELECT payload, computed_at FROM {TABLE} WHERE cache_key = %s",
                    (cache_key,))
                row = cur.fetchone()
                if not row:
                    return None
                ts = row[1].timestamp()
                return {"rows": json.loads(row[0]), "computed_at": ts,
                        "stale": time.time() - ts > max_age}
            return _with_conn(_q)
        except Exception:  # noqa: BLE001 - DB down; degrade to the file fallback
            pass
    return _file_load(cache_key, max_age)


def save_cached(cache_key: str, rows: list) -> None:
    """Persist rows for a cache key. Never raises -- cache writes are best-effort:
    a failed write just means the next load recomputes. Always mirrors to the
    local file (fast fallback when the DB is down), then upserts the DB."""
    payload = json.dumps([dict(r) for r in rows], default=float)
    _file_save(cache_key, payload)
    if available():
        try:
            def _q(conn):
                _ensure_table(conn)
                cur = conn.cursor()
                cur.execute(
                    f"INSERT INTO {TABLE} (cache_key, payload) VALUES (%s, %s) "
                    f"ON CONFLICT (cache_key) DO UPDATE SET payload = EXCLUDED.payload, "
                    f"computed_at = now()",
                    (cache_key, payload))
            _with_conn(_q)
        except Exception:  # noqa: BLE001
            pass


def _file_path(cache_key: str) -> str:
    h = hashlib.sha1(cache_key.encode()).hexdigest()[:16]
    return os.path.join(config.CACHE_DIR, f"signal_cache_{h}.json")


def _file_load(cache_key: str, max_age: float):
    path = _file_path(cache_key)
    if not os.path.exists(path):
        return None
    try:
        with open(path) as f:
            data = json.load(f)
    except (OSError, ValueError):
        return None
    ts = float(data.get("computed_at", 0.0))
    return {"rows": data.get("rows", []), "computed_at": ts,
            "stale": time.time() - ts > max_age}


def _file_save(cache_key: str, payload: str) -> None:
    path = _file_path(cache_key)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump({"rows": json.loads(payload), "computed_at": time.time()}, f)
