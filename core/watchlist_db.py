"""
Optional Supabase (Postgres) persistence for the watchlist.

If Supabase credentials are present (via .env or environment variables), the
watchlist lives in a `watchlist` table and `watchlist.txt` becomes the fallback.
If no credentials are configured, the app behaves exactly as before (file only).

Credentials read from the environment (loaded from `.env` via python-dotenv):
    SUPABASE_DB_HOST, SUPABASE_DB_PORT, SUPABASE_DB_NAME,
    SUPABASE_DB_USER, SUPABASE_DB_PASSWORD

Uses pg8000 (pure-Python Postgres driver, no native deps) so this works on
Streamlit Cloud / Hugging Face Spaces without compiling anything.

The table is created on demand if missing:
    CREATE TABLE IF NOT EXISTS watchlist (
        id BIGSERIAL PRIMARY KEY,
        ticker TEXT UNIQUE NOT NULL,
        created_at TIMESTAMPTZ NOT NULL DEFAULT now()
    );
"""
from __future__ import annotations

import os
import ssl
import threading

from dotenv import load_dotenv

load_dotenv()  # no-op if .env is absent; real env vars still win

TABLE = "watchlist"
COLUMN = "ticker"
CONNECT_TIMEOUT = 10  # seconds; don't hang the app when the DB is unreachable

_creds = ("SUPABASE_DB_USER", "SUPABASE_DB_PASSWORD", "SUPABASE_DB_HOST")

# Supavisor (Supabase pooler) takes ~2s per fresh connection, and the app reads
# the DB several times per page load -- so reuse ONE connection per process
# under a lock, reconnecting only when it goes stale.
_conn = None
_db_lock = threading.Lock()


def available() -> bool:
    """True when enough Supabase credentials exist to attempt a connection."""
    return all(os.environ.get(k) for k in _creds)


def _connect():
    import pg8000.dbapi

    mode = (os.environ.get("SUPABASE_DB_SSLMODE") or "require").lower()
    if mode == "verify-full":
        ctx = ssl.create_default_context()  # validate the cert chain
    elif mode in ("require", "prefer"):
        # Supabase's pooler (supavisor) serves a self-signed chain; its own
        # connection strings use sslmode=require -> encrypted but not CA-checked.
        ctx = ssl.create_default_context()
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
    else:  # "disable" — for debugging only
        ctx = ssl._create_unverified_context()

    conn = pg8000.dbapi.connect(
        user=os.environ["SUPABASE_DB_USER"],
        password=os.environ["SUPABASE_DB_PASSWORD"],
        host=os.environ["SUPABASE_DB_HOST"],
        port=int(os.environ.get("SUPABASE_DB_PORT") or 6543),
        database=os.environ.get("SUPABASE_DB_NAME") or "postgres",
        ssl_context=ctx,
        timeout=CONNECT_TIMEOUT,
    )
    conn.autocommit = True  # no lingering transactions across reuse
    return conn


def _with_conn(fn):
    """Run fn(conn) under the module lock, reconnecting once if the reused
    connection is stale. All callers go through here so concurrent threads
    (main script + background refresh worker) never share the socket at once."""
    global _conn
    with _db_lock:
        if _conn is None:
            _conn = _connect()
        try:
            return fn(_conn)
        except Exception:  # stale/closed connection -> reconnect and retry once
            try:
                _conn.close()
            except Exception:  # noqa: BLE001
                pass
            _conn = _connect()
            return fn(_conn)


def _ensure_table(conn) -> None:
    cur = conn.cursor()
    cur.execute(
        f"CREATE TABLE IF NOT EXISTS {TABLE} ("
        f"id BIGSERIAL PRIMARY KEY, "
        f"{COLUMN} TEXT UNIQUE NOT NULL, "
        f"created_at TIMESTAMPTZ NOT NULL DEFAULT now())")


def load_tickers() -> list[str]:
    """Return all watchlist tickers from the DB, uppercased, in insert order."""
    def _q(conn):
        _ensure_table(conn)
        cur = conn.cursor()
        cur.execute(f"SELECT {COLUMN} FROM {TABLE} ORDER BY id")
        return [str(row[0]).upper() for row in cur.fetchall()]
    return _with_conn(_q)


def save_tickers(tickers: list[str]) -> int:
    """Replace the whole watchlist in one transaction. Returns row count."""
    def _q(conn):
        _ensure_table(conn)
        cur = conn.cursor()
        cur.execute(f"DELETE FROM {TABLE}")
        clean = [t.strip().upper().replace(".NS", "") for t in tickers if t.strip()]
        cur.executemany(
            f"INSERT INTO {TABLE} ({COLUMN}) VALUES (%s)",
            [(t,) for t in clean])
        return len(clean)
    return _with_conn(_q)
