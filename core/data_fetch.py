"""
Historical data fetching via yfinance, with a simple on-disk cache.

Why cache: yfinance hits Yahoo's servers, which rate-limit and occasionally
fail. Caching to local parquet/csv makes backtests fast and repeatable, and
keeps you off the network when you're just iterating on strategy code.

Cache freshness: a cached file is reused if it's younger than `max_age_hours`.
Daily bars don't change intraday, so a 12h default is plenty for swing work.
"""

from __future__ import annotations

import os
import time

import pandas as pd

from . import config


def _cache_path(symbol: str, interval: str, period: str) -> str:
    os.makedirs(config.CACHE_DIR, exist_ok=True)
    safe = symbol.replace(".", "_").replace("&", "_").replace("-", "_")
    return os.path.join(config.CACHE_DIR, f"{safe}_{period}_{interval}.csv")


def fetch(
    ticker: str,
    period: str = "5y",
    interval: str = "1d",
    max_age_hours: float = 12.0,
    use_cache: bool = True,
) -> pd.DataFrame:
    """
    Return an OHLCV DataFrame indexed by date for one ticker.

    Columns: open, high, low, close, volume (lowercase, sorted ascending).
    Raises ValueError if no data comes back (bad symbol, delisted, or network).
    """
    symbol = config.to_yf_symbol(ticker)
    path = _cache_path(symbol, interval, period)

    if use_cache and os.path.exists(path):
        age_h = (time.time() - os.path.getmtime(path)) / 3600.0
        if age_h < max_age_hours:
            df = pd.read_csv(path, index_col=0, parse_dates=True)
            if not df.empty:
                return df

    import yfinance as yf  # imported lazily so --help works without it

    raw = yf.download(
        symbol,
        period=period,
        interval=interval,
        auto_adjust=True,
        progress=False,
        threads=False,
    )
    if raw is None or raw.empty:
        raise ValueError(
            f"No data for {symbol}. Check the ticker (NSE symbols only), "
            f"or you may be rate-limited by Yahoo. Try again shortly."
        )

    # yfinance may return a MultiIndex (column, ticker); flatten to single level.
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)

    raw = raw.rename(columns=str.lower)
    keep = [c for c in ["open", "high", "low", "close", "volume"] if c in raw.columns]
    df = raw[keep].dropna().sort_index()

    if use_cache:
        df.to_csv(path)
    return df


def fetch_universe(
    tickers: list[str], period: str = "5y", interval: str = "1d",
    use_cache: bool = True,
) -> dict[str, pd.DataFrame]:
    """Fetch many tickers, skipping any that fail. Returns {ticker: df}."""
    out: dict[str, pd.DataFrame] = {}
    for t in tickers:
        try:
            out[t] = fetch(t, period=period, interval=interval, use_cache=use_cache)
        except Exception as e:  # noqa: BLE001 - one bad symbol shouldn't kill a scan
            print(f"  ! skip {t}: {e}")
    return out
