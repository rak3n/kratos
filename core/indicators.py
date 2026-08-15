"""
Vectorized technical indicators. Pure pandas/numpy math -- no ML, no loops over
rows. Every function takes an OHLCV DataFrame (or a price Series) and returns a
Series/DataFrame aligned to the same index, so they compose cleanly.

These are the building blocks the signal engine scores. The selection is
deliberately small and biased toward factors with the most empirical support:
trend, momentum, and volume confirmation.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def sma(s: pd.Series, n: int) -> pd.Series:
    return s.rolling(n, min_periods=n).mean()


def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False, min_periods=n).mean()


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    """Wilder's RSI. >70 overbought, <30 oversold (context-dependent)."""
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    avg_loss = loss.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    return (100 - 100 / (1 + rs)).fillna(50.0)


def macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9):
    """Returns (macd_line, signal_line, histogram)."""
    macd_line = ema(close, fast) - ema(close, slow)
    signal_line = macd_line.ewm(span=signal, adjust=False, min_periods=signal).mean()
    return macd_line, signal_line, macd_line - signal_line


def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    """Average True Range -- the volatility unit we size stops/targets in."""
    high, low, close = df["high"], df["low"], df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [(high - low), (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def adx(df: pd.DataFrame, n: int = 14) -> pd.Series:
    """Average Directional Index -- trend STRENGTH (not direction). >25 = trending."""
    high, low = df["high"], df["low"]
    up = high.diff()
    down = -low.diff()
    plus_dm = ((up > down) & (up > 0)) * up
    minus_dm = ((down > up) & (down > 0)) * down
    tr = atr(df, n)
    plus_di = 100 * ema(plus_dm, n) / tr.replace(0.0, np.nan)
    minus_di = 100 * ema(minus_dm, n) / tr.replace(0.0, np.nan)
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0.0, np.nan)
    return dx.ewm(alpha=1 / n, adjust=False, min_periods=n).mean().fillna(0.0)


def obv(df: pd.DataFrame) -> pd.Series:
    """On-Balance Volume -- cumulative volume signed by daily direction."""
    direction = np.sign(df["close"].diff()).fillna(0.0)
    return (direction * df["volume"]).cumsum()


def bollinger(close: pd.Series, n: int = 20, k: float = 2.0):
    """Returns (mid, upper, lower, %b). %b = where price sits in the band (0..1)."""
    mid = sma(close, n)
    sd = close.rolling(n, min_periods=n).std()
    upper, lower = mid + k * sd, mid - k * sd
    pct_b = (close - lower) / (upper - lower).replace(0.0, np.nan)
    return mid, upper, lower, pct_b


def momentum(close: pd.Series, lookback: int = 126) -> pd.Series:
    """Total return over `lookback` bars (~6 months at 21 trading days/month)."""
    return close / close.shift(lookback) - 1.0


def rolling_high(s: pd.Series, n: int) -> pd.Series:
    return s.rolling(n, min_periods=1).max()


def enrich(df: pd.DataFrame) -> pd.DataFrame:
    """
    Attach the full indicator set to an OHLCV frame in one pass.
    Returns a new frame; the original is untouched.
    """
    out = df.copy()
    c = out["close"]
    out["sma20"] = sma(c, 20)
    out["sma50"] = sma(c, 50)
    out["sma200"] = sma(c, 200)
    out["ema20"] = ema(c, 20)
    out["rsi"] = rsi(c, 14)
    out["macd"], out["macd_signal"], out["macd_hist"] = macd(c)
    out["atr"] = atr(out, 14)
    out["adx"] = adx(out, 14)
    out["obv"] = obv(out)
    out["obv_sma"] = sma(out["obv"], 20)
    out["bb_mid"], out["bb_up"], out["bb_low"], out["bb_pctb"] = bollinger(c, 20)
    out["mom_6m"] = momentum(c, 126)
    out["mom_12m"] = momentum(c, 252)
    out["vol_avg20"] = sma(out["volume"], 20)
    out["high_252"] = rolling_high(out["high"], 252)
    return out
