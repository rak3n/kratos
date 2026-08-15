"""
Candlestick & structural pattern detection -- vectorized, returns boolean Series.

IMPORTANT (this is the honest part): isolated candlestick patterns are mostly
noise. The empirical literature is clear that a "bullish engulfing" by itself has
no reliable edge. They earn their keep ONLY as *confirmation* on top of trend and
volume context. So these functions just detect the shape; the signal engine is
responsible for requiring trend/volume agreement before trusting them.
"""

from __future__ import annotations

import pandas as pd


def _body(df: pd.DataFrame) -> pd.Series:
    return (df["close"] - df["open"]).abs()


def _is_bull(df: pd.DataFrame) -> pd.Series:
    return df["close"] > df["open"]


def _is_bear(df: pd.DataFrame) -> pd.Series:
    return df["close"] < df["open"]


def bullish_engulfing(df: pd.DataFrame) -> pd.Series:
    """Today's green body fully engulfs yesterday's red body."""
    prev_bear = _is_bear(df).shift(1).fillna(False)
    today_bull = _is_bull(df)
    engulf = (df["close"] >= df["open"].shift(1)) & (df["open"] <= df["close"].shift(1))
    bigger = _body(df) > _body(df).shift(1)
    return (prev_bear & today_bull & engulf & bigger).fillna(False)


def hammer(df: pd.DataFrame) -> pd.Series:
    """Small body near the top, long lower wick (>=2x body) -- rejection of lows."""
    body = _body(df)
    lower_wick = df[["open", "close"]].min(axis=1) - df["low"]
    upper_wick = df["high"] - df[["open", "close"]].max(axis=1)
    rng = (df["high"] - df["low"]).replace(0.0, pd.NA)
    return (
        (lower_wick >= 2 * body) & (upper_wick <= body) & (body / rng < 0.4)
    ).fillna(False)


def three_white_soldiers(df: pd.DataFrame) -> pd.Series:
    """Three consecutive strong green candles, each closing higher."""
    bull = _is_bull(df)
    three = bull & bull.shift(1) & bull.shift(2)
    rising = (df["close"] > df["close"].shift(1)) & (
        df["close"].shift(1) > df["close"].shift(2)
    )
    return (three & rising).fillna(False)


def morning_star(df: pd.DataFrame) -> pd.Series:
    """Bearish candle, small-bodied indecision, then strong bullish reversal."""
    body = _body(df)
    big_bear = _is_bear(df).shift(2).fillna(False) & (
        body.shift(2) > body.shift(2).rolling(10, min_periods=1).mean()
    )
    small_mid = (body.shift(1) < body.shift(2) * 0.5).fillna(False)
    big_bull = _is_bull(df) & (df["close"] > (df["open"].shift(2) + df["close"].shift(2)) / 2)
    return (big_bear & small_mid & big_bull).fillna(False)


def golden_cross(df_enriched: pd.DataFrame) -> pd.Series:
    """SMA50 crosses above SMA200 -- classic long-term trend turn."""
    s50, s200 = df_enriched["sma50"], df_enriched["sma200"]
    return ((s50 > s200) & (s50.shift(1) <= s200.shift(1))).fillna(False)


def death_cross(df_enriched: pd.DataFrame) -> pd.Series:
    """SMA50 crosses below SMA200 -- bearish; used as a veto, not a buy."""
    s50, s200 = df_enriched["sma50"], df_enriched["sma200"]
    return ((s50 < s200) & (s50.shift(1) >= s200.shift(1))).fillna(False)


# Registry of bullish confirmation patterns the engine can iterate over.
BULLISH_PATTERNS = {
    "bullish_engulfing": bullish_engulfing,
    "hammer": hammer,
    "three_white_soldiers": three_white_soldiers,
    "morning_star": morning_star,
}


def detect_all(df_enriched: pd.DataFrame) -> dict[str, bool]:
    """Return {pattern_name: fired_on_last_bar} for the most recent candle."""
    result = {}
    for name, fn in BULLISH_PATTERNS.items():
        result[name] = bool(fn(df_enriched).iloc[-1])
    result["golden_cross"] = bool(golden_cross(df_enriched).iloc[-1])
    return result
