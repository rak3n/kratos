"""
The signal engine: turn indicators + patterns into a 0-100 composite score and a
BUY / WATCH / AVOID verdict.

Design philosophy (the whole reason this beats "I saw a triangle"):
  - Factors are weighted by how much empirical support they have.
    Trend and momentum dominate; candlestick patterns are small confirmers.
  - Each factor contributes positive OR negative points -- a stock in a
    confirmed downtrend can't be rescued by one pretty candle.
  - Fully VECTORIZED: we score every bar of history in one pass. The live
    verdict is just the last row, and the backtest reuses the exact same scores.
    No logic drift between "what I see today" and "what I tested".

This is a rules-based linear scorer, not ML. Fast, interpretable, and with no
parameters fitted to past prices -- which is what protects it from the
overfitting that kills ML trading systems.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import indicators
from . import patterns

# Factor weights (max positive points). Sum to 100 at full bullish alignment.
WEIGHTS = {
    "trend": 30,        # price vs SMA50/200 -- the regime filter
    "momentum": 25,     # 6m/12m return -- strongest documented anomaly
    "macd": 12,         # trend-following momentum trigger
    "volume": 13,       # OBV / volume confirmation -- real participation
    "rsi": 10,          # mean-reversion guardrail (avoid chasing overbought)
    "patterns": 10,     # candlestick confirmation -- small by design
}


@dataclass
class Signal:
    ticker: str
    date: str
    price: float
    score: float
    verdict: str
    components: dict = field(default_factory=dict)
    context: float = 0.0           # sum of quality penalties (<=0)
    penalties: list = field(default_factory=list)
    notes: list = field(default_factory=list)
    atr: float = 0.0


# Quality penalties (ENTRY quality, not direction). These stop the engine buying
# a late, extended, stalling move that the raw trend/MACD factors love.
PENALTY_COLS = ["pen_extended", "pen_resistance", "pen_rollover", "pen_divergence"]
PENALTY_LABELS = {
    "pen_extended": "overextended (ran too far, too fast)",
    "pen_resistance": "stalling under recent resistance (no breakout)",
    "pen_rollover": "rolling over (consecutive down closes, RSI fading)",
    "pen_divergence": "trend/momentum divergence (MA-trend strong, real momentum weak)",
}


def _clip(s: pd.Series, lo: float = -1.0, hi: float = 1.0) -> pd.Series:
    return s.clip(lower=lo, upper=hi)


def score_components(enr: pd.DataFrame) -> pd.DataFrame:
    """Return a DataFrame (same index) with one column of points per factor."""
    c = enr["close"]
    comp = pd.DataFrame(index=enr.index)

    # --- Trend (regime filter), SCALED BY ADX ---
    # A "trend" you can't measure is a range. ADX<~20 = chop; discount the trend
    # score there so price-above-MA in a sideways stock can't max out the factor.
    w = WEIGHTS["trend"]
    above_200 = (c > enr["sma200"]).astype(float)
    s50_over_s200 = (enr["sma50"] > enr["sma200"]).astype(float)
    above_50 = (c > enr["sma50"]).astype(float)
    trend = w * (0.5 * above_200 + 0.3 * s50_over_s200 + 0.2 * above_50)
    confirmed_down = (c < enr["sma200"]) & (enr["sma50"] < enr["sma200"])
    trend = trend.where(~confirmed_down, -w * 0.5)
    adx_scale = ((enr["adx"] - 15) / 15).clip(lower=0.4, upper=1.0).fillna(0.6)
    trend = trend.where(trend <= 0, trend * adx_scale)  # scale only positive trend
    comp["trend"] = trend.fillna(0.0)

    # --- Momentum (strongest anomaly) ---
    w = WEIGHTS["momentum"]
    m6 = _clip(enr["mom_6m"] / 0.20) * w * 0.6
    m12 = _clip(enr["mom_12m"] / 0.40) * w * 0.4
    comp["momentum"] = (m6.fillna(0.0) + m12.fillna(0.0))

    # --- MACD ---
    w = WEIGHTS["macd"]
    bullish = enr["macd"] > enr["macd_signal"]
    strong_bull = bullish & (enr["macd_hist"] > 0)
    macd_pts = pd.Series(np.where(strong_bull, w,
                         np.where(bullish, w * 0.5, -w * 0.5)), index=enr.index)
    comp["macd"] = macd_pts.where(enr["macd_signal"].notna(), 0.0)

    # --- Volume confirmation ---
    w = WEIGHTS["volume"]
    obv_up = (enr["obv"] > enr["obv_sma"])
    vol_pts = pd.Series(np.where(obv_up, w * 0.6, -w * 0.3), index=enr.index)
    vol_pts = vol_pts + np.where(enr["volume"] > enr["vol_avg20"], w * 0.4, 0.0)
    comp["volume"] = vol_pts.where(enr["obv_sma"].notna(), 0.0)

    # --- RSI guardrail ---
    w, r = WEIGHTS["rsi"], enr["rsi"]
    rsi_pts = pd.Series(0.0, index=enr.index)
    rsi_pts = rsi_pts.mask((r >= 50) & (r <= 70), w)
    rsi_pts = rsi_pts.mask((r > 70) & (r <= 75), w * 0.3)
    rsi_pts = rsi_pts.mask(r > 75, -w * 0.5)
    rsi_pts = rsi_pts.mask((r >= 40) & (r < 50), w * 0.2)
    rsi_pts = rsi_pts.mask(r < 40, -w * 0.3)
    comp["rsi"] = rsi_pts.fillna(0.0)

    # --- Pattern confirmation (small) ---
    w = WEIGHTS["patterns"]
    bull_count = sum(fn(enr).astype(int) for fn in patterns.BULLISH_PATTERNS.values())
    pat_pts = (bull_count.clip(upper=2) * (w / 2)).astype(float)
    gc = patterns.golden_cross(enr)
    pat_pts = pat_pts.mask(gc, w)
    comp["patterns"] = pat_pts.fillna(0.0)

    # --- Context / entry-quality penalties (subtractive) ---------------------
    # These catch the AXISBANK case: a real short-term thrust that the trend/MACD
    # factors love, but which is late, extended, and stalling under resistance.
    high_63 = c.rolling(63, min_periods=20).max()
    dist63 = (high_63 / c - 1).fillna(1.0)      # how far below the ~3-month high
    new_high = c >= high_63 * 0.999             # genuine breakout to new high
    roc10 = (c / c.shift(10) - 1).fillna(0.0)   # 2-week rate of change
    r = enr["rsi"]

    # (a) Overextended: ran too far, too fast -> poor risk/reward to chase.
    comp["pen_extended"] = pd.Series(
        np.where(roc10 > 0.10, -8.0, np.where(roc10 > 0.06, -4.0, 0.0)), index=enr.index)

    # (b) Stalling under recent resistance: near the 3-month high but NOT breaking
    #     out -> buying into overhead supply.
    comp["pen_resistance"] = pd.Series(
        np.where((dist63 >= 0) & (dist63 < 0.05) & (~new_high), -6.0, 0.0), index=enr.index)

    # (c) Rolling over: two consecutive down closes off a recent high, RSI fading
    #     -> the up-thrust is exhausting.
    two_down = (c < c.shift(1)) & (c.shift(1) < c.shift(2))
    comp["pen_rollover"] = pd.Series(
        np.where(two_down & (dist63 > 0.005) & (r < r.shift(2)), -5.0, 0.0), index=enr.index)

    # (d) Trend/momentum divergence: MA-trend strong but 6-12m momentum weak ->
    #     a shallow move dressed up as a trend (exactly AXISBANK's tell).
    comp["pen_divergence"] = pd.Series(
        np.where((comp["trend"] > 0.7 * WEIGHTS["trend"])
                 & (comp["momentum"] < 0.35 * WEIGHTS["momentum"]), -7.0, 0.0),
        index=enr.index)

    return comp


def score_series(enr: pd.DataFrame) -> pd.Series:
    """Composite 0-100 score for every bar."""
    raw = score_components(enr).sum(axis=1)
    return raw.clip(lower=0.0, upper=100.0)


def verdict_for(score_val: float) -> str:
    if score_val >= 60:
        return "BUY"
    if score_val >= 45:
        return "WATCH"
    return "AVOID"


def score(df: pd.DataFrame, ticker: str) -> Signal:
    """Compute the live signal for the most recent bar of an OHLCV frame."""
    enr = indicators.enrich(df)
    comp = score_components(enr)
    final = float(score_series(enr).iloc[-1])
    row = enr.iloc[-1]
    last_comp = comp.iloc[-1]

    notes = []
    if pd.notna(row["sma200"]):
        if row["close"] < row["sma200"] and row["sma50"] < row["sma200"]:
            notes.append("trend: confirmed downtrend")
        elif row["close"] > row["sma200"]:
            notes.append("trend: uptrend")
        else:
            notes.append("trend: sideways")
    if pd.notna(row["mom_6m"]):
        notes.append(f"momentum: 6m {row['mom_6m']:+.1%}")
    notes.append(f"rsi: {row['rsi']:.0f}")
    notes.append("macd: " + ("bullish" if row["macd"] > row["macd_signal"] else "bearish"))
    if pd.notna(row["adx"]):
        strength = "trending" if row["adx"] >= 25 else ("weak" if row["adx"] >= 20 else "range/chop")
        notes.append(f"adx: {row['adx']:.0f} ({strength})")
    fired = patterns.detect_all(enr)
    hits = [k for k, v in fired.items() if v]
    if hits:
        notes.append("patterns: " + ", ".join(hits))

    context = round(float(sum(last_comp[p] for p in PENALTY_COLS)), 1)
    penalties = [f"{PENALTY_LABELS[p]} ({last_comp[p]:.0f})"
                 for p in PENALTY_COLS if last_comp[p] < 0]

    return Signal(
        ticker=ticker,
        date=str(enr.index[-1].date()),
        price=round(float(row["close"]), 2),
        score=round(final, 1),
        verdict=verdict_for(final),
        components={k: round(float(last_comp[k]), 1) for k in WEIGHTS},
        context=context,
        penalties=penalties,
        notes=notes,
        atr=round(float(row["atr"]), 2) if pd.notna(row["atr"]) else 0.0,
    )
