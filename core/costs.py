"""
Indian transaction-cost engine. Computes the *real* money lost to charges on a
round-trip equity trade, so net P&L reflects what actually hits your account.

This is where most retail backtests cheat -- they ignore costs and show fantasy
returns. We don't. Every buy and sell pays the full stack.
"""

from __future__ import annotations

from dataclasses import dataclass

from . import config


@dataclass
class ChargeBreakdown:
    brokerage: float
    stt: float
    exchange_txn: float
    sebi: float
    stamp_duty: float
    gst: float
    dp: float

    @property
    def total(self) -> float:
        return (
            self.brokerage + self.stt + self.exchange_txn
            + self.sebi + self.stamp_duty + self.gst + self.dp
        )


def _leg(turnover: float, side: str, cfg: dict) -> ChargeBreakdown:
    """Charges for a single leg (buy or sell)."""
    brokerage = min(turnover * cfg["brokerage_pct"], cfg["brokerage_cap"]) \
        if cfg["brokerage_pct"] > 0 else 0.0

    if side == "buy":
        stt = turnover * cfg["stt_buy_pct"]
        stamp = turnover * cfg["stamp_duty_buy_pct"]
        dp = 0.0
    else:
        stt = turnover * cfg["stt_sell_pct"]
        stamp = 0.0
        dp = cfg["dp_charge_sell"]

    exch = turnover * cfg["exchange_txn_pct"]
    sebi = turnover * cfg["sebi_pct"]
    gst = (brokerage + exch + sebi) * cfg["gst_pct"]
    return ChargeBreakdown(brokerage, stt, exch, sebi, stamp, gst, dp)


def round_trip(
    buy_value: float, sell_value: float, style: str = "delivery"
) -> ChargeBreakdown:
    """
    Total charges for entering at `buy_value` and exiting at `sell_value`.
    style: "delivery" (swing/positional) or "intraday".
    """
    cfg = config.COSTS_INTRADAY if style == "intraday" else config.COSTS
    b = _leg(buy_value, "buy", cfg)
    s = _leg(sell_value, "sell", cfg)
    return ChargeBreakdown(
        brokerage=b.brokerage + s.brokerage,
        stt=b.stt + s.stt,
        exchange_txn=b.exchange_txn + s.exchange_txn,
        sebi=b.sebi + s.sebi,
        stamp_duty=b.stamp_duty + s.stamp_duty,
        gst=b.gst + s.gst,
        dp=b.dp + s.dp,
    )
