"""
Event-driven backtester with REALISTIC costs + Indian tax.

This module exists to answer your actual question honestly: "does this give
returns more than 50% of the time, and does money survive after tax?"

It refuses to lie in the usual ways:
  - No lookahead: a signal is computed on a bar's CLOSE, the trade is entered at
    the NEXT bar's OPEN. You can never trade on information you didn't have.
  - Real exits: ATR-based stop-loss, ATR-based target, and a time-stop. Whichever
    hits first inside a bar wins (stop checked before target -- conservative).
  - Real costs: every trade pays the full Indian charge stack (costs.py).
  - Real tax: every winning trade pays STCG/LTCG/intraday tax (tax.py).

And it reports the numbers that matter -- not just win rate, but EXPECTANCY,
profit factor, and after-cost/after-tax CAGR. A 70% win rate with negative
expectancy is a losing system; this makes that visible.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import config
from . import costs
from . import indicators
from . import signals
from . import tax


@dataclass
class Trade:
    entry_date: str
    exit_date: str
    holding_days: int
    entry: float
    exit: float
    qty: int
    gross_pnl: float        # before charges
    charges: float
    net_pnl: float          # after charges, before tax
    tax: float
    after_tax_pnl: float
    exit_reason: str        # target / stop / time
    bucket: str             # stcg / ltcg / intraday


def run(
    df: pd.DataFrame,
    ticker: str,
    capital_per_trade: float = 100_000.0,
    style: str = "delivery",
    min_score: int | None = None,
    stop_mult: float | None = None,
    target_mult: float | None = None,
    max_days: int | None = None,
) -> dict:
    """
    Backtest the scoring strategy on one stock. Trades are non-overlapping:
    one position at a time (simplest realistic single-name model).
    """
    s = config.STRATEGY
    min_score = s["min_score_to_buy"] if min_score is None else min_score
    stop_mult = s["atr_stop_mult"] if stop_mult is None else stop_mult
    target_mult = s["atr_target_mult"] if target_mult is None else target_mult
    max_days = s["max_holding_days"] if max_days is None else max_days

    enr = indicators.enrich(df)
    score = signals.score_series(enr)

    o = enr["open"].to_numpy()
    h = enr["high"].to_numpy()
    l = enr["low"].to_numpy()
    c = enr["close"].to_numpy()
    atr = enr["atr"].to_numpy()
    sc = score.to_numpy()
    dates = enr.index

    trades: list[Trade] = []
    n = len(enr)
    i = 0
    while i < n - 1:
        # Signal on bar i (close), enter at bar i+1 open.
        if sc[i] >= min_score and not np.isnan(atr[i]) and atr[i] > 0:
            entry_idx = i + 1
            entry_price = o[entry_idx]
            if np.isnan(entry_price) or entry_price <= 0:
                i += 1
                continue
            qty = int(capital_per_trade // entry_price)
            if qty <= 0:
                i += 1
                continue

            stop = entry_price - stop_mult * atr[i]
            target = entry_price + target_mult * atr[i]

            exit_idx, exit_price, reason = None, None, None
            for j in range(entry_idx, min(entry_idx + max_days, n)):
                if l[j] <= stop:                 # stop checked first (conservative)
                    # Honor gap-downs: a bar that OPENS below the stop fills at the
                    # (worse) open, not the stop price. Indian equities gap on news;
                    # filling at exactly `stop` was an optimistic bias that flattered
                    # losing trades. min() leaves normal intrabar stops at `stop`.
                    exit_idx, exit_price, reason = j, min(o[j], stop), "stop"
                    break
                if h[j] >= target:
                    exit_idx, exit_price, reason = j, target, "target"
                    break
            if exit_idx is None:                 # time-stop at last available bar
                exit_idx = min(entry_idx + max_days, n) - 1
                exit_price = c[exit_idx]
                reason = "time"

            buy_val = entry_price * qty
            sell_val = exit_price * qty
            gross = sell_val - buy_val
            ch = costs.round_trip(buy_val, sell_val, style=style).total
            net = gross - ch
            holding = (dates[exit_idx] - dates[entry_idx]).days
            bucket = tax.classify(holding, style=style)

            trades.append(Trade(
                entry_date=str(dates[entry_idx].date()),
                exit_date=str(dates[exit_idx].date()),
                holding_days=holding,
                entry=round(entry_price, 2),
                exit=round(float(exit_price), 2),
                qty=qty,
                gross_pnl=round(gross, 2),
                charges=round(ch, 2),
                net_pnl=round(net, 2),
                tax=0.0,                 # filled by _metrics after FY/bucket netting
                after_tax_pnl=round(net, 2),
                exit_reason=reason,
                bucket=bucket,
            ))
            i = exit_idx + 1                      # no overlapping positions
        else:
            i += 1

    return _metrics(trades, ticker, capital_per_trade, dates)


def _metrics(trades, ticker, capital, dates) -> dict:
    if not trades:
        return {"ticker": ticker, "trades": 0, "note": "no signals triggered"}

    # Tax is a financial-year, NET-of-losses quantity (Sec 70/71 set-off), NOT a
    # per-trade charge: short-term losses offset short-term gains within the FY, so
    # a net-losing book owes ~nothing. Compute it on the realized set and allocate
    # back to the winning trades so per-trade after-tax P&L stays consistent.
    total_tax, per_tax = tax.tax_on_realized(
        [(t.net_pnl, t.exit_date, t.bucket) for t in trades])
    for tr, txv in zip(trades, per_tax):
        tr.tax = round(txv, 2)
        tr.after_tax_pnl = round(tr.net_pnl - txv, 2)

    net = np.array([t.net_pnl for t in trades])
    after_tax = np.array([t.after_tax_pnl for t in trades])
    wins = net[net > 0]
    losses = net[net <= 0]

    gross_profit = wins.sum()
    gross_loss = -losses.sum()
    win_rate = len(wins) / len(trades)
    avg_win = wins.mean() if len(wins) else 0.0
    avg_loss = losses.mean() if len(losses) else 0.0  # negative
    # Expectancy per trade (net of costs), in rupees:
    expectancy = net.mean()
    profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else float("inf")

    total_net = net.sum()
    total_after_tax = after_tax.sum()
    total_charges = sum(t.charges for t in trades)
    # total_tax computed above via FY/bucket netting (not summed per-trade)

    span_years = max((dates[-1] - dates[0]).days / 365.25, 0.5)
    # Return on a single rolling capital block (non-overlapping trades):
    total_return_pct = total_after_tax / capital * 100
    cagr = ((1 + total_after_tax / capital) ** (1 / span_years) - 1) * 100 \
        if total_after_tax > -capital else -100.0

    # Sharpe ratio: mean/std of per-trade returns, annualized by trade frequency.
    # Risk-free rate assumed 0 (conservative). Rule of thumb: >1 good, >2 great,
    # <0 means the strategy loses money per unit of risk taken.
    rets = net / capital
    if len(rets) > 1 and rets.std(ddof=1) > 0:
        trades_per_year = len(rets) / span_years
        sharpe = rets.mean() / rets.std(ddof=1) * np.sqrt(trades_per_year)
    else:
        sharpe = 0.0

    return {
        "ticker": ticker,
        "trades": len(trades),
        "win_rate_pct": round(win_rate * 100, 1),
        "profit_factor": round(profit_factor, 2) if profit_factor != float("inf") else None,
        "expectancy_per_trade": round(expectancy, 0),
        # Capital-independent edge: mean net return per trade as a % of capital.
        # Use THIS for ranking -- it doesn't lurch when position size changes.
        "expectancy_pct": round(expectancy / capital * 100, 3),
        "avg_win": round(avg_win, 0),
        "avg_loss": round(avg_loss, 0),
        "reward_risk": round(avg_win / abs(avg_loss), 2) if avg_loss != 0 else None,
        "gross_pnl": round(sum(t.gross_pnl for t in trades), 0),
        "total_charges": round(total_charges, 0),
        "total_tax": round(total_tax, 0),
        "net_pnl_pre_tax": round(total_net, 0),
        "net_pnl_after_tax": round(total_after_tax, 0),
        "return_on_capital_pct": round(total_return_pct, 1),
        "cagr_pct": round(cagr, 1),
        "sharpe": round(sharpe, 2),
        "span_years": round(span_years, 1),
        "exit_breakdown": {
            r: sum(1 for t in trades if t.exit_reason == r)
            for r in ("target", "stop", "time")
        },
        "_trades": trades,
    }
