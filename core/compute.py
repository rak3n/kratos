"""
Shared universe-computation pipeline: the exact logic behind every tab.

These are plain functions (no st.cache_data, no Streamlit) so they can run on the
main thread for the first synchronous build AND inside the background refresh
worker thread that warms the DB cache. The dashboard and the CLI both consume the
same numbers, and the verdicts match `python cli.py` exactly.
"""
from __future__ import annotations

import numpy as np

from . import backtest
from . import signals
from . import tax

# Capital-independent edge is measured at a fixed reference capital so ranking is
# a stable property of the strategy, not something that lurches with position size.
REF_CAPITAL = 1_000_000


def scan_rows(data: dict) -> list[dict]:
    """Today's signal for every stock (no backtest)."""
    out = []
    for t, df in data.items():
        try:
            s = signals.score(df, t)
            out.append(dict(ticker=t, price=s.price, score=s.score,
                            verdict=s.verdict, atr=s.atr, notes=s.notes))
        except Exception:  # noqa: BLE001
            pass
    return out


def recommend_rows(data: dict) -> list[dict]:
    """Signal + per-stock backtest edge for BUY-rated names."""
    cands = []
    for t, df in data.items():
        try:
            s = signals.score(df, t)
            if s.verdict != "BUY":
                continue
            bt = backtest.run(df, t, capital_per_trade=REF_CAPITAL, style="delivery")
            exp_pct = bt.get("expectancy_pct", 0) or 0
            sharpe = bt.get("sharpe", 0) or 0
            n_tr = bt.get("trades", 0)
            edge_ok = n_tr >= 5 and exp_pct > 0
            sharpe_bonus = max(min(sharpe, 2.0), -1.0) * 6
            conviction = s.score + (10 if edge_ok else (-15 if n_tr >= 5 else 0)) + sharpe_bonus
            if edge_ok and s.score >= 70 and sharpe >= 1.0:
                tag = "STRONG"
            elif edge_ok and sharpe > 0:
                tag = "OK"
            else:
                tag = "CAUTION"
            cands.append(dict(ticker=t, price=s.price, score=s.score, atr=s.atr,
                              win=bt.get("win_rate_pct", 0), exp_pct=exp_pct,
                              sharpe=sharpe, n_tr=n_tr, conviction=round(conviction, 1),
                              tag=tag, edge_ok=edge_ok, notes=s.notes))
        except Exception:  # noqa: BLE001
            pass
    cands.sort(key=lambda x: x["conviction"], reverse=True)
    return cands


def heatmap_rows(data: dict) -> list[dict]:
    """One row per stock for the heatmap: signal + (for BUY) backtest edge."""
    recs = {r["ticker"]: r for r in recommend_rows(data)}
    out = []
    for r in scan_rows(data):
        d = dict(ticker=r["ticker"], price=r["price"], score=r["score"],
                 verdict=r["verdict"], atr=r["atr"], tag="—", conviction=float(r["score"]),
                 edge_ok=False, exp_pct=None, sharpe=None, n_tr=0, notes=r["notes"])
        m = recs.get(r["ticker"])
        if m:
            d.update(tag=m["tag"], conviction=m["conviction"], edge_ok=m["edge_ok"],
                     exp_pct=m["exp_pct"], sharpe=m["sharpe"], n_tr=m["n_tr"], notes=m["notes"])
        out.append(d)
    return out


def validate_rows(data: dict, capital: float) -> dict:
    """Whole-universe aggregate edge (the honesty check)."""
    all_trades, per_stock = [], []
    for t, df in data.items():
        try:
            r = backtest.run(df, t, capital_per_trade=capital, style="delivery")
            if r.get("trades", 0) > 0:
                all_trades.extend(r["_trades"])
                per_stock.append(r)
        except Exception:  # noqa: BLE001
            pass
    if not all_trades:
        return {}
    net = np.array([tr.net_pnl for tr in all_trades])
    wins, losses = net[net > 0], net[net <= 0]
    pf = wins.sum() / -losses.sum() if losses.sum() < 0 else float("inf")
    total_tax, _ = tax.tax_on_realized([(tr.net_pnl, tr.exit_date, tr.bucket) for tr in all_trades])
    # Per-stock backtest result, ranked by net profit after tax (high -> low).
    # Each stock's tax is its own FY book (backtest.run), so these do not sum to
    # the group aggregate exactly -- display as "per-stock book", not parts of the
    # group's one tax pool.
    breakdown = sorted(
        (dict(ticker=r["ticker"], trades=r["trades"], win_rate_pct=r["win_rate_pct"],
              profit_factor=r["profit_factor"], expectancy_pct=r["expectancy_pct"],
              sharpe=r["sharpe"], net_pnl_after_tax=r["net_pnl_after_tax"])
         for r in per_stock),
        key=lambda r: r["net_pnl_after_tax"], reverse=True)
    return dict(
        trades=len(all_trades), win=len(wins) / len(all_trades) * 100, pf=pf,
        exp=net.mean(), avg_win=wins.mean() if len(wins) else 0,
        avg_loss=losses.mean() if len(losses) else 0,
        profitable=sum(1 for r in per_stock if r["net_pnl_after_tax"] > 0),
        n_stocks=len(per_stock), charges=sum(tr.charges for tr in all_trades),
        tax=total_tax, after_tax=net.sum() - total_tax,
        breakdown=breakdown,
    )
