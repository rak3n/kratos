#!/usr/bin/env python3
"""
Exit-geometry sweep with an OUT-OF-SAMPLE holdout (roadmap item 2: "tune exits").

The audit showed the strategy's negative edge is driven by the ATR stop/target
geometry, not the signal: the 2xATR stop fires far more often than the 3xATR
target, so realized reward:risk (1.37) sits below the win-rate's breakeven.

This sweeps a grid of (stop_mult, target_mult) across the whole universe and, for
each cell, reports PRE-TAX expectancy / profit-factor / win-rate split into:
  - IS  (in-sample): trades entered in the FIRST `--split` fraction of the window
  - OOS (holdout)  : trades entered in the REMAINING fraction

Why the split matters: any geometry can be made to look good on one fixed window
(that is exactly the overfitting the README warns about). A geometry worth trusting
must hold up on data it was NOT chosen on. Same params are applied to both halves;
this is a stability check, not a re-optimizing walk-forward, but it is enough to
expose a cell that only works in-sample.

Usage:
  python sweep.py                      # default grid, 3y data, 60/40 split
  python sweep.py --period 5y --split 0.5
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from core import backtest
from core import config
from core import data_fetch


def _agg(trades):
    """Pre-tax aggregate stats for a list of Trade objects."""
    if not trades:
        return {"n": 0, "exp": 0.0, "pf": 0.0, "win": 0.0}
    net = np.array([t.net_pnl for t in trades])
    wins, losses = net[net > 0], net[net <= 0]
    gl = -losses.sum()
    return {
        "n": len(trades),
        "exp": net.mean(),
        "pf": (wins.sum() / gl) if gl > 0 else float("inf"),
        "win": len(wins) / len(net) * 100,
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--period", default="3y")
    p.add_argument("--capital", type=float, default=100_000)
    p.add_argument("--split", type=float, default=0.60,
                   help="in-sample fraction of the calendar window (default 0.60)")
    args = p.parse_args(argv)

    stop_grid = [1.5, 2.0, 2.5, 3.0]
    target_grid = [2.0, 3.0, 4.0, 4.5]

    universe = config.build_universe()
    print(f"Loading {len(universe)} stocks ({args.period})...")
    data = data_fetch.fetch_universe(universe, period=args.period)
    data = {t: df for t, df in data.items() if len(df) > 250}

    # Global calendar cutoff between in-sample and out-of-sample.
    starts = [df.index[0] for df in data.values()]
    ends = [df.index[-1] for df in data.values()]
    t0, t1 = min(starts), max(ends)
    cutoff = t0 + (t1 - t0) * args.split
    print(f"  IS = entries before {cutoff.date()}, OOS = on/after "
          f"(split={args.split:.0%}). Capital Rs{args.capital:,.0f}, PRE-TAX.\n")

    rows = []
    for sm in stop_grid:
        for tm in target_grid:
            is_tr, oos_tr = [], []
            for t, df in data.items():
                try:
                    r = backtest.run(df, t, capital_per_trade=args.capital,
                                     style="delivery", stop_mult=sm, target_mult=tm)
                except Exception:  # noqa: BLE001
                    continue
                for tr in r.get("_trades", []):
                    (is_tr if str(tr.entry_date) < str(cutoff.date()) else oos_tr).append(tr)
            rows.append((sm, tm, _agg(is_tr), _agg(oos_tr)))

    rr = lambda sm, tm: tm / sm
    base = config.STRATEGY
    print(f"  {'STOP':>5}{'TGT':>5}{'R:R':>5}   "
          f"{'IS_n':>6}{'IS_exp':>9}{'IS_pf':>7}{'IS_win':>7}   "
          f"{'OOS_n':>6}{'OOS_exp':>9}{'OOS_pf':>7}{'OOS_win':>7}")
    print("  " + "-" * 86)
    for sm, tm, a, b in sorted(rows, key=lambda x: x[3]["exp"], reverse=True):
        star = "  <- default" if (sm == base["atr_stop_mult"]
                                  and tm == base["atr_target_mult"]) else ""
        print(f"  {sm:>5.1f}{tm:>5.1f}{rr(sm,tm):>5.2f}   "
              f"{a['n']:>6}{a['exp']:>9,.0f}{a['pf']:>7.2f}{a['win']:>6.1f}%   "
              f"{b['n']:>6}{b['exp']:>9,.0f}{b['pf']:>7.2f}{b['win']:>6.1f}%{star}")

    print("\n  Read: a geometry is only interesting if BOTH IS_exp and OOS_exp are")
    print("  positive with PF>1. A cell that is great IS but negative OOS is overfit.")
    print("  All figures are PRE-TAX (the edge question is settled before tax).\n")


if __name__ == "__main__":
    main()
