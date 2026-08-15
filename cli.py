#!/usr/bin/env python3
"""
kratos -- a fast, math-model (no-ML) signal & backtest CLI for Nifty 50 swing
trading, with full Indian cost + tax accounting.

Commands:
  analyze   <TICKER>     score one stock today + show stop/target + tax note
  scan      [--top N]    rank the whole Nifty 50 by signal score
  backtest  <TICKER>     test the strategy on history (costs + tax applied)
  costs     <BUY> <SELL> show the exact charge + tax breakdown for a trade

Examples:
  python cli.py analyze RELIANCE
  python cli.py scan --top 10
  python cli.py backtest TCS --capital 100000
  python cli.py costs 100000 115000 --days 200
"""

from __future__ import annotations

import argparse
import sys

from core import config


def _bar(score: float, width: int = 20) -> str:
    fill = int(round(score / 100 * width))
    return "[" + "#" * fill + "-" * (width - fill) + "]"


def _net_in_pocket(price, target, capital, style="delivery", holding_days=30):
    """What you actually keep if the target hits: after Zerodha charges AND tax."""
    from core import costs
    from core import tax
    qty = int(capital // price)
    if qty <= 0:
        return None
    buy, sell = price * qty, target * qty
    gross = sell - buy
    ch = costs.round_trip(buy, sell, style=style).total
    net = gross - ch
    tx, bucket = tax.tax_on_gain(net, holding_days, style=style)
    return {
        "qty": qty, "gross": gross, "charges": ch,
        "tax": tx, "bucket": bucket, "pocket": net - tx,
    }


def _feasibility(price, capital, style="delivery"):
    """Can the user afford this stock, and how badly do costs eat their position?
    Returns (affordable, qty, cost_drag_pct). Cost drag = round-trip charges as a
    % of the position value -- a flat-fee tax that hurts small positions most."""
    from core import costs
    qty = int(capital // price)
    if qty < 1:
        return False, 0, None
    pos = qty * price
    ch = costs.round_trip(pos, pos, style=style).total
    return True, qty, ch / pos * 100


def _print_pocket(price, target, capital, style="delivery"):
    p = _net_in_pocket(price, target, capital, style=style)
    if not p:
        return
    print(f"\n      If target hits (Rs {capital:,.0f} capital -> {p['qty']} shares):")
    print(f"        Gross profit     Rs {p['gross']:>10,.0f}")
    print(f"        - charges        Rs {p['charges']:>10,.0f}")
    print(f"        - tax ({p['bucket']})    Rs {p['tax']:>10,.0f}")
    print(f"        NET IN POCKET    Rs {p['pocket']:>10,.0f}")


def cmd_analyze(args):
    from core import data_fetch
    from core import signals

    df = data_fetch.fetch(args.ticker, period=args.period, use_cache=not args.refresh)
    sig = signals.score(df, args.ticker.upper())

    s = config.STRATEGY
    stop = round(sig.price - s["atr_stop_mult"] * sig.atr, 2)
    target = round(sig.price + s["atr_target_mult"] * sig.atr, 2)
    risk = sig.price - stop
    reward = target - sig.price

    print(f"\n  {sig.ticker}  ({sig.date})")
    print(f"  Price: Rs {sig.price:,.2f}   ATR(14): Rs {sig.atr:,.2f}")
    print(f"  Score: {sig.score:>5}/100  {_bar(sig.score)}  ==> {sig.verdict}\n")
    print("  Factor contributions:")
    for k, v in sig.components.items():
        print(f"    {k:<10} {v:>6.1f} / {signals.WEIGHTS[k]}")
    if sig.context < 0:
        print(f"    {'context':<10} {sig.context:>6.1f}   (entry-quality penalties)")
    print("\n  Read:")
    for note in sig.notes:
        print(f"    - {note}")
    if sig.penalties:
        print("\n  Entry-quality penalties (why this isn't a clean buy):")
        for p in sig.penalties:
            print(f"    - {p}")
    if sig.verdict == "BUY" and sig.atr > 0:
        print(f"\n  Trade plan (ATR-based):")
        print(f"    Entry  ~ Rs {sig.price:,.2f}")
        print(f"    Stop     Rs {stop:,.2f}   (risk Rs {risk:,.2f}/sh)")
        print(f"    Target   Rs {target:,.2f}   (reward Rs {reward:,.2f}/sh)")
        print(f"    Reward:Risk = {reward/risk:.2f} : 1" if risk > 0 else "")
        _print_pocket(sig.price, target, args.capital)
    print("\n  (Not financial advice. Verify with a backtest before risking money.)\n")


def cmd_scan(args):
    from core import data_fetch
    from core import signals

    print(f"Scanning Nifty 50 ({args.period} of data)... first run downloads, then caches.\n")
    rows = []
    universe = config.build_universe(args.watchlist, args.only_watchlist)
    print(f"  Universe: {len(universe)} stocks"
          + (" (Nifty 50 + watchlist)" if not args.only_watchlist and
             len(universe) > len(config.NIFTY_50) else "") + "\n")
    data = data_fetch.fetch_universe(
        universe, period=args.period, use_cache=not args.refresh)
    for t, df in data.items():
        try:
            sig = signals.score(df, t)
            rows.append(sig)
        except Exception as e:  # noqa: BLE001
            print(f"  ! score failed {t}: {e}")

    rows.sort(key=lambda x: x.score, reverse=True)
    top = rows[: args.top]
    print(f"\n{'#':>3}  {'TICKER':<12}{'PRICE':>11}{'SCORE':>7}  {'VERDICT':<7} BAR")
    print("  " + "-" * 64)
    for i, sig in enumerate(top, 1):
        print(f"{i:>3}  {sig.ticker:<12}{sig.price:>11,.1f}{sig.score:>7}  "
              f"{sig.verdict:<7} {_bar(sig.score, 16)}")
    buys = [s for s in rows if s.verdict == "BUY"]
    print(f"\n  {len(buys)} BUY / {len(rows)} scanned.\n")


def cmd_recommend(args):
    """Scan Nifty 50 and surface the best BUY candidates -- ranked by a CONVICTION
    score that blends (a) today's signal strength with (b) whether the strategy has
    historically made money on that specific stock. The second part is what stops
    you acting on a pretty-but-unreliable signal."""
    from core import backtest
    from core import data_fetch
    from core import signals

    # Capital is a real input: prompt if not supplied via --capital.
    if args.capital is None:
        try:
            raw = input("  Enter your capital per trade in Rs [default 100000]: ").strip()
            args.capital = float(raw.replace(",", "")) if raw else 100_000.0
        except (EOFError, ValueError):
            args.capital = 100_000.0
    print(f"  Using capital per trade: Rs {args.capital:,.0f}\n")

    universe = config.build_universe(args.watchlist, args.only_watchlist)
    print(f"Finding best bets in {len(universe)} stocks ({args.period})"
          + (" [fresh pull]" if args.refresh else " [cached if fresh]") + "...\n")
    data = data_fetch.fetch_universe(
        universe, period=args.period, use_cache=not args.refresh)

    # Rank at a FIXED reference capital so the historical edge is a stable property
    # of the strategy -- not something that lurches when you change your capital.
    # Flat costs are negligible at this size and every Nifty stock is affordable.
    REF_CAPITAL = 1_000_000

    candidates = []
    for t, df in data.items():
        try:
            sig = signals.score(df, t)
            if sig.verdict != "BUY":
                continue
            bt = backtest.run(df, t, capital_per_trade=REF_CAPITAL, style="delivery")
            exp_pct = bt.get("expectancy_pct", 0) or 0   # capital-independent
            hist_wr = bt.get("win_rate_pct", 0) or 0
            sharpe = bt.get("sharpe", 0) or 0
            n_tr = bt.get("trades", 0)
            # Conviction = today's signal, adjusted by HISTORICAL EDGE (now measured
            # capital-independently via expectancy% and Sharpe).
            edge_ok = n_tr >= 5 and exp_pct > 0
            sharpe_bonus = max(min(sharpe, 2.0), -1.0) * 6  # up to +12 / -6
            conviction = sig.score + (10 if edge_ok else (-15 if n_tr >= 5 else 0)) \
                + sharpe_bonus
            # Feasibility against the USER's actual capital (display only):
            afford, qty_user, drag = _feasibility(sig.price, args.capital)
            candidates.append({
                "sig": sig, "conviction": conviction,
                "hist_wr": hist_wr, "exp_pct": exp_pct, "sharpe": sharpe,
                "n_tr": n_tr, "edge_ok": edge_ok,
                "afford": afford, "qty_user": qty_user, "drag": drag,
            })
        except Exception as e:  # noqa: BLE001
            print(f"  ! skip {t}: {e}")

    candidates.sort(key=lambda x: x["conviction"], reverse=True)
    top = candidates[: args.top]

    if not top:
        print("  No BUY candidates right now. The market may be weak across the board\n"
              "  -- that itself is a signal to stay in cash.\n")
        return

    print(f"  Ranking uses a fixed reference capital so it's stable; your "
          f"Rs {args.capital:,.0f} only affects affordability + pocket.\n")
    print(f"  {'#':>2}  {'TICKER':<12}{'PRICE':>10}{'SCORE':>7}{'WIN%':>6}"
          f"{'EXP/TR':>8}{'SHARPE':>8}  {'AFFORD':<8}CONVICTION")
    print("  " + "-" * 80)
    not_afford, high_drag = [], []
    for i, c in enumerate(top, 1):
        s = c["sig"]
        if c["n_tr"] >= 5:
            wr = f"{c['hist_wr']:.0f}%"
            exp = f"{c['exp_pct']:+.2f}%"
            shp = f"{c['sharpe']:+.2f}"
        else:
            wr, exp, shp = "--", "thin", "--"
        if c["edge_ok"] and s.score >= 70 and c["sharpe"] >= 1.0:
            tag = "STRONG"
        elif c["edge_ok"] and c["sharpe"] > 0:
            tag = "OK"
        else:
            tag = "CAUTION"
        # Affordability against the user's real capital:
        if not c["afford"]:
            aff = "NO"
            not_afford.append(s.ticker)
        elif c["drag"] is not None and c["drag"] > 2.0:
            aff = f"{c['qty_user']}sh!"
            high_drag.append((s.ticker, c["drag"]))
        else:
            aff = f"{c['qty_user']}sh"
        print(f"  {i:>2}  {s.ticker:<12}{s.price:>10,.1f}{s.score:>7}{wr:>6}"
              f"{exp:>8}{shp:>8}  {aff:<8}{tag}")
    print("\n  Decision tree: STRONG = positive expectancy% + Sharpe>=1 + score>=70.")
    print("   OK = positive expectancy% & Sharpe. CAUTION = edge fails risk-adjusted.")
    print("   EXP/TR is % of capital (capital-independent). AFFORD = shares you can buy.")

    if not_afford:
        print(f"\n  ! Too pricey for Rs {args.capital:,.0f}: {', '.join(not_afford)} "
              f"(can't buy even 1 share).")
    if high_drag:
        worst = ", ".join(f"{t} ({d:.1f}%)" for t, d in high_drag)
        print(f"  ! High cost drag (>2% round-trip eats your edge): {worst}")
    if args.capital < 20000:
        print(f"  ! Rs {args.capital:,.0f} is very small for single-stock delivery -- "
              f"flat charges (DP Rs ~16/sell) make tiny positions uneconomical.")

    # Detail the #1 pick with a full trade plan so you can act or reject it.
    best = top[0]["sig"]
    c = top[0]
    st = config.STRATEGY
    stop = round(best.price - st["atr_stop_mult"] * best.atr, 2)
    target = round(best.price + st["atr_target_mult"] * best.atr, 2)
    risk, reward = best.price - stop, target - best.price
    print(f"\n  >>> TOP PICK: {best.ticker}  (score {best.score}, "
          f"historical {c['hist_wr']:.0f}% win over {c['n_tr']} trades)\n")
    for note in best.notes:
        print(f"      - {note}")
    print(f"\n      Trade plan:")
    print(f"        Entry  ~ Rs {best.price:,.2f}")
    print(f"        Stop     Rs {stop:,.2f}   (risk Rs {risk:,.2f}/sh)")
    print(f"        Target   Rs {target:,.2f}   (reward Rs {reward:,.2f}/sh)")
    if risk > 0:
        print(f"        Reward:Risk = {reward/risk:.2f} : 1")
    if not c["afford"]:
        print(f"\n      ! You can't afford 1 share of {best.ticker} "
              f"(Rs {best.price:,.0f}) with Rs {args.capital:,.0f}. Pick a cheaper name.")
    else:
        _print_pocket(best.price, target, args.capital)
        if c["drag"] is not None and c["drag"] > 2.0:
            print(f"      ! Cost drag {c['drag']:.1f}% of position -- charges are eating "
                  f"your edge. Bigger capital per trade would help.")
    if not c["edge_ok"]:
        print(f"\n      ! CAUTION: strategy has NOT been historically profitable on "
              f"{best.ticker}.\n        Today's signal looks good but the edge is unproven here.")
    print(f"\n  You decide. This ranks candidates; it does not place trades. "
          f"Not financial advice.\n")


def cmd_backtest(args):
    from core import backtest
    from core import data_fetch

    df = data_fetch.fetch(args.ticker, period=args.period)
    r = backtest.run(
        df, args.ticker.upper(),
        capital_per_trade=args.capital,
        style=args.style,
        min_score=args.min_score,
    )
    print(f"\n  Backtest: {r['ticker']}  ({r.get('span_years','?')}y, "
          f"style={args.style}, capital/trade Rs {args.capital:,.0f})\n")
    if r.get("trades", 0) == 0:
        print(f"  {r.get('note','no trades')}\n")
        return

    def line(k, v, suffix=""):
        print(f"    {k:<26}{v}{suffix}")

    line("Trades", r["trades"])
    line("Win rate", f"{r['win_rate_pct']}%")
    line("Profit factor", r["profit_factor"])
    line("Reward:Risk", r["reward_risk"])
    line("Expectancy / trade", f"Rs {r['expectancy_per_trade']:,.0f}")
    line("Avg win / avg loss", f"Rs {r['avg_win']:,.0f} / Rs {r['avg_loss']:,.0f}")
    print()
    line("Gross P&L", f"Rs {r['gross_pnl']:,.0f}")
    line("- Charges paid", f"Rs {r['total_charges']:,.0f}")
    line("- Tax paid", f"Rs {r['total_tax']:,.0f}")
    line("Net P&L (after tax)", f"Rs {r['net_pnl_after_tax']:,.0f}")
    line("Return on capital", f"{r['return_on_capital_pct']}%")
    line("CAGR (after tax)", f"{r['cagr_pct']}%")
    line("Sharpe (annualized)", r["sharpe"])
    line("Exits", r["exit_breakdown"])

    verdict = _backtest_verdict(r)
    print(f"\n  Verdict: {verdict}\n")


def _backtest_verdict(r) -> str:
    pf = r.get("profit_factor")
    exp = r.get("expectancy_per_trade", 0)
    sharpe = r.get("sharpe", 0)
    if exp is not None and exp > 0 and (pf is None or pf > 1.3) and sharpe >= 1.0:
        return "POSITIVE, risk-adjusted edge (Sharpe>=1) -- still validate out-of-sample."
    if exp is not None and exp > 0 and sharpe > 0:
        return "Marginal edge -- positive but low Sharpe; fragile, costs could erase it."
    return "NEGATIVE / poor risk-adjusted result -- this strategy loses on this stock."


def cmd_validate(args):
    """Backtest the strategy across the WHOLE universe and aggregate -- this is
    the honest answer to 'does it win, and how often?'"""
    from core import backtest
    from core import data_fetch

    universe = config.build_universe(args.watchlist, args.only_watchlist)
    print(f"Validating strategy across {len(universe)} stocks ({args.period})... "
          f"uses cache if fresh.\n")
    data = data_fetch.fetch_universe(universe, period=args.period)

    all_trades, per_stock = [], []
    for t, df in data.items():
        try:
            r = backtest.run(df, t, capital_per_trade=args.capital, style=args.style)
            if r.get("trades", 0) > 0:
                all_trades.extend(r["_trades"])
                per_stock.append(r)
        except Exception as e:  # noqa: BLE001
            print(f"  ! {t}: {e}")

    if not all_trades:
        print("  No trades generated.\n")
        return

    import numpy as np
    from core import tax
    net = np.array([tr.net_pnl for tr in all_trades])
    wins = net[net > 0]
    losses = net[net <= 0]
    pf = wins.sum() / -losses.sum() if losses.sum() < 0 else float("inf")
    profitable_stocks = sum(1 for r in per_stock if r["net_pnl_after_tax"] > 0)

    # Portfolio-level tax: net ALL realized gains/losses across the whole book
    # within each financial year + bucket before taxing (Sec 70/71 set-off). This
    # is more correct than summing the per-stock figures, which under-credit a
    # losing stock's losses against another stock's gains in the same year.
    total_tax, _ = tax.tax_on_realized(
        [(tr.net_pnl, tr.exit_date, tr.bucket) for tr in all_trades])
    total_after_tax = net.sum() - total_tax

    print(f"\n  === AGGREGATE (all Nifty 50, {len(all_trades)} trades) ===\n")
    print(f"    Trade win rate            {len(wins)/len(all_trades)*100:.1f}%")
    print(f"    Profit factor             {pf:.2f}")
    print(f"    Expectancy / trade        Rs {net.mean():,.0f} (pre-tax)")
    print(f"    Avg win / avg loss        Rs {wins.mean():,.0f} / Rs {losses.mean():,.0f}")
    print(f"    Profitable stocks         {profitable_stocks}/{len(per_stock)}")
    print(f"    Total net (after tax)     Rs {total_after_tax:,.0f}")
    print(f"    Total charges paid        Rs {sum(tr.charges for tr in all_trades):,.0f}")
    print(f"    Total tax paid            Rs {total_tax:,.0f} (FY netted, loss set-off)")

    win_rate = len(wins) / len(all_trades) * 100
    print(f"\n  Honest read:")
    if net.mean() > 0 and pf > 1.2:
        print(f"    Positive edge after costs+tax. Win rate {win_rate:.0f}%.")
        print(f"    NEXT: validate on out-of-sample / different period before real money.")
    else:
        print(f"    No reliable edge. Win rate {win_rate:.0f}%, but expectancy/PF say it")
        print(f"    does NOT make money after costs+tax. This is the COMMON result and")
        print(f"    is exactly why win-rate alone is a misleading target.\n")
    print()


def cmd_costs(args):
    from core import costs
    from core import tax

    cb = costs.round_trip(args.buy, args.sell, style=args.style)
    gross = args.sell - args.buy
    net = gross - cb.total
    tx, bucket = tax.tax_on_gain(net, args.days, style=args.style)

    print(f"\n  Trade: buy Rs {args.buy:,.0f} -> sell Rs {args.sell:,.0f} "
          f"({args.style}, held {args.days}d)\n")
    print(f"    Brokerage        Rs {cb.brokerage:>10,.2f}")
    print(f"    STT              Rs {cb.stt:>10,.2f}")
    print(f"    Exchange txn     Rs {cb.exchange_txn:>10,.2f}")
    print(f"    SEBI             Rs {cb.sebi:>10,.2f}")
    print(f"    Stamp duty       Rs {cb.stamp_duty:>10,.2f}")
    print(f"    GST              Rs {cb.gst:>10,.2f}")
    print(f"    DP charge        Rs {cb.dp:>10,.2f}")
    print(f"    {'-'*30}")
    print(f"    Total charges    Rs {cb.total:>10,.2f}")
    print(f"\n    Gross P&L        Rs {gross:>10,.2f}")
    print(f"    Net (post-cost)  Rs {net:>10,.2f}")
    print(f"    Tax ({bucket})   Rs {tx:>10,.2f}")
    print(f"    {'-'*30}")
    print(f"    IN POCKET        Rs {net - tx:>10,.2f}\n")


def build_parser():
    p = argparse.ArgumentParser(prog="kratos", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("analyze", help="score one stock today")
    a.add_argument("ticker")
    a.add_argument("--period", default="5y", help="history window (default 5y)")
    a.add_argument("--capital", type=float, default=100_000, help="capital for pocket calc")
    a.add_argument("--refresh", action="store_true", help="bypass cache, pull fresh")
    a.set_defaults(func=cmd_analyze)

    def add_universe_args(parser):
        parser.add_argument("--watchlist", default=None, metavar="FILE",
                            help="file of extra tickers (default: ./watchlist.txt if present)")
        parser.add_argument("--only-watchlist", action="store_true", dest="only_watchlist",
                            help="use ONLY the watchlist, skip Nifty 50")

    sc = sub.add_parser("scan", help="rank the Nifty 50 (+ watchlist)")
    sc.add_argument("--top", type=int, default=15)
    sc.add_argument("--period", default="2y", help="history window (default 2y)")
    sc.add_argument("--refresh", action="store_true", help="bypass cache, pull fresh")
    add_universe_args(sc)
    sc.set_defaults(func=cmd_scan)

    rc = sub.add_parser("recommend", help="best BUY bets ranked by conviction")
    rc.add_argument("--top", type=int, default=8)
    rc.add_argument("--period", default="3y", help="history window (default 3y)")
    rc.add_argument("--capital", type=float, default=None,
                    help="capital per trade in Rs (prompts if omitted)")
    rc.add_argument("--refresh", action="store_true", help="bypass cache, pull fresh")
    add_universe_args(rc)
    rc.set_defaults(func=cmd_recommend)

    bt = sub.add_parser("backtest", help="test strategy on history")
    bt.add_argument("ticker")
    bt.add_argument("--period", default="5y", help="history window (default 5y)")
    bt.add_argument("--capital", type=float, default=100_000)
    bt.add_argument("--style", choices=["delivery", "intraday"], default="delivery")
    bt.add_argument("--min-score", type=int, default=None, dest="min_score")
    bt.set_defaults(func=cmd_backtest)

    va = sub.add_parser("validate", help="backtest whole universe, aggregate edge")
    va.add_argument("--capital", type=float, default=100_000)
    va.add_argument("--style", choices=["delivery", "intraday"], default="delivery")
    va.add_argument("--period", default="5y", help="history window (default 5y)")
    add_universe_args(va)
    va.set_defaults(func=cmd_validate)

    co = sub.add_parser("costs", help="charge + tax breakdown for a trade")
    co.add_argument("buy", type=float)
    co.add_argument("sell", type=float)
    co.add_argument("--style", choices=["delivery", "intraday"], default="delivery")
    co.add_argument("--days", type=int, default=200)
    co.set_defaults(func=cmd_costs)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        args.func(args)
    except KeyboardInterrupt:
        sys.exit(130)
    except Exception as e:  # noqa: BLE001
        print(f"\nError: {e}\n", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
