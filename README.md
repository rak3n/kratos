# kratos — Nifty 50 signal & backtest engine (math models, no ML)

A fast, **rules-based** (no machine learning) CLI that scores Nifty 50 stocks for
swing/positional trades and backtests the strategy with the **full Indian cost +
tax stack** applied — so the P&L it shows is the money that actually reaches your
account.

> **It is honest by design.** Most retail backtests lie by ignoring costs and
> chasing win-rate. This one applies every charge and every tax, and reports
> **expectancy**, not just win-rate. If a strategy loses money, it will tell you.

## Why no ML?

You asked for math models for speed — correct instinct. A linear, weighted
rules engine is:
- **Fast** — scores a stock in microseconds, the whole universe in a blink.
- **Interpretable** — every signal shows *why* (factor-by-factor contribution).
- **Overfitting-resistant** — no parameters fitted to past prices, which is the
  single biggest reason retail ML trading systems fail in live markets.

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Commands

```bash
python cli.py recommend                   # BEST BETS: prompts for your capital, then ranks
python cli.py recommend --capital 250000  # ...or pass capital directly (no prompt)
python cli.py analyze RELIANCE            # score one stock today + trade plan
python cli.py scan --top 12               # rank the Nifty 50 by signal score
python cli.py backtest TCS                # test strategy on one stock's history
python cli.py validate                    # backtest WHOLE universe, aggregate edge
python cli.py costs 100000 115000 --days 200   # exact charge + tax breakdown
```

First run downloads from Yahoo Finance and caches to `.cache/`; later runs are instant.
Add `--refresh` to `recommend`/`analyze`/`scan` to bypass the cache and pull live data
(use it for a real decision after market close, ~3:30pm IST).

## Adding your own stocks (watchlist)

Drop a [`watchlist.txt`](watchlist.txt) in the project dir — one NSE symbol per line,
`#` for comments. It's **auto-merged** into `scan`, `recommend`, and `validate`
(duplicates of Nifty 50 names are removed):

```text
BSE
GOLDCASE
HDFCBANK   # already in Nifty 50 -> deduped
```

```bash
python cli.py scan                          # Nifty 50 + watchlist.txt automatically
python cli.py recommend --only-watchlist    # ONLY your watchlist, skip Nifty 50
python cli.py scan --watchlist myfile.txt   # use a different file
```

The `.NS` suffix is optional (`BSE` and `BSE.NS` both work). Unknown/illiquid symbols
are skipped gracefully with a warning rather than crashing the run.

### Optional: keep the watchlist in Supabase (Postgres)

If `SUPABASE_DB_*` credentials exist (in `.env` or the environment — see
[`.env.example`](.env.example)), the watchlist is loaded from a `watchlist` table
(auto-created on first use) instead of `watchlist.txt`, which stays as a fallback:

```env
SUPABASE_DB_HOST=aws-0-ap-northeast-2.pooler.supabase.com
SUPABASE_DB_PORT=6543
SUPABASE_DB_NAME=postgres
SUPABASE_DB_USER=postgres.<project-ref>
SUPABASE_DB_PASSWORD=<password>
# SUPABASE_DB_SSLMODE=require   # require (default) | verify-full | disable
```

The web app's **Watchlist** tab reads and writes that table. `.env` is gitignored;
on Streamlit Cloud / Hugging Face Spaces set the same variables in your secrets.

## `recommend` — your "best bet" shortlist

This is the decision command. It scans the Nifty 50, keeps only BUY-rated stocks, and
ranks them by **conviction** = today's signal score **blended with whether the strategy
has historically made money on that exact stock** (its backtested *expectancy*, not its
win-rate). A stock can score 84/100 today and still be flagged **CAUTION** if the
strategy bleeds money on it historically — that's the point. It then prints a full
trade plan (entry / stop / target / reward:risk) for the top pick so you can act or
reject it. **It ranks candidates for *you* to decide — it never places trades.**

**Decision tree (now risk-adjusted via Sharpe):**

| Tag | Meaning |
|-----|---------|
| STRONG | Positive expectancy **and Sharpe ≥ 1.0** and score ≥ 70 |
| OK | Positive expectancy and positive Sharpe |
| CAUTION | Good-looking score today but the edge fails on risk-adjusted history |

**Sharpe ratio** = return per unit of risk (annualized, risk-free assumed 0). >1 good,
>2 great, <0 means it loses money per unit of risk. It's now part of the gate, so a
stock that wins often but with wild swings can't earn STRONG.

**Capital is decoupled from ranking.** The historical edge is measured at a fixed
reference capital and reported as **EXP/TR %** (expectancy per trade as a % of capital),
so the ranking is a stable property of the strategy — it does **not** change when you
change your capital. Your capital only drives:
- the **AFFORD** column (how many shares you can buy; `NO` if you can't afford one),
- the **NET IN POCKET** figure (after charges + STCG tax), and
- **warnings**: stocks too pricey for your capital, >2% cost drag, or capital so small
  that flat charges (DP ~₹16/sell) make single-stock delivery uneconomical.

> Why this matters: an earlier version let capital feed position sizing inside the
> backtest, so a ₹5,000 run reranked everything (flat costs flipped marginal winners to
> losers; pricey stocks got skipped entirely). Now ₹5,000 and ₹1,00,000 produce the
> **same ranking** — only affordability and pocket differ.

Every trade plan (`recommend` top pick and `analyze`) prints a **NET IN POCKET** line —
the rupees you actually keep if the target hits, after Zerodha charges *and* STCG tax.

## How the score works (0–100)

Factors are weighted by **empirical support**, not folklore:

| Factor    | Weight | Rationale |
|-----------|:------:|-----------|
| Trend     | 30 | Price vs SMA50/200 — the regime filter. Best-documented. |
| Momentum  | 25 | 6m/12m return — the strongest market anomaly in the literature. |
| Volume    | 13 | OBV + above-average volume — confirms real participation. |
| MACD      | 12 | Trend-following momentum trigger. |
| RSI       | 10 | Guardrail — penalizes chasing overbought (>75). |
| Patterns  | 10 | Candlestick confirmation (engulfing, hammer, etc.) — **small by design.** |

Candlestick patterns are deliberately the *smallest* weight: isolated chart
patterns have weak empirical support and only matter as confirmation on top of
trend + volume.

### Entry-quality penalties (so it doesn't buy late tops)

The raw factors above love a stock that's above its moving averages with bullish
MACD — even if it's a late, extended bounce stalling under resistance. Four
**subtractive** penalties fix that:

- **ADX-scaled trend** — trend points are discounted when ADX is low (a range, not a trend).
- **Overextended** — penalize buying after a sharp 2-week run (poor risk/reward to chase).
- **Stalling under resistance** — near the 3-month high but *not* breaking out = buying into supply.
- **Rolling over** — consecutive down closes off a recent high with RSI fading = exhausting thrust.
- **Trend/momentum divergence** — MA-trend strong but 6–12m momentum weak = a shallow move dressed as a trend.

> Honest note: these penalties make the engine pick higher-quality entries and match a
> careful chart read (they correctly turn a late AXISBANK bounce from BUY into AVOID) —
> but on a choppy 2-year Nifty backtest they did **not** improve aggregate profitability.
> Better-looking entries ≠ more money when the whole style is fighting the regime. The
> fix for *that* is a market regime filter, not more signal tweaks.

## Indian tax & costs (FY2025-26, post-Budget 2024)

- **STCG** (≤1yr): 20% · **LTCG** (>1yr): 12.5% above ₹1.25L/yr · **Intraday**: slab (≈30%)
- Full per-trade stack: STT, stamp duty, NSE txn, SEBI, 18% GST, DP charge.
- Edit all rates in [config.py](config.py) — one place, everything updates.

## A note on results

When run over a recent ~2-year window, the default strategy across the Nifty 50
shows a **negative edge after costs and tax** (low win rate, profit factor < 1).
**This is expected and is the system working correctly** — beating an efficient,
liquid large-cap index with public signals is genuinely hard. Use `validate` as
your reality check before risking capital, and treat any positive result with
suspicion until it holds out-of-sample.

## Roadmap / where to find real edge

1. **Walk-forward / out-of-sample splits** — never trust a single in-sample run.
2. **Tune exits** — the ATR stop/target multiples drive most of the P&L.
3. **Regime filter** — only take signals when the Nifty index itself is in an uptrend.
4. **Test on different periods** — 2020–2021 vs 2022–2023 behave very differently.
5. **Portfolio-level position sizing & risk caps.**

## Limitations (read these)

- Free Yahoo data has occasional gaps / symbol changes (e.g. `TATAMOTORS`,
  `LTIM` may intermittently fail — re-run to pick them up). No real order-book /
  buy-sell pressure data is available for free; "volume" here is daily volume.
- LTCG ₹1.25L exemption is modeled per-trade (conservative), not as the single
  annual bucket it really is.
- Single-position-per-stock model; no slippage beyond costs; not portfolio-level.
- **This is not financial advice.** It is a research and learning tool.
