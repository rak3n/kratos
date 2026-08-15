#!/usr/bin/env python3
"""
kratos — Nifty 50 signal & backtest engine — live heatmap dashboard.

The landing view is a TradingView-style heatmap: every stock is a tile, bigger +
greener = the strongest candidate to consider. It computes automatically on load
and can auto-refresh, so the "what do I do today?" decision is one glance, not a
pile of buttons. Capital still drives the top-pick pocket math.

Thin presentation layer over the exact same modules the CLI uses
(signals / backtest / costs / tax / config / indicators / data_fetch).
No logic is duplicated or re-tuned here — the verdict matches `python cli.py`.

Run locally:   streamlit run app.py
Deploy (free): see DEPLOY.md
"""
from __future__ import annotations

import os
import threading
import time

import pandas as pd
import plotly.express as px
import streamlit as st

from core import (backtest, cache_db, compute, config, costs, data_fetch,
                  indicators, signals, tax, watchlist_db)

st.set_page_config(page_title="kratos · live heatmap", page_icon="📈", layout="wide")

CSS = """
.stApp { background: radial-gradient(1200px 600px at 25% -10%, #0c2b21 0%, #0a0f16 48%, #0a0f16 100%); }
[data-testid="stSidebar"] { background: #0c1118; border-right: 1px solid #1c2733; }
.block-container { padding-top: 1.2rem; padding-bottom: 3rem; }
h1, h2, h3, h4 { letter-spacing: -0.02em; }

.hero { margin: 0 0 0.6rem; padding: 1rem 1.3rem; border: 1px solid #1c2733; border-radius: 14px;
        background: linear-gradient(120deg, rgba(20, 47, 39, 0.6), rgba(15, 20, 30, 0.3)); }
.hero-title { font-size: 1.6rem; font-weight: 800; letter-spacing: -0.02em; }
.hero-sub { font-size: 1rem; color: #8b98a9; font-weight: 600; }
.hero-tag { color: #8b98a9; font-size: 0.85rem; margin: 3px 0 8px; }

.badge { display: inline-block; padding: 2px 10px; border-radius: 999px; font-size: 11px;
         font-weight: 700; letter-spacing: 0.05em; margin-right: 4px; }
.badge-buy     { background: rgba(46, 158, 107, 0.16); color: #4ade80; border: 1px solid rgba(46, 158, 107, 0.45); }
.badge-watch   { background: rgba(217, 165, 24, 0.14); color: #fbbf24; border: 1px solid rgba(217, 165, 24, 0.4); }
.badge-avoid   { background: rgba(224, 86, 86, 0.14); color: #f87171; border: 1px solid rgba(224, 86, 86, 0.4); }
.badge-strong  { background: rgba(34, 197, 94, 0.18); color: #4ade80; border: 1px solid rgba(34, 197, 94, 0.5); }
.badge-ok      { background: rgba(56, 189, 248, 0.13); color: #38bdf8; border: 1px solid rgba(56, 189, 248, 0.4); }
.badge-caution { background: rgba(245, 158, 11, 0.14); color: #fbbf24; border: 1px solid rgba(245, 158, 11, 0.4); }
.badge-muted   { background: rgba(120, 132, 148, 0.14); color: #9aa6b4; border: 1px solid rgba(120, 132, 148, 0.3); }

.mono { font-family: ui-monospace, "SF Mono", "JetBrains Mono", Menlo, monospace; }
.ticker-name { font-size: 1.25rem; font-weight: 800; letter-spacing: -0.02em; line-height: 1.1; }
.ticker-sub { font-size: 0.78rem; color: #8b98a9; }

.mini-l { font-size: 10px; letter-spacing: 0.08em; color: #8b98a9; text-transform: uppercase; }
.mini-v { font-size: 15px; font-weight: 700; margin-top: 3px; }

.ring { width: 52px; height: 52px; border-radius: 50%; display: flex; align-items: center;
        justify-content: center; margin: 0 auto; }
.ring-inner { width: 39px; height: 39px; border-radius: 50%; background: #0f1622;
              display: flex; align-items: center; justify-content: center;
              font-size: 13px; font-weight: 800; color: #e8eef6; }

[data-testid="stMetricValue"] { font-size: 1.35rem; font-weight: 800; }
[data-testid="stMetricLabel"] { color: #8b98a9; letter-spacing: 0.03em; }

.stTabs [data-baseweb="tab-list"] { gap: 4px; }
.stTabs [data-baseweb="tab"] { padding: 6px 14px; border-radius: 10px 10px 0 0; }
.stButton > button[kind="primary"] {
  background: linear-gradient(135deg, #1f7a54, #2e9e6b);
  border: none; font-weight: 700; border-radius: 10px; padding: 0.5rem 1.1rem;
}
.stButton > button[kind="primary"]:hover { background: linear-gradient(135deg, #25905f, #35b57c); }
.stButton > button[kind="secondary"] { border-radius: 10px; }

div[data-testid="stDataFrame"] { border-radius: 12px; overflow: hidden; }
[data-testid="stExpander"] { border-radius: 12px; }

.foot { color: #5b6674; font-size: 0.78rem; margin-top: 2.5rem; }

/* ---- Mobile: stack all columns, shrink hero, keep tabs swipeable ---- */
@media (max-width: 760px) {
  .block-container { padding: 0.6rem 0.7rem 2rem; }
  .hero { padding: 0.9rem 1rem; }
  .hero-title { font-size: 1.3rem; }
  .hero-tag { font-size: 0.78rem; }
  [data-testid="stHorizontalBlock"] { flex-direction: column !important; }
  [data-testid="stHorizontalBlock"] > div {
    width: 100% !important;
    flex: 0 0 auto !important;
    min-width: 0 !important;
  }
  [data-testid="stMetricValue"] { font-size: 1.2rem; }
  .stTabs [data-baseweb="tab-list"] { overflow-x: auto; flex-wrap: nowrap; }
  [data-testid="stPlotlyChart"] iframe,
  [data-testid="stPlotlyChart"] > div { min-width: 0 !important; }
}
"""
st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# Cached data + compute.
#   - st.cache_data wraps the expensive Yahoo fetch + backtest calls (per-run).
#   - The final heatmap/validate ROWS are persisted to the DB cache
#     (core/cache_db.py) so a reload renders instantly while a background worker
#     recomputes and writes fresh rows back -- "old data now, new data shortly".
# --------------------------------------------------------------------------- #
@st.cache_data(ttl=3600, show_spinner=False)
def load_one(ticker: str, period: str, fresh: bool) -> pd.DataFrame:
    return data_fetch.fetch(ticker, period=period, use_cache=not fresh)


@st.cache_data(ttl=3600, show_spinner=False)
def load_universe(tickers: tuple, period: str, fresh: bool) -> dict:
    return data_fetch.fetch_universe(list(tickers), period=period, use_cache=not fresh)


@st.cache_data(ttl=3600, show_spinner=False)
def scan_universe(tickers: tuple, period: str, fresh: bool) -> list[dict]:
    """Today's signal for every stock (no backtest) -- powers the Universe tab."""
    return compute.scan_rows(load_universe(tickers, period, fresh))


@st.cache_data(ttl=3600, show_spinner=False)
def recommend_universe(tickers: tuple, period: str, fresh: bool) -> list[dict]:
    """Signal + per-stock backtest edge for BUY-rated names -- powers the heatmap."""
    return compute.recommend_rows(load_universe(tickers, period, fresh))


@st.cache_data(ttl=3600, show_spinner=False)
def heatmap_data(tickers: tuple, period: str, fresh: bool) -> list[dict]:
    """One row per stock for the heatmap: signal + (for BUY) backtest edge."""
    return compute.heatmap_rows(load_universe(tickers, period, fresh))


@st.cache_data(ttl=3600, show_spinner=False)
def validate_universe(tickers: tuple, period: str, fresh: bool, capital: float) -> dict:
    """Whole-universe aggregate edge (the honesty check) -- powers Validate."""
    return compute.validate_rows(load_universe(tickers, period, fresh), capital)


# --------------------------------------------------------------------------- #
# Persistent results cache + background refresh worker
# --------------------------------------------------------------------------- #
def universe_cache_key(universe: tuple, period: str) -> str:
    """Stable DB-cache key for a (universe, history window) combination."""
    return ",".join(universe) + "|" + period


_refresh_active: set[str] = set()
_refresh_lock = threading.Lock()


def validate_cache_key(cache_key: str, capital: float) -> str:
    return f"{cache_key}|val|{capital:g}"


def _spawn_background_refresh(cache_key: str, tickers: tuple, period: str,
                              capital: float | None = None) -> None:
    """Recompute one (universe, period) in a daemon thread and write the result
    back to the DB cache, so the next reload renders fresh data instantly.
    Optionally also recomputes the whole-universe validate aggregate for a given
    capital. No-op while a refresh for that key is already running -- rapid reruns
    can never pile up duplicate workers."""
    with _refresh_lock:
        if cache_key in _refresh_active:
            return
        _refresh_active.add(cache_key)

    def _work():
        try:
            data = data_fetch.fetch_universe(list(tickers), period=period, use_cache=True)
            rows = compute.heatmap_rows(data)
            if rows:
                cache_db.save_cached(cache_key, rows)
            if capital is not None:
                cache_db.save_cached(validate_cache_key(cache_key, capital),
                                     [compute.validate_rows(data, capital)])
        except Exception as e:  # noqa: BLE001
            print(f"[kratos] background refresh failed: {e}")
        finally:
            with _refresh_lock:
                _refresh_active.discard(cache_key)

    threading.Thread(target=_work, daemon=True,
                     name=f"kratos-refresh-{cache_key[:24]}").start()


# --------------------------------------------------------------------------- #
# Small helpers (ported from cli.py so the web mirrors the CLI exactly)
# --------------------------------------------------------------------------- #
def trade_plan(price, atr):
    s = config.STRATEGY
    stop = round(price - s["atr_stop_mult"] * atr, 2)
    target = round(price + s["atr_target_mult"] * atr, 2)
    return stop, target, round(price - stop, 2), round(target - price, 2)


def pocket(price, target, capital, style="delivery", holding_days=30):
    qty = int(capital // price)
    if qty <= 0:
        return None
    buy, sell = price * qty, target * qty
    gross = sell - buy
    ch = costs.round_trip(buy, sell, style=style).total
    net = gross - ch
    tx, bucket = tax.tax_on_gain(net, holding_days, style=style)
    return dict(qty=qty, gross=gross, charges=ch, tax=tx, bucket=bucket, net=net - tx)


def inr(x):
    return f"₹{x:,.0f}"


def badge(text, cls="badge-muted"):
    return f'<span class="badge {cls}">{text}</span>'


def verdict_badge(verdict):
    return badge(verdict, {"BUY": "badge-buy", "WATCH": "badge-watch", "AVOID": "badge-avoid"}[verdict])


def tag_badge(tag):
    cls = {"STRONG": "badge-strong", "OK": "badge-ok", "CAUTION": "badge-caution"}.get(tag, "badge-muted")
    return badge(tag, cls)


def score_ring(score):
    deg = max(0.0, min(score, 100)) / 100 * 360
    color = "#2e9e6b" if score >= 60 else ("#d9a518" if score >= 45 else "#e05656")
    return (f'<div class="ring" style="background:conic-gradient({color} {deg:.0f}deg, #232d3a 0deg)">'
            f'<div class="ring-inner">{score:.0f}</div></div>')


def mini(label, value, color=None):
    c = f"color:{color};" if color else ""
    return f'<div style="{c}"><div class="mini-l">{label}</div><div class="mini-v mono">{value}</div></div>'


def price_chart(df, n=240, height=320):
    enr = indicators.enrich(df).tail(n)
    data = enr[["close", "sma50", "sma200"]].rename(
        columns={"close": "Price", "sma50": "SMA 50", "sma200": "SMA 200"})
    st.line_chart(data, color=["#22d3ee", "#f59e0b", "#8b5cf6"], height=height)


def clear_data_cache():
    for f in (load_one, load_universe, scan_universe, recommend_universe,
              heatmap_data, validate_universe):
        f.clear()


def parse_watchlist_text(text: str) -> list[str]:
    """Turn freeform user input into clean NSE symbols (comments + blanks dropped)."""
    out: list[str] = []
    for line in text.splitlines():
        sym = line.split("#", 1)[0].strip().upper()
        if not sym:
            continue
        if sym.endswith(".NS"):
            sym = sym[:-3]
        if sym not in out:
            out.append(sym)
    return out


def save_watchlist(tickers: list[str]) -> str:
    """Write tickers to watchlist.txt, preserving the file's comment header."""
    path = config.DEFAULT_WATCHLIST
    header = []
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                if not line.strip() or line.strip().startswith("#"):
                    header.append(line)
    with open(path, "w") as f:
        f.writelines(header)
        if header and not header[-1].endswith("\n"):
            f.write("\n")
        for t in tickers:
            f.write(f"{t}\n")
    return path


# --------------------------------------------------------------------------- #
# Persistent state
# --------------------------------------------------------------------------- #
state = st.session_state
for k in ("univ", "univ_key", "dd", "dd_key", "val", "val_key",
          "val_quick", "need_refresh", "last_pull", "last_clear"):
    if k not in state:
        if k == "need_refresh":
            state.need_refresh = True
        elif k in ("last_pull", "last_clear"):
            setattr(state, k, 0.0)
        else:
            setattr(state, k, None)


# --------------------------------------------------------------------------- #
# Sidebar (inputs)
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.title("📈 kratos")
    st.caption("Live heatmap · Nifty 50 + watchlist · no ML")
    st.subheader("Setup")
    capital = st.number_input("Capital per trade (₹)", min_value=1_000,
                              value=10_000, step=1_000, key="capital")
    period = st.selectbox("History window", ["2y", "3y", "5y"], index=1, key="period")
    uni_mode = st.radio("Universe", ["Nifty 50 + watchlist", "Nifty 50 only", "Watchlist only"],
                        key="uni_mode")
    fresh = st.checkbox("Live mode (bypass cache)", value=False, key="fresh")
    auto = st.selectbox("Auto-refresh", ["Off", "30 sec", "1 min", "5 min", "15 min"],
                        index=3, key="auto")
    st.button("↻ Refresh now", type="primary", key="refresh_now",
              on_click=lambda: state.update(need_refresh=True))
    watch = config.load_watchlist(None)   # one DB read, reused for the whole script
    extra = [t for t in watch if t not in config.NIFTY_50]
    if extra:
        src = "Supabase" if watchlist_db.available() else "watchlist.txt"
        st.caption(f"**{src}** adds {len(extra)} names — "
                   f"{', '.join(extra[:5])}{' …' if len(extra) > 5 else ''}")
    st.divider()
    st.caption("⚠️ Research & learning tool. **Not investment advice.** "
               "See the *Validate* tab before risking money.")

if uni_mode == "Nifty 50 only":
    universe = tuple(config.NIFTY_50)
elif uni_mode == "Watchlist only":
    universe = tuple(watch)
else:
    universe = tuple(dict.fromkeys(list(config.NIFTY_50) + watch))

AUTO_S = {"Off": None, "30 sec": 30, "1 min": 60, "5 min": 300, "15 min": 900}

# --------------------------------------------------------------------------- #
# Hero
# --------------------------------------------------------------------------- #
st.markdown(
    f"""<div class="hero">
      <div class="hero-title">kratos <span class="hero-sub">— what to do today</span></div>
      <div class="hero-tag">Bigger + greener tile = stronger candidate to consider · full Indian
      cost + tax stack · {len(universe)} stocks
      {('· auto-updates every ' + auto.lower()) if AUTO_S[auto] else '· auto-update off'}</div>
      {badge('BUY', 'badge-buy')} {badge('WATCH', 'badge-watch')} {badge('AVOID', 'badge-avoid')}
      <span style="color:#8b98a9;font-size:.85rem;margin-left:6px">
      tile colour = signal score (0–100) · tile size = conviction</span>
    </div>""",
    unsafe_allow_html=True)

st.warning("**No demonstrated edge.** Backtested across the Nifty 50 this strategy "
           "loses money after costs (see *Validate*). This app reports signals and "
           "*expectancy* honestly — it does **not** place trades and is **not** advice.")

tab_heat, tab_univ, tab_dd, tab_watch, tab_val, tab_about = st.tabs(
    ["🔥 Heatmap", "📊 Universe", "🔍 Deep dive", "📝 Watchlist", "✅ Validate", "ℹ️ About"])


# =========================================================================== #
# 🔥 Heatmap — the one-glance decision view
# =========================================================================== #
def build_treemap(rows: list[dict], group_by: str) -> px.treemap:
    df = pd.DataFrame(rows)
    df["tile"] = df["ticker"] + " " + df["score"].round(0).astype(int).astype(str)
    df["size"] = df["conviction"].clip(lower=5)
    df["verdict"] = pd.Categorical(df["verdict"], categories=["BUY", "WATCH", "AVOID"], ordered=True)

    def stats(r):
        if r["n_tr"] >= 5 and r["exp_pct"] is not None:
            return f"exp {r['exp_pct']:.2f}% · sharpe {r['sharpe']:.2f}"
        return "no backtest edge"
    df["stats"] = df.apply(stats, axis=1)
    path = (["root", "verdict", "tile"] if group_by == "Verdict" else ["root", "tile"])
    if group_by == "Verdict":
        df["root"] = "BUY / WATCH / AVOID"
    else:
        df["root"] = f"Nifty 50 + watchlist"
    fig = px.treemap(
        df, path=path, values="size", color="score",
        range_color=(0, 100),
        color_continuous_scale=[
            (0.00, "#7f1d1d"), (0.45, "#b45309"), (0.50, "#365314"),
            (0.60, "#166534"), (1.00, "#22c55e")],
        custom_data=["ticker", "verdict", "tag", "score", "price", "stats"])
    fig.update_traces(
        texttemplate="%{label}",
        textfont=dict(size=13, family="ui-monospace, monospace", color="#e8eef6"),
        hovertemplate=(
            "<b>%{customdata[0]}</b><br>"
            "score <b>%{customdata[3]:.0f}</b>/100 · %{customdata[1]}<br>"
            "edge: %{customdata[2]} · %{customdata[5]}<br>"
            "price ₹%{customdata[4]:,.0f}"
            "<extra></extra>"))
    fig.update_layout(
        height=620, margin=dict(t=6, b=6, l=6, r=6),
        paper_bgcolor="rgba(0,0,0,0)", font=dict(color="#c6d0dc"),
        dragmode=False,
        coloraxis_colorbar=dict(title="Score", thickness=12, len=0.6,
                                x=1.0, y=0.5, outlinewidth=0,
                                tickfont=dict(size=11)))
    return fig


with tab_heat:
    interval_s = AUTO_S[auto]
    if state.need_refresh or (interval_s and time.time() - state.last_clear > interval_s):
        clear_data_cache()
        state.need_refresh = False
        state.last_clear = time.time()

    def heat_view():
        max_age = interval_s or 300  # background refresh cadence (5 min default)
        cache_key = universe_cache_key(universe, period)

        if fresh:
            # Live mode: the user explicitly wants a fresh pull now -- block for it,
            # then warm the DB cache so the next load is instant.
            with st.spinner(f"Updating {len(universe)} stocks…"):
                rows = heatmap_data(universe, period, True)
            cache_db.save_cached(cache_key, rows)
            shown_ts = state.last_pull = time.time()
            stale = False
        else:
            cached = cache_db.load_cached(cache_key, max_age=max_age)
            if cached is not None:
                # Show the cached result instantly; refresh in the background.
                rows = cached["rows"]
                shown_ts = state.last_pull = cached["computed_at"]
                stale = cached["stale"]
                if stale:
                    _spawn_background_refresh(cache_key, universe, period)
            else:
                # Nothing cached yet -- the one-time full build, then persist it.
                with st.spinner(f"First run — building signals for {len(universe)} stocks…"):
                    rows = heatmap_data(universe, period, False)
                cache_db.save_cached(cache_key, rows)
                shown_ts = state.last_pull = time.time()
                stale = False

        if not rows:
            st.info("No data yet — Yahoo may be rate-limiting, or nothing is cached. "
                    "Try again shortly or pick a different universe.")
            return

        if stale:
            st.caption(f"Showing cached results from "
                       f"{time.strftime('%H:%M:%S', time.localtime(shown_ts))} IST — "
                       "refreshing in the background…")

        group_by = "Verdict"
        fig = build_treemap(rows, group_by)
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

        buys = sorted([r for r in rows if r["verdict"] == "BUY"],
                      key=lambda r: r["conviction"], reverse=True)
        top = buys[0] if buys else sorted(rows, key=lambda r: r["score"], reverse=True)[0]

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("BUY signals", len(buys))
        c2.metric("Top pick", top["ticker"])
        c3.metric("Top pick score", f"{top['score']:.0f}/100")
        c4.metric("Top pick edge", top["tag"] if top["tag"] != "—" else "no BUY",
                  "hold cash" if not buys else None)

        st.markdown("### Shortlist — ranked by conviction")
        shortlist = buys[:4] if buys else sorted(rows, key=lambda r: r["score"], reverse=True)[:4]
        cols = st.columns(4)
        for col, cand in zip(cols, shortlist):
            with col:
                stop, target, risk, reward = trade_plan(cand["price"], cand["atr"])
                rr = f"{reward / risk:.2f}" if risk > 0 else "—"
                hist = cand["n_tr"] >= 5
                with st.container(border=True):
                    h, b = st.columns([1, 2.2])
                    with h:
                        st.markdown(score_ring(cand["score"]), unsafe_allow_html=True)
                    with b:
                        st.markdown(f'<div class="ticker-name">{cand["ticker"]}</div>'
                                    f'<div style="margin-top:4px">{tag_badge(cand["tag"])}</div>'
                                    f'<div class="ticker-sub">conviction {cand["conviction"]:.1f}</div>',
                                    unsafe_allow_html=True)
                    g1, g2, g3, g4 = st.columns(4)
                    g1.markdown(mini("Price", inr(cand["price"])), unsafe_allow_html=True)
                    g2.markdown(mini("Exp/trade", f'{cand["exp_pct"]:.2f}%' if hist else "—",
                                     "#4ade80" if (cand["exp_pct"] or 0) > 0 else "#f87171"),
                                unsafe_allow_html=True)
                    g3.markdown(mini("Sharpe", f'{cand["sharpe"]:.2f}' if hist else "—"),
                                unsafe_allow_html=True)
                    g4.markdown(mini("R : R", rr), unsafe_allow_html=True)
                    s1, s2 = st.columns(2)
                    s1.markdown(mini("Stop", inr(stop), "#f87171"), unsafe_allow_html=True)
                    s2.markdown(mini("Target", inr(target), "#4ade80"), unsafe_allow_html=True)
                    pk = pocket(cand["price"], target, capital)
                    if pk:
                        t1, t2 = st.columns(2)
                        t1.markdown(mini("Tax", inr(pk["tax"]), "#fbbf24"), unsafe_allow_html=True)
                        t2.markdown(mini("In pocket", inr(pk["net"]),
                                          "#4ade80" if pk["net"] > 0 else "#f87171"),
                                    unsafe_allow_html=True)

        st.markdown("### Plan for the top pick")
        stop, target, risk, reward = trade_plan(top["price"], top["atr"])
        p1, p2, p3, p4 = st.columns(4)
        p1.metric("Entry ~", inr(top["price"]))
        p2.metric("Stop", inr(stop), f"-{inr(risk)}/sh", delta_color="inverse")
        p3.metric("Target", inr(target), f"+{inr(reward)}/sh")
        p4.metric("Reward : Risk", f"{reward / risk:.2f} : 1" if risk > 0 else "—")
        p = pocket(top["price"], target, capital)
        if p:
            st.markdown(f"**If target hits** ({inr(capital)} → {p['qty']} shares): "
                        f"gross {inr(p['gross'])} − charges {inr(p['charges'])} − "
                        f"tax/{p['bucket']} {inr(p['tax'])} = "
                        f"**{inr(p['net'])} in pocket**.")
        else:
            st.info(f"You can't afford 1 share of {top['ticker']} with {inr(capital)}.")
        st.caption("Read: " + " · ".join(top["notes"]))
        with st.expander(f"Chart · {top['ticker']} vs SMA 50/200"):
            try:
                price_chart(load_one(top["ticker"], period, fresh))
            except Exception as e:  # noqa: BLE001
                st.caption(f"chart unavailable: {e}")

        st.caption(f"Last updated {time.strftime('%H:%M:%S', time.localtime(shown_ts))} IST · "
                   f"bigger + greener = stronger. Colour = score, size = conviction "
                   f"(score + historical edge). Hover any tile for detail.")

    heat_view()

    if interval_s:
        st.html(
            "<script>setTimeout(function(){ window.location.reload(); }, "
            f"{interval_s * 1000});</script>")


# =========================================================================== #
# 📊 Universe — full rank
# =========================================================================== #
with tab_univ:
    st.subheader(f"Rank the universe ({len(universe)} stocks) by today's signal")
    key = (universe, period, fresh)
    if state.univ_key != key:
        cached = None if fresh else cache_db.load_cached(
            universe_cache_key(universe, period), max_age=AUTO_S[auto] or 300)
        if cached is not None and cached["rows"]:
            state.univ = [{"ticker": r["ticker"], "price": r["price"],
                           "score": r["score"], "verdict": r["verdict"],
                           "atr": r.get("atr", 0), "notes": r.get("notes", [])}
                          for r in cached["rows"]]
        else:
            with st.spinner("Scoring…"):
                state.univ = scan_universe(universe, period, fresh)
        state.univ_key = key
    if state.univ:
        rows = sorted(state.univ, key=lambda r: r["score"], reverse=True)
        buys = sum(1 for r in rows if r["verdict"] == "BUY")
        watch = sum(1 for r in rows if r["verdict"] == "WATCH")
        avo = sum(1 for r in rows if r["verdict"] == "AVOID")
        st.markdown(f"{badge(f'{buys} BUY', 'badge-buy')} "
                    f"{badge(f'{watch} WATCH', 'badge-watch')} "
                    f"{badge(f'{avo} AVOID', 'badge-avoid')} "
                    f"{badge(str(len(rows)) + ' scanned', 'badge-muted')}",
                    unsafe_allow_html=True)
        df = pd.DataFrame([{"Ticker": r["ticker"], "Price": r["price"],
                            "Score": r["score"], "Verdict": r["verdict"]} for r in rows])
        st.dataframe(df, hide_index=True, height=560, column_config={
            "Score": st.column_config.ProgressColumn("Score", min_value=0, max_value=100,
                                                     format="%.1f")})
    else:
        st.info("No data fetched yet — see the Heatmap tab.")


# =========================================================================== #
# 🔍 Deep dive — one stock, full picture
# =========================================================================== #
with tab_dd:
    st.subheader("Deep dive on one stock — signal + trade plan + backtest")
    ticker = st.selectbox("Ticker", list(universe), key="dd_ticker")
    dk = (ticker, period, fresh)
    if state.dd_key != dk:
        try:
            df = load_one(ticker, period, fresh)
            sig = signals.score(df, ticker)
            bt = backtest.run(df, ticker, capital_per_trade=capital, style="delivery")
            state.dd = (ticker, sig, bt, indicators.enrich(df).tail(240))
            state.dd_key = dk
        except Exception as e:  # noqa: BLE001
            st.error(f"Could not load {ticker}: {e}")

    if state.dd is not None and state.dd_key == dk:
        _, sig, bt, enr = state.dd
        st.markdown(f'<div class="ticker-name">{sig.ticker}</div>'
                    f'<div style="margin:6px 0 10px">{verdict_badge(sig.verdict)}'
                    f'<span class="ticker-sub"> as of {sig.date}</span></div>',
                    unsafe_allow_html=True)
        c1, c2, c3 = st.columns(3)
        c1.metric("Price", inr(sig.price))
        c2.metric("Score", f"{sig.score}/100")
        c3.metric("ATR(14)", inr(sig.atr))
        st.progress(min(sig.score / 100, 1.0))

        if sig.verdict == "BUY" and sig.atr > 0:
            stop, target, risk, reward = trade_plan(sig.price, sig.atr)
            d1, d2, d3, d4 = st.columns(4)
            d1.metric("Entry ~", inr(sig.price))
            d2.metric("Stop", inr(stop), delta_color="inverse")
            d3.metric("Target", inr(target))
            d4.metric("R : R", f"{reward / risk:.2f} : 1" if risk > 0 else "—")
            p = pocket(sig.price, target, capital)
            if p:
                st.caption(f"If target hits ({p['qty']} sh): **{inr(p['net'])} in pocket** "
                           f"after charges {inr(p['charges'])} + tax/{p['bucket']} {inr(p['tax'])}.")

        col_l, col_r = st.columns([1, 1.3])
        with col_l:
            st.markdown("**Factor contributions**")
            comp = pd.DataFrame([{"Factor": k.title(), "Points": v, "Max": signals.WEIGHTS[k]}
                                 for k, v in sig.components.items()]).set_index("Factor")
            st.bar_chart(comp, height=230)
            st.markdown("**Read**")
            for n in sig.notes:
                st.caption(f"• {n}")
            for pen in sig.penalties:
                st.caption(f"• ⚠️ {pen}")
        with col_r:
            st.markdown("**Price vs SMA 50/200**")
            price_chart(enr, height=330)
            if bt.get("trades", 0):
                m1, m2 = st.columns(2)
                m1.metric("Win rate", f"{bt['win_rate_pct']}%")
                m2.metric("Net P&L (after tax)", inr(bt["net_pnl_after_tax"]))
                st.caption(f"{bt['trades']} trades · PF {bt['profit_factor'] or '∞'} · "
                           f"Sharpe {bt['sharpe']} · CAGR {bt['cagr_pct']}%")
                if bt["net_pnl_after_tax"] <= 0:
                    st.warning("This strategy loses money on this stock after costs + tax.")
            else:
                st.caption("Backtest: no trades triggered on this history.")


# =========================================================================== #
# 📝 Watchlist — add / remove stocks to scan
# =========================================================================== #
with tab_watch:
    st.subheader("Your watchlist")
    db_ok = watchlist_db.available()
    source = "Supabase Postgres DB" if db_ok else "`watchlist.txt` (no Supabase creds found)"
    st.caption(f"Stocks beyond the Nifty 50 that get scanned in the heatmap, universe and "
               f"deep dive. One NSE symbol per line — `.NS` optional, `#` comments allowed. "
               f"Source: **{source}**.")
    current = config.load_watchlist(None)
    text = st.text_area("Tickers (one per line)", value="\n".join(current),
                        height=210, key="watch_text")
    b1, b2, b3 = st.columns([1, 1, 2])
    with b1:
        if st.button("💾 Save", type="primary", key="save_watch"):
            tickers = parse_watchlist_text(text)
            if db_ok:
                try:
                    n = watchlist_db.save_tickers(tickers)
                    clear_data_cache()
                    st.toast(f"Saved {n} symbols to Supabase — refetching.")
                    st.rerun()
                except Exception as e:  # noqa: BLE001
                    st.error(f"Could not write to Supabase: {e}. Nothing was saved.")
            else:
                path = save_watchlist(tickers)
                clear_data_cache()
                st.toast(f"Saved {len(tickers)} symbols to {path} — refetching.")
                st.rerun()
    with b2:
        if st.button("↺ Reload from source", key="reload_watch"):
            st.session_state.pop("watch_text", None)
            st.rerun()
    with b3:
        st.caption(f"{len(current)} watchlist names currently scanned"
                   f"{'' if current else ' (none yet — add some above)'}.")

    deduped = [t for t in parse_watchlist_text(text) if t in config.NIFTY_50]
    if deduped:
        st.info("Duplicate of Nifty 50: " + ", ".join(deduped) +
                " — auto-removed from the universe (harmless).")
    if db_ok:
        st.caption("Supabase is configured — saves go to the `watchlist` table (created "
                   "automatically). `watchlist.txt` is the fallback if the DB is down.")
    else:
        st.caption("Saved to `watchlist.txt` in the project folder. Unknown/illiquid "
                   "symbols are skipped gracefully by the data fetcher.")


# =========================================================================== #
# ✅ Validate — the honest answer
# =========================================================================== #
with tab_val:
    st.subheader("Aggregate edge for a stock group — the honest answer")
    options = list(universe)
    pick_key = f"val_pick_{uni_mode}"
    if state.get("val_quick"):
        # A "Use for validation" click staged its selection: re-instantiate the
        # multiselect with the winners pre-selected (popping the key lets the
        # default apply again; widgets can't be modified after instantiation).
        default = state.val_quick
        st.session_state.pop(pick_key, None)
        state.val_quick = None
    else:
        default = options
    picked = st.multiselect(
        "Stocks to validate",
        options=options,
        default=default,
        key=pick_key,
        placeholder="Choose stocks — default is the whole universe",
        help="Default validates every stock in your universe. Narrow it down to "
            "a group (e.g. only BUY names, only your watchlist) to check that "
            "group's edge on its own.")
    if not picked:
        st.info("Pick at least one stock to validate.")
    else:
        picked_t = tuple(picked)
        vk = (picked_t, period, fresh, capital)
        val_key = universe_cache_key(picked_t, period)
        if fresh:
            if state.val_key != vk:
                with st.spinner(f"Backtesting {len(picked)} stocks ({period})..."):
                    v = validate_universe(picked_t, period, True, capital)
                cache_db.save_cached(validate_cache_key(val_key, capital), [v])
                state.val = v
                state.val_key = vk
        else:
            vc = cache_db.load_cached(validate_cache_key(val_key, capital),
                                      max_age=interval_s or 300)
            if vc is not None and vc["rows"]:
                state.val = vc["rows"][0]   # may be {} = completed run with no trades
                state.val_key = vk
            else:
                _spawn_background_refresh(val_key, picked_t, period, capital=capital)
                state.val = None
                state.val_key = None
        v = state.val
        if v is None:
            st.info("Aggregate validation runs in the background after the first load — it "
                    "appears here on the next refresh. Tick **Live mode** to force it now.")
        elif not v:
            st.info("No trades generated.")
        else:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Trades", v["trades"])
            m2.metric("Win rate", f"{v['win']:.1f}%")
            m3.metric("Profit factor", f"{v['pf']:.2f}")
            m4.metric("Expectancy/trade", inr(v["exp"]), "pre-tax")
            n1, n2, n3 = st.columns(3)
            n1.metric("Profitable stocks", f"{v['profitable']}/{v['n_stocks']}")
            n2.metric("Total net (after tax)", inr(v["after_tax"]))
            n3.metric("Tax paid (FY netted)", inr(v["tax"]))
            st.caption(f"Full Indian cost + tax stack applied. Charges {inr(v['charges'])} · "
                       f"avg win {inr(v['avg_win'])} · avg loss {inr(v['avg_loss'])}")
            if v["exp"] > 0 and v["pf"] > 1.2:
                st.success("Positive edge after costs+tax — still validate out-of-sample.")
            else:
                st.error("**No reliable edge.** Expectancy/PF say it does NOT make money after "
                         "costs+tax — the common, honest result. Win-rate alone is misleading.")

            # Per-stock breakdown: the profitable group, ranked high -> low by
            # net profit after tax (each stock is its own FY tax book).
            brk = v.get("breakdown")
            if brk is None:
                st.caption("Per-stock ranking appears once this group is recomputed "
                           "(older cached results predate it).")
            elif brk:
                winners = [b for b in brk if b["net_pnl_after_tax"] > 0]
                win_tickers = [b["ticker"] for b in winners]
                h1, h2 = st.columns([3, 1])
                with h1:
                    st.markdown(f"### ✅ Stocks with positive backtested profit "
                                f"({len(winners)} of {len(brk)})")
                with h2:
                    st.write("")
                    if winners and st.button("Use for validation", key="use_winners"):
                        state.val_quick = win_tickers
                        state.val_key = None
                        st.rerun()
                st.caption("Ranked by net P&L after costs + tax (per-stock book — each name "
                           "nets its own FY taxes).")
                if winners:
                    wdf = pd.DataFrame([{
                        "Ticker": b["ticker"],
                        "Net after tax": inr(b["net_pnl_after_tax"]),
                        "Trades": b["trades"],
                        "Win %": f'{b["win_rate_pct"]:.1f}',
                        "PF": f'{b["profit_factor"]:.2f}' if b["profit_factor"] else "∞",
                        "Exp/trade": f'{b["expectancy_pct"]:.2f}%',
                        "Sharpe": f'{b["sharpe"]:.2f}',
                    } for b in winners])
                    st.dataframe(wdf, hide_index=True,
                                 height=min(320, 40 + 35 * len(winners)),
                                 column_config={"Ticker": st.column_config.TextColumn(width="medium")})
                else:
                    st.info("No stock in this group is net-profitable after costs + tax — "
                            "the honest, common result.")

                with st.expander("Full per-stock ranking (all names, high → low)"):
                    rdf = pd.DataFrame([{
                        "Ticker": b["ticker"],
                        "Net after tax": inr(b["net_pnl_after_tax"]),
                        "Trades": b["trades"],
                        "Win %": f'{b["win_rate_pct"]:.1f}',
                        "PF": f'{b["profit_factor"]:.2f}' if b["profit_factor"] else "∞",
                        "Exp/trade": f'{b["expectancy_pct"]:.2f}%',
                        "Sharpe": f'{b["sharpe"]:.2f}',
                    } for b in brk])
                    st.dataframe(rdf, hide_index=True,
                                 height=min(420, 40 + 35 * len(brk)),
                                 column_config={"Ticker": st.column_config.TextColumn(width="medium")})


# =========================================================================== #
# ℹ️ About
# =========================================================================== #
with tab_about:
    st.subheader("What this is — and what it is not")
    st.markdown("""
**kratos** is a rules-based (no-ML) scorer + backtester for Nifty 50 swing trades, with the
**full Indian cost + tax stack** (STT, stamp, exchange, SEBI, GST, DP, STCG/LTCG) applied so
the P&L shown is what actually reaches your account.

**It is honest by design.** It reports *expectancy* (after costs + tax), not just win-rate.
A 60% win-rate strategy with negative expectancy is a loser, and this makes that visible.

#### Verified findings (treat as the headline)
- Across the Nifty 50, the default strategy shows a **negative edge after costs+tax** (profit
  factor < 1). Beating an efficient, liquid large-cap index with public signals is genuinely hard.
- Tuning the ATR stop/target helps in-sample but **no setting is positive out-of-sample**
  (`sweep.py`). The single name with a backtested edge is concentrated in a few trades and is
  fragile to its entry condition.

#### Use it to *learn*, not to bet
This is a research and learning tool. **It is not investment advice**, it does not place trades,
and you should not risk capital on these signals without your own out-of-sample validation and
professional advice. Data is delayed/auto-adjusted (Yahoo Finance); verify live prices with your
broker before any order.
    """)
    st.caption("Tax rates: FY2025-26 (post Budget 2024). Edit everything in config.py.")

st.markdown('<div class="foot">kratos · research tool · not investment advice · '
            'data: Yahoo Finance (auto-adjusted, delayed)</div>', unsafe_allow_html=True)
