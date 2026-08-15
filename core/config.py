"""
Central configuration: the stock universe, the Indian cost stack, and tax rules.

Every number here is a knob. Brokers and the government change these often, so
they live in ONE place. If a charge looks wrong, fix it here and the whole
system (signals, backtest, P&L) updates.

Sources (verified June 2026):
  - Capital gains (Budget 2024, unchanged in 2025/2026): STCG 20%, LTCG 12.5%
  - STT delivery: 0.1% buy + 0.1% sell
  - Stamp duty: 0.015% buy only
  - NSE txn charge (equity delivery): ~0.00322%
  - SEBI charge: Rs 10 per crore
  - GST: 18% on (brokerage + txn charge + SEBI charge)
"""
import os


# --------------------------------------------------------------------------
# Universe: Nifty 50 (yfinance needs the ".NS" suffix for NSE symbols)
# --------------------------------------------------------------------------
NIFTY_50 = [
    "RELIANCE", "TCS", "HDFCBANK", "ICICIBANK", "INFY", "HINDUNILVR",
    "ITC", "SBIN", "BHARTIARTL", "KOTAKBANK", "LT", "AXISBANK",
    "BAJFINANCE", "ASIANPAINT", "MARUTI", "HCLTECH", "SUNPHARMA",
    "TITAN", "ULTRACEMCO", "WIPRO", "NESTLEIND", "ONGC", "NTPC",
    "POWERGRID", "M&M", "TATAMOTORS", "TATASTEEL", "ADANIENT",
    "ADANIPORTS", "COALINDIA", "JSWSTEEL", "GRASIM", "HINDALCO",
    "BAJAJFINSV", "TECHM", "DRREDDY", "CIPLA", "BRITANNIA",
    "EICHERMOT", "HEROMOTOCO", "DIVISLAB", "INDUSINDBK", "BPCL",
    "APOLLOHOSP", "BAJAJ-AUTO", "TATACONSUM", "HDFCLIFE", "SBILIFE",
    "LTIM", "SHRIRAMFIN",
]


def to_yf_symbol(ticker: str) -> str:
    """Normalize a user ticker to a yfinance NSE symbol (RELIANCE -> RELIANCE.NS)."""
    t = ticker.strip().upper()
    return t if t.endswith(".NS") else f"{t}.NS"


# A watchlist.txt in the data dir (if present) is auto-merged into the universe.
# When Supabase credentials are configured, the DB watchlist table is preferred.
DEFAULT_WATCHLIST = "data/watchlist.txt"


def _supabase_available() -> bool:
    try:
        from . import watchlist_db
        return watchlist_db.available()
    except Exception:  # noqa: BLE001 - missing dependency or import error
        return False


def load_watchlist(path: str | None = None, use_db: bool | None = None) -> list[str]:
    """
    Read tickers to watch. With Supabase credentials configured, reads the
    `watchlist` table from the DB (file is the fallback). Otherwise reads a
    plain-text file: one symbol per line, anything after a '#' ignored.
    Returns [] if nothing is configured / file missing.
    """
    if use_db is None:
        use_db = _supabase_available()
    if use_db:
        try:
            from . import watchlist_db
            return watchlist_db.load_tickers()
        except Exception as e:  # noqa: BLE001 - DB down; degrade to the file
            print(f"  ! supabase unavailable, falling back to file: {e}")
    if not path:
        path = DEFAULT_WATCHLIST
    if not os.path.exists(path):
        return []
    out: list[str] = []
    with open(path) as f:
        for line in f:
            line = line.split("#", 1)[0].strip().upper()
            if not line:
                continue
            if line.endswith(".NS"):
                line = line[:-3]
            out.append(line)
    return out


def build_universe(watchlist_path: str | None = None,
                   only_watchlist: bool = False) -> list[str]:
    """
    Compose the universe to scan: Nifty 50 plus any watchlist tickers (deduped,
    order preserved). The watchlist comes from Supabase when credentials are set,
    else from ./watchlist.txt (or watchlist_path). With only_watchlist=True,
    use ONLY the watchlist.
    """
    extra = load_watchlist(watchlist_path)
    base = [] if only_watchlist else list(NIFTY_50)
    seen: set[str] = set()
    universe: list[str] = []
    for t in base + extra:
        if t not in seen:
            seen.add(t)
            universe.append(t)
    return universe


# --------------------------------------------------------------------------
# Cost stack for EQUITY DELIVERY at a discount broker (Zerodha-style).
# All rates are fractions of turnover unless noted as flat (rupees).
# --------------------------------------------------------------------------
COSTS = {
    "brokerage_pct": 0.0,          # discount brokers: 0 for delivery
    "brokerage_cap": 20.0,         # rupee cap per executed order (if pct > 0)
    "stt_buy_pct": 0.001,          # 0.1% on buy
    "stt_sell_pct": 0.001,         # 0.1% on sell
    "stamp_duty_buy_pct": 0.00015, # 0.015% on buy only
    "exchange_txn_pct": 0.0000322, # NSE equity delivery ~0.00322%
    "sebi_pct": 0.000001,          # Rs 10 per crore = 0.0001%
    "gst_pct": 0.18,               # on (brokerage + exchange txn + sebi)
    "dp_charge_sell": 15.93,       # flat per scrip on sell (Rs 13.5 + 18% GST)
}

# Intraday cost overrides (used only when style == "intraday")
COSTS_INTRADAY = {
    **COSTS,
    "stt_buy_pct": 0.0,            # intraday STT is sell-side only
    "stt_sell_pct": 0.00025,       # 0.025% on sell
    "stamp_duty_buy_pct": 0.00003, # 0.003% buy
    "dp_charge_sell": 0.0,         # no delivery, no DP charge
}

# --------------------------------------------------------------------------
# Tax rules. Holding period decides the bucket.
# --------------------------------------------------------------------------
TAX = {
    "stcg_pct": 0.20,              # short-term (<= 1yr) listed equity, STT paid
    "ltcg_pct": 0.125,            # long-term (> 1yr)
    "ltcg_exemption": 125000.0,   # Rs 1.25 lakh annual LTCG exemption
    "ltcg_holding_days": 365,     # > 365 days => long term
    "intraday_slab_pct": 0.30,    # speculative business income; assume top slab
}

# --------------------------------------------------------------------------
# Strategy defaults (swing-first, positional-capable)
# --------------------------------------------------------------------------
STRATEGY = {
    "atr_stop_mult": 2.0,         # initial stop = entry - 2*ATR
    "atr_target_mult": 3.0,       # target = entry + 3*ATR (1.5 reward:risk)
    "max_holding_days": 30,       # time-stop for swing trades
    "min_score_to_buy": 60,       # 0-100 composite score threshold
}

CACHE_DIR = ".cache"
