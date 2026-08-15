"""
Indian capital-gains tax on equity profits. Bucket depends on holding period and
trading style. This turns a gross profit into the after-tax number that actually
stays in your pocket -- the only number that matters for "remaining in good shape".

Rules (FY2025-26, post Budget 2024, unchanged in 2025/2026 budgets):
  - Intraday      : speculative business income -> taxed at your slab (assume 30%)
  - STCG (<=1yr)  : 20% flat (Section 111A, listed equity with STT paid)
  - LTCG (>1yr)   : 12.5% on gains above Rs 1.25 lakh/year (Section 112A)

NOTE: losses, set-offs, and carry-forward are real and valuable but
person-specific; this models the tax on a single profitable trade. The LTCG
exemption is applied per-trade here as a simplification -- in reality it's a
single annual bucket, so treat the LTCG figure as a conservative upper bound.
"""

from __future__ import annotations

from . import config


def classify(holding_days: int, style: str = "delivery") -> str:
    if style == "intraday":
        return "intraday"
    return "ltcg" if holding_days > config.TAX["ltcg_holding_days"] else "stcg"


def tax_on_gain(
    gross_gain: float, holding_days: int, style: str = "delivery"
) -> tuple[float, str]:
    """
    Return (tax_amount, bucket) for a single trade's gross gain (already net of
    transaction charges). No tax on losses (returns 0).
    """
    if gross_gain <= 0:
        return 0.0, classify(holding_days, style)

    bucket = classify(holding_days, style)
    t = config.TAX
    if bucket == "intraday":
        return gross_gain * t["intraday_slab_pct"], bucket
    if bucket == "stcg":
        return gross_gain * t["stcg_pct"], bucket
    # ltcg
    taxable = max(0.0, gross_gain - t["ltcg_exemption"])
    return taxable * t["ltcg_pct"], bucket


def after_tax(
    gross_gain: float, holding_days: int, style: str = "delivery"
) -> float:
    tax, _ = tax_on_gain(gross_gain, holding_days, style)
    return gross_gain - tax


def financial_year(date) -> int:
    """
    Indian financial year (1 Apr - 31 Mar). Returns the STARTING calendar year:
    2025-06-10 -> 2025, but 2026-02-10 -> 2025 (still FY2025-26). Accepts a date,
    datetime, or ISO 'YYYY-MM-DD' string.
    """
    import datetime as _dt
    if isinstance(date, str):
        date = _dt.date.fromisoformat(date[:10])
    return date.year if date.month >= 4 else date.year - 1


def tax_on_realized(records):
    """
    Correct capital-gains tax on a SET of realized trades, WITH loss set-off.

    The single-trade `tax_on_gain` taxes each winner in isolation, which fabricates
    tax on a net-losing book (a 70%-losing strategy would pay 20% on its few winners
    while its many losers go unrecognized). Real Indian law nets gains and losses
    *within the financial year and within each bucket* before taxing (Sec 70/71):
    short-term losses offset short-term gains, long-term losses offset long-term
    gains, and the LTCG Rs1.25L exemption is a single ANNUAL bucket (not per trade).

    `records` is an iterable of (net_pnl, exit_date, bucket) where net_pnl is already
    net of transaction charges and bucket is one of 'stcg' / 'ltcg' / 'intraday'
    (as produced by classify()). Returns (total_tax, per_record_tax): per_record_tax
    is a list aligned to `records`, with each (FY, bucket) group's tax allocated
    pro-rata across that group's winning trades (losers and net-loss groups get 0),
    so sum(per_record_tax) == total_tax.
    """
    from collections import defaultdict

    records = list(records)
    nets = [r[0] for r in records]
    groups: dict = defaultdict(list)            # (fy, bucket) -> [record indices]
    for idx, (net_pnl, exit_date, bucket) in enumerate(records):
        groups[(financial_year(exit_date), bucket)].append(idx)

    t = config.TAX
    per = [0.0] * len(records)
    total = 0.0
    for (fy, bucket), idxs in groups.items():
        group_net = sum(nets[i] for i in idxs)
        if group_net <= 0:                      # net-loss bucket owes no tax
            continue
        if bucket == "intraday":
            gtax = group_net * t["intraday_slab_pct"]
        elif bucket == "stcg":
            gtax = group_net * t["stcg_pct"]
        else:                                   # ltcg: annual exemption, once per FY
            gtax = max(0.0, group_net - t["ltcg_exemption"]) * t["ltcg_pct"]
        total += gtax
        winners = [i for i in idxs if nets[i] > 0]
        wsum = sum(nets[i] for i in winners)
        for i in winners:                       # allocate group tax to its winners
            per[i] = gtax * (nets[i] / wsum) if wsum > 0 else 0.0
    return total, per
