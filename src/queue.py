"""Turn the four tests into one review queue with an explicit price.

Every lead gets an `exposure` (euros that would be at stake if the lead is a real problem) and
a break-even hit rate = review_cost / (exposure * recovery_share). The break-even needs no
assumed probabilities: it says how often a lead like this must turn out real for a review to pay.
The expected-value view adds assumed hit rates per lead type; those are inputs, not findings.
"""
import hashlib
import secrets
from pathlib import Path

import numpy as np
import pandas as pd

SALT_FILE = Path(__file__).resolve().parents[1] / "data" / "interim" / "salt.txt"

LEAD_TYPES = {
    "bunching": "Buyer bunches awards just under a legal limit more than its peers",
    "split": "Same supplier, several sub-limit awards in days that together exceed the limit",
    "overpay": "Payments on a contract exceed the contract's value",
    "duplicate": "Identical payments (buyer, supplier, amount, day) more than once",
}

# Assumptions, shown and adjustable in the app. Not estimated from data.
DEFAULT_REVIEW_COST = 300.0      # EUR per lead, about a day of a junior reviewer
DEFAULT_RECOVERY_SHARE = 0.5     # share of exposure recoverable if the lead is real
DEFAULT_HIT_RATE = {"bunching": 0.10, "split": 0.05, "overpay": 0.25, "duplicate": 0.10}
EXPOSURE_CAP = 1_000_000.0       # EUR, caps single-lead exposure: source typos exist


def _salt() -> str:
    SALT_FILE.parent.mkdir(parents=True, exist_ok=True)
    if not SALT_FILE.exists():
        SALT_FILE.write_text(secrets.token_hex(16))
    return SALT_FILE.read_text().strip()


def anon(series: pd.Series, prefix: str) -> pd.Series:
    """Salted one-way label. The salt stays on this machine (git-ignored), so the public
    outputs cannot be turned back into tax IDs."""
    salt = _salt()
    def h(x):
        if pd.isna(x):
            return None
        return prefix + "-" + hashlib.sha256((salt + str(x)).encode()).hexdigest()[:6].upper()
    return series.map(h)


def build_queue(bunch: pd.DataFrame, splits: pd.DataFrame, over: pd.DataFrame,
                dups: pd.DataFrame) -> pd.DataFrame:
    parts = []
    b = bunch[bunch["q_value"] < 0.05].copy()
    if len(b):
        b["exposure"] = b["excess"].clip(lower=0) * (b["near_amount"] / b["near"].clip(lower=1))
        b["detail"] = ("threshold " + b["threshold"].astype(int).astype(str) + ": " + b["near"].astype(int).astype(str)
                       + " of " + b["n"].astype(int).astype(str) + " awards just under, "
                       + b["expected"].round(1).astype(str) + " expected, q=" + b["q_value"].round(4).astype(str))
        parts.append(pd.DataFrame({"type": "bunching", "buyer": anon(b["buyer_afm"], "B"), "supplier": None,
                                   "cpv_div": None, "exposure": b["exposure"], "detail": b["detail"]}))
    if len(splits):
        s = splits
        parts.append(pd.DataFrame({"type": "split", "buyer": anon(s["buyer_afm"], "B"),
                                   "supplier": anon(s["supplier_afm"], "S"), "cpv_div": s["cpv_div"],
                                   "exposure": s["total_net"],
                                   "detail": s["n_acts"].astype(str) + " awards in " + s["span_days"].astype(int).astype(str)
                                   + " days, total EUR " + s["total_net"].round(0).astype(int).astype(str)}))
    if len(over):
        o = over
        parts.append(pd.DataFrame({"type": "overpay", "buyer": anon(o["buyer_afm"], "B"),
                                   "supplier": anon(o["supplier_afm"], "S"), "cpv_div": o["cpv_div"],
                                   "exposure": o["excess"],
                                   "detail": "paid " + o["ratio"].round(2).astype(str) + "x contract value in "
                                   + o["n_payments"].astype(str) + " payments"
                                   + np.where(o["double_pay"], " (two equal payments, about 2x)", "")}))
    if len(dups):
        d = dups
        parts.append(pd.DataFrame({"type": "duplicate", "buyer": anon(d["buyer_afm"], "B"),
                                   "supplier": anon(d["supplier_afm"], "S"), "cpv_div": d["cpv_div"],
                                   "exposure": d["excess"],
                                   "detail": d["copies"].astype(str) + " identical payments of EUR "
                                   + d["amount_net"].round(0).astype(int).astype(str) + " on one day"}))
    q = pd.concat(parts, ignore_index=True)
    q["exposure_capped"] = q["exposure"].clip(upper=EXPOSURE_CAP)
    q["breakeven_hit_rate"] = DEFAULT_REVIEW_COST / (q["exposure_capped"] * DEFAULT_RECOVERY_SHARE)
    q["lead_id"] = ["L" + str(i + 1).zfill(5) for i in range(len(q))]
    return q


def price(q: pd.DataFrame, review_cost: float, recovery_share: float, hit_rate: dict) -> pd.DataFrame:
    """Expected net value per lead under the given assumptions, best first."""
    x = q.copy()
    x["hit_rate"] = x["type"].map(hit_rate)
    x["expected_value"] = x["hit_rate"] * recovery_share * x["exposure_capped"] - review_cost
    x["breakeven_hit_rate"] = review_cost / (x["exposure_capped"] * recovery_share)
    return x.sort_values("expected_value", ascending=False)
