import numpy as np
import pandas as pd
import pytest

from src.bunching import bh_fdr, buyer_bunching
from src.overpay import chain_overpayments, duplicate_payments
from src.queue import build_queue, price
from src.splits import find_split_clusters

T = 30_000


def awards(buyer, amounts, supplier="S1", cpv="45", start="2026-04-01", step_days=0):
    n = len(amounts)
    return pd.DataFrame({
        "id": [f"{buyer}-{supplier}-{i}-{start}" for i in range(n)], "buyer_afm": buyer, "supplier_afm": supplier,
        "cpv_div": cpv, "amount_net": amounts,
        "issued_at": pd.to_datetime(start) + pd.to_timedelta(np.arange(n) * step_days, unit="D"),
    })


def test_bh_fdr_is_monotone_and_bounded():
    q = bh_fdr(np.array([0.001, 0.01, 0.04, 0.5, 0.9]))
    assert (q >= 0).all() and (q <= 1).all()
    assert q[0] <= q[1] <= q[2] <= q[3] <= q[4]


def test_bunching_flags_extreme_buyer_but_not_typical_ones():
    rng = np.random.default_rng(0)
    frames = []
    for i in range(60):  # typical buyers: about a third of range awards land in the near band
        a = np.where(rng.random(60) < 0.33, rng.uniform(27_100, 30_000, 60), rng.uniform(15_100, 27_000, 60))
        frames.append(awards(f"B{i}", a.round(0)))
    frames.append(awards("BAD", rng.uniform(29_000, 30_000, 120).round(0)))  # all just under
    res = buyer_bunching(pd.concat(frames, ignore_index=True), T).set_index("buyer_afm")
    assert res.loc["BAD", "q_value"] < 0.01
    assert (res.drop("BAD")["q_value"] < 0.05).mean() < 0.15


def test_split_cluster_found_and_big_single_award_ignored():
    split = awards("B1", [18_000, 17_000], supplier="S9", start="2026-05-01", step_days=2)
    single = awards("B1", [29_000], supplier="S8", start="2026-05-01")
    c = find_split_clusters(pd.concat([split, single]), T)
    assert len(c) == 1 and c.iloc[0]["n_acts"] == 2 and c.iloc[0]["total_net"] == 35_000


def test_split_cluster_requires_time_window():
    far = awards("B1", [18_000, 17_000], supplier="S9", start="2026-01-01", step_days=90)
    assert len(find_split_clusters(far, T, window_days=30)) == 0


def _acts(rows):
    df = pd.DataFrame(rows, columns=["id", "kind", "buyer_afm", "supplier_afm", "amount_net", "amount_gross", "issued_at"])
    df["cancelled"] = 0
    df["superseded"] = 0
    df["cpv_div"] = "45"
    df["issued_at"] = pd.to_datetime(df["issued_at"])
    return df


def test_chain_double_payment_detected_and_underpayment_ignored():
    acts = _acts([
        ("c1", "contract", "B", "S", 10_000, 12_400, "2026-03-01"),
        ("p1", "payment", "B", "S", 12_400, None, "2026-04-01"),
        ("p2", "payment", "B", "S", 12_400, None, "2026-05-01"),
        ("c2", "contract", "B", "S", 10_000, 12_400, "2026-03-01"),
        ("p3", "payment", "B", "S", 5_000, None, "2026-04-01"),
    ])
    chains = pd.DataFrame({"chain_id": ["X", "X", "X", "Y", "Y"], "act_id": ["c1", "p1", "p2", "c2", "p3"],
                           "role": ["contract", "payment", "payment", "contract", "payment"], "confidence": 1.0})
    out = chain_overpayments(acts, chains)
    assert list(out["chain_id"]) == ["X"] and bool(out.iloc[0]["double_pay"])
    assert out.iloc[0]["ratio"] == pytest.approx(2.0)


def test_low_confidence_links_are_ignored():
    acts = _acts([("c1", "contract", "B", "S", 100, 124, "2026-03-01"), ("p1", "payment", "B", "S", 999, None, "2026-04-01")])
    chains = pd.DataFrame({"chain_id": ["X", "X"], "act_id": ["c1", "p1"], "role": ["contract", "payment"], "confidence": [1.0, 0.6]})
    assert chain_overpayments(acts, chains).empty


def test_duplicate_payments_need_same_title():
    acts = _acts([(f"p{i}", "payment", "B", "S", 5_000, None, "2026-04-01") for i in range(3)])
    same = pd.Series({"p0": "Payment of invoice 123 to supplier", "p1": "Payment of invoice 123 to supplier",
                      "p2": "Payment of invoice 124 to supplier"})
    d = duplicate_payments(acts, same)
    assert len(d) == 1 and d.iloc[0]["copies"] == 2 and d.iloc[0]["excess"] == 5_000


def test_queue_has_no_tax_ids_and_pricing_orders_by_value():
    over = pd.DataFrame({"chain_id": ["X", "Y"], "buyer_afm": ["111111111", "222222222"], "supplier_afm": ["333333333", "444444444"],
                         "cpv_div": ["45", "45"], "excess": [200_000.0, 2_000.0], "ratio": [2.0, 1.2], "n_payments": [2, 1],
                         "double_pay": [True, False]})
    empty_b = pd.DataFrame(columns=["buyer_afm", "q_value", "excess", "near_amount", "near", "threshold", "n", "expected"])
    empty_s = pd.DataFrame(columns=["buyer_afm", "supplier_afm", "cpv_div", "total_net", "n_acts", "span_days"])
    empty_d = pd.DataFrame(columns=["buyer_afm", "supplier_afm", "cpv_div", "excess", "copies", "amount_net"])
    q = build_queue(empty_b, empty_s, over, empty_d)
    flat = q.astype(str).apply(lambda col: col.str.contains("111111111|333333333")).any().any()
    assert not flat
    ranked = price(q, 300, 0.5, {"overpay": 0.25})
    assert ranked.iloc[0]["exposure"] == 200_000.0
    assert ranked.iloc[-1]["expected_value"] < 0  # a EUR 2,000 lead does not pay for its review


def test_absurd_ratio_is_flagged_implausible():
    acts = _acts([("c1", "contract", "B", "S", 100, 124, "2026-03-01"), ("p1", "payment", "B", "S", 50_000, None, "2026-04-01")])
    chains = pd.DataFrame({"chain_id": ["X", "X"], "act_id": ["c1", "p1"], "role": ["contract", "payment"], "confidence": 1.0})
    out = chain_overpayments(acts, chains)
    assert bool(out.iloc[0]["implausible"])
