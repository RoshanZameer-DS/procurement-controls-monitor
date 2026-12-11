"""Payment-side tests: overpayment against a contract, and duplicate payments.

VAT: payments are published gross in most cases, so they are compared with the contract's GROSS
value (the median paid/contract-gross ratio of linked chains is exactly 1.00, which confirms it).
Only high-confidence chain links are used (confidence >= 0.9). Under-payment is not flagged:
the snapshot is seven months long, so unfinished contracts are normal.
"""
import numpy as np
import pandas as pd

IMPLAUSIBLE_RATIO = 10.0


def chain_overpayments(acts: pd.DataFrame, chains: pd.DataFrame, min_conf: float = 0.9,
                       tol: float = 0.05) -> pd.DataFrame:
    c = chains[chains["confidence"] >= min_conf]
    cols = ["id", "amount_net", "amount_gross", "cancelled", "superseded", "buyer_afm", "supplier_afm", "issued_at", "cpv_div"]
    m = c.merge(acts[cols], left_on="act_id", right_on="id")
    m = m[(m["cancelled"] == 0) & (m["superseded"] == 0)]
    con = m[m["role"] == "contract"].copy()
    con["value"] = con["amount_gross"].fillna(con["amount_net"])
    pay = m[m["role"] == "payment"]
    cs = con.groupby("chain_id").agg(contract_gross=("value", "sum"), n_contracts=("id", "size"),
                                      buyer_afm=("buyer_afm", "first"), supplier_afm=("supplier_afm", "first"),
                                      cpv_div=("cpv_div", "first"), first_pay_ref=("issued_at", "min"))
    ps = pay.groupby("chain_id").agg(paid=("amount_net", "sum"), n_payments=("id", "size"),
                                      n_distinct_amounts=("amount_net", "nunique"),
                                      pay_ids=("id", lambda s: ";".join(s)))
    j = cs.join(ps, how="inner")
    j = j[j["contract_gross"] > 0].copy()
    j["ratio"] = j["paid"] / j["contract_gross"]
    j["excess"] = j["paid"] - j["contract_gross"]
    j["double_pay"] = (j["n_payments"] == 2) & (j["n_distinct_amounts"] == 1) & j["ratio"].between(1.9, 2.1)
    out = j[j["ratio"] > 1 + tol].reset_index()
    # A payment more than 10x the contract is far more likely a typo in the source amount than an
    # overpayment; these are kept in the output (flagged) but kept out of the review queue.
    out["implausible"] = out["ratio"] > IMPLAUSIBLE_RATIO
    return out


def duplicate_payments(acts: pd.DataFrame, titles: pd.Series, min_amount: float = 1000.0) -> pd.DataFrame:
    """Same buyer, supplier, net amount, issue day AND identical title, two or more payment acts.

    Requiring the title cuts the leads by about three quarters: without it most groups are
    different invoices that merely share an amount. `titles` is indexed by act id.
    """
    p = acts[(acts["kind"] == "payment") & (acts["cancelled"] == 0) & (acts["superseded"] == 0)
             & acts["supplier_afm"].notna() & acts["buyer_afm"].notna()
             & acts["amount_net"].between(min_amount, 50_000_000)].copy()
    p["title"] = p["id"].map(titles)
    p = p[p["title"].notna() & (p["title"].str.len() >= 10)]
    key = ["buyer_afm", "supplier_afm", "amount_net", "issued_at", "title"]
    g = p.groupby(key).agg(copies=("id", "size"), act_ids=("id", lambda s: ";".join(s)),
                           cpv_div=("cpv_div", "first")).reset_index().drop(columns="title")
    g = g[g["copies"] >= 2].copy()
    g["excess"] = g["amount_net"] * (g["copies"] - 1)
    return g
