"""Buyer-level excess-mass test just under a legal threshold.

Bunching under a direct-award limit is normal everywhere (the limit creates it), so the
question is never "is there bunching" but "does this buyer bunch more than its peers".

Design
- Range: awards with net amount in (low*T, T]  (default 0.5T..T), the zone where a buyer
  could choose to stay under the limit.
- Near band: (near*T, T]  (default 0.9T..T, inclusive of T because the limit is "up to T").
- Peer baseline: the share of range awards that land in the near band, per CPV division,
  computed leave-this-buyer-out so a big buyer cannot define its own norm.
- Test: one-sided normal approximation to the sum of Bernoulli trials with those peer
  probabilities, then an empirical-null correction for buyer heterogeneity; Benjamini-Hochberg FDR across all buyers with enough range awards.
"""
import numpy as np
import pandas as pd
from scipy.stats import norm


def bh_fdr(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (q-values)."""
    p = np.asarray(p, dtype=float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order] * n / (np.arange(n) + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.clip(q, 0, 1)
    return out


def buyer_bunching(d: pd.DataFrame, T: float, low: float = 0.5, near: float = 0.9,
                   min_range: int = 30) -> pd.DataFrame:
    """Return one row per buyer with enough awards in the range, with excess and q-value."""
    r = d[(d["amount_net"] > low * T) & (d["amount_net"] <= T)].copy()
    r["is_near"] = (r["amount_net"] > near * T).astype(int)
    r["cpv_div"] = r["cpv_div"].fillna("NA")

    div = r.groupby("cpv_div")["is_near"].agg(near_n="sum", n="size")
    bd = r.groupby(["buyer_afm", "cpv_div"])["is_near"].agg(b_near="sum", b_n="size").reset_index()
    bd = bd.join(div, on="cpv_div")
    # leave-this-buyer-out peer probability per CPV division
    peer_n = (bd["n"] - bd["b_n"]).clip(lower=0)
    peer_near = (bd["near_n"] - bd["b_near"]).clip(lower=0)
    global_p = r["is_near"].mean()
    bd["p"] = np.where(peer_n >= 20, peer_near / peer_n.replace(0, np.nan), global_p)
    bd["p"] = bd["p"].fillna(global_p)
    bd["exp"] = bd["b_n"] * bd["p"]
    bd["var"] = bd["b_n"] * bd["p"] * (1 - bd["p"])

    g = bd.groupby("buyer_afm").agg(n=("b_n", "sum"), near=("b_near", "sum"),
                                     expected=("exp", "sum"), var=("var", "sum"))
    g = g[g["n"] >= min_range].copy()
    g["excess"] = g["near"] - g["expected"]
    g["z"] = (g["near"] - 0.5 - g["expected"]) / np.sqrt(g["var"].clip(lower=1e-9))
    g["z_raw"] = g["z"]
    # Empirical null (Efron): buyers differ for legitimate reasons, so raw z-scores are
    # over-dispersed. Re-centre and re-scale by the bulk of buyers (median and MAD), floor the
    # spread at 1 so the correction can only make the test stricter, never looser.
    centre = g["z_raw"].median()
    spread = max(1.0, 1.4826 * (g["z_raw"] - centre).abs().median())
    g["z"] = (g["z_raw"] - centre) / spread
    g["p_value"] = norm.sf(g["z"])
    g["q_value"] = bh_fdr(g["p_value"].values)
    amt = r[r["is_near"] == 1].groupby("buyer_afm")["amount_net"].sum().rename("near_amount")
    g = g.join(amt)
    g["threshold"] = T
    return g.reset_index().sort_values("q_value")
