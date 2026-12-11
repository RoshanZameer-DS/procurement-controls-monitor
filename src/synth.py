"""Validation by injection: the dataset has no fraud labels, so the only honest check is to plant
known anomalies in a copy of the real data and see whether the tests recover them.

This tests the machinery (power and false-alarm rate of the bunching test), not real-world fraud
detection: planted anomalies are what we told the test to look for.
"""
import numpy as np
import pandas as pd

from .bunching import buyer_bunching


def inject_bunching(d: pd.DataFrame, T: float, buyers: list, strength: float, rng) -> pd.DataFrame:
    """For each chosen buyer, move a `strength` share of its awards in (0.5T, 0.9T] up to just under T."""
    x = d.copy()
    for b in buyers:
        m = (x["buyer_afm"] == b) & (x["amount_net"] > 0.5 * T) & (x["amount_net"] <= 0.9 * T)
        idx = x.index[m]
        k = int(round(strength * len(idx)))
        if k:
            pick = rng.choice(idx, size=k, replace=False)
            x.loc[pick, "amount_net"] = rng.uniform(0.93 * T, T, size=k).round(0)
    return x


def power_study(d: pd.DataFrame, T: float = 30_000, strengths=(0.1, 0.2, 0.4, 0.6), n_buyers: int = 15,
                reps: int = 20, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    base = buyer_bunching(d, T)
    eligible = base.loc[base["n"] >= 30, "buyer_afm"].tolist()
    base_fp = (base["q_value"] < 0.05).mean()
    rows = []
    for s in strengths:
        hits, fps = [], []
        for r in range(reps):
            chosen = list(rng.choice(eligible, size=n_buyers, replace=False))
            res = buyer_bunching(inject_bunching(d, T, chosen, s, rng), T)
            flagged = set(res.loc[res["q_value"] < 0.05, "buyer_afm"])
            others = res[~res["buyer_afm"].isin(chosen)]
            hits.append(np.mean([b in flagged for b in chosen]))
            fps.append((others["q_value"] < 0.05).mean())
        rows.append({"injected_strength": s, "recall": float(np.mean(hits)), "false_flag_rate_other_buyers": float(np.mean(fps)),
                     "baseline_flag_rate_untouched_data": float(base_fp)})
    return pd.DataFrame(rows)


def power_by_size(d: pd.DataFrame, T: float = 30_000, strengths=(0.6, 1.0), reps: int = 8,
                  n_buyers: int = 20, seed: int = 3) -> pd.DataFrame:
    """Recall of the bunching test by buyer size (number of awards in the 0.5T..T range)."""
    rng = np.random.default_rng(seed)
    base = buyer_bunching(d, T).set_index("buyer_afm")
    rows = []
    for s in strengths:
        for _ in range(reps):
            chosen = list(rng.choice(base.index.values, size=n_buyers, replace=False))
            res = buyer_bunching(inject_bunching(d, T, chosen, s, rng), T).set_index("buyer_afm")
            for b in chosen:
                rows.append((s, int(base.loc[b, "n"]), float(res.loc[b, "q_value"] < 0.05)))
    df = pd.DataFrame(rows, columns=["share_of_sublimit_awards_moved", "n_awards_in_range", "detected"])
    df["buyer_size"] = pd.cut(df["n_awards_in_range"], [0, 50, 100, 200, 10**6],
                              labels=["30-50", "51-100", "101-200", "over 200"])
    return (df.groupby(["share_of_sublimit_awards_moved", "buyer_size"], observed=True)
              .agg(planted_buyers=("detected", "size"), recall=("detected", "mean")).reset_index())
