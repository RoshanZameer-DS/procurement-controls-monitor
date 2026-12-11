"""Split-order detector: several sub-limit awards that together exceed the limit.

A cluster is: same buyer, same supplier, same CPV division, awards each at or below T,
issued within `window_days` of the first, whose total is above T. Repeat deliveries under a
framework agreement look identical, so a cluster is a lead for a human, never a finding.
"""
import numpy as np
import pandas as pd


def find_split_clusters(d: pd.DataFrame, T: float, window_days: int = 30,
                        min_acts: int = 2, max_acts: int = 8) -> pd.DataFrame:
    x = d[(d["amount_net"] <= T) & d["supplier_afm"].notna()].copy()
    x["cpv_div"] = x["cpv_div"].fillna("NA")
    x = x.sort_values("issued_at")
    rows = []
    for (buyer, supplier, cpv), g in x.groupby(["buyer_afm", "supplier_afm", "cpv_div"], sort=False):
        if len(g) < min_acts:
            continue
        t = g["issued_at"].values.astype("datetime64[D]").astype(np.int64)
        a = g["amount_net"].values
        ids = g["id"].values
        i = 0
        n = len(g)
        while i < n:
            j = i
            while j + 1 < n and t[j + 1] - t[i] <= window_days and (j + 1 - i + 1) <= max_acts:
                j += 1
            cnt = j - i + 1
            total = a[i:j + 1].sum()
            if cnt >= min_acts and total > T:
                rows.append((buyer, supplier, cpv, cnt, total, a[i:j + 1].max(), ids[i], t[i], t[j] - t[i],
                             ";".join(ids[i:j + 1])))
                i = j + 1  # clusters do not overlap
            else:
                i += 1
    return pd.DataFrame(rows, columns=["buyer_afm", "supplier_afm", "cpv_div", "n_acts", "total_net",
                                        "largest_act", "first_id", "first_day", "span_days", "act_ids"])
