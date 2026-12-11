"""Run every test on the real data and write anonymised results to results/."""
import json
import time
from pathlib import Path

import pandas as pd

from src.bunching import buyer_bunching
from src.data import THRESHOLDS, kimdis_decisions, load_acts, load_payment_titles, RAW
from src.overpay import chain_overpayments, duplicate_payments
from src.queue import build_queue, price, DEFAULT_REVIEW_COST, DEFAULT_RECOVERY_SHARE, DEFAULT_HIT_RATE
from src.splits import find_split_clusters

OUT = Path(__file__).parent / "results"


def main():
    t0 = time.time()
    OUT.mkdir(exist_ok=True)
    acts = load_acts()
    chains = pd.read_parquet(RAW / "chains.parquet")
    awards = kimdis_decisions(acts, "award")

    bunch = pd.concat([buyer_bunching(awards, T) for T in THRESHOLDS], ignore_index=True)
    splits_all = find_split_clusters(awards, 30_000, window_days=30, max_acts=4)
    splits_all["ratio"] = splits_all["total_net"] / 30_000
    splits = splits_all[(splits_all["span_days"] <= 7) & (splits_all["ratio"] <= 2)].copy()
    over_all = chain_overpayments(acts, chains)
    over = over_all[~over_all["implausible"]].copy()
    dups = duplicate_payments(acts, load_payment_titles())

    queue = build_queue(bunch, splits, over, dups)
    ranked = price(queue, DEFAULT_REVIEW_COST, DEFAULT_RECOVERY_SHARE, DEFAULT_HIT_RATE)
    queue.to_csv(OUT / "review_queue.csv", index=False, encoding="utf-8")

    # buyer-level bunching table for the app, anonymised, no tax IDs
    from src.queue import anon
    bt = bunch.copy()
    bt["buyer"] = anon(bt["buyer_afm"], "B")
    bt = bt.drop(columns=["buyer_afm", "var"])
    bt.to_csv(OUT / "bunching_by_buyer.csv", index=False, encoding="utf-8")

    # national distribution just around the limits, for the headline chart
    hist = []
    for T in THRESHOLDS:
        x = awards[(awards["amount_net"] > T * 0.6) & (awards["amount_net"] <= T * 1.4)]
        h = pd.cut(x["amount_net"], bins=40).value_counts().sort_index()
        hist += [{"threshold": T, "lo": float(i.left), "hi": float(i.right), "awards": int(n)} for i, n in h.items()]
    pd.DataFrame(hist).to_csv(OUT / "award_histogram.csv", index=False)

    summary = {
        "snapshot": "Diavgis snapshot of 2026-10-07 (acts issued 2026-03-01 to 2026-10-07)",
        "kimdis_awards_used": int(len(awards)),
        "buyers_in_range": {str(int(T)): int((bunch["threshold"] == T).sum()) for T in THRESHOLDS},
        "buyers_flagged_q05": {str(int(T)): int(((bunch["threshold"] == T) & (bunch["q_value"] < 0.05)).sum()) for T in THRESHOLDS},
        "split_clusters_tight": int(len(splits)), "split_clusters_loose": int(len(splits_all)),
        "overpaid_chains": int(len(over)), "double_payment_chains": int(over["double_pay"].sum()),
        "overpay_implausible_excluded": int(over_all["implausible"].sum()),
        "duplicate_payment_groups": int(len(dups)),
        "queue_leads": int(len(queue)),
        "leads_by_type": queue["type"].value_counts().to_dict(),
        "exposure_by_type_eur": {k: round(float(v)) for k, v in queue.groupby("type")["exposure_capped"].sum().items()},
        "leads_positive_ev_default": int((ranked["expected_value"] > 0).sum()),
        "runtime_s": round(time.time() - t0, 1),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
