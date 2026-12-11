# Procurement Controls Monitor

A continuous-controls-monitoring style review queue for public procurement, built on open Greek data. Four tests look for patterns an auditor would want to check, and every lead is priced so a reviewer can see which ones are worth a day of their time.

**Live app: https://procurement-controls-monitor.streamlit.app/**

**Every lead is a question for a human, not an accusation.** The data has no fraud labels, buyers and suppliers are shown as salted hash labels, and no tax ID appears in any output.

## What it does

| Test | Question | Result on the snapshot |
|---|---|---|
| Buyer bunching | Does a buyer put awards just under the EUR 30,000 / 60,000 direct-award limits more than comparable buyers? | **3 flags** out of 283 buyer-tests (2 at 30,000, 1 at 60,000) |
| Split orders | Same buyer, same supplier, several sub-limit awards within a week that together exceed the limit | 1,722 tight clusters (4,532 under a looser 30-day rule) |
| Overpayment | Do payments on a contract exceed its value? | 632 chains, of which 248 are two equal payments of about 2x the contract (11 more above 10x are kept out as likely source typos) |
| Duplicate payments | Identical payments (buyer, supplier, amount, day **and title**) more than once | 1,796 groups |

Together: 4,153 leads. A review queue that long is only useful if it is priced, so each lead carries an `exposure` (euros at stake if it is real), a **break-even hit rate** (how often a lead like it must be real for a review to pay: `review cost / (exposure x recoverable share)`, no assumed probability needed), and an expected value under hit rates you set in the app.

## Findings worth reading twice

- **The cliff is the law, not the story.** There are about 4,800 KIMDIS awards in the EUR 500 band just under EUR 30,000 and about 60 just above. A direct-award limit creates that on its own, so "bunching exists" proves nothing. The test compares each buyer with its peers (same CPV division, leave-this-buyer-out).
- **A plain binomial test over-flags badly.** It flags 43 of 271 buyers at EUR 30,000, but buyers legitimately differ and the p-values were far from uniform. After an empirical-null correction (Efron) the p-values are close to uniform and **2 buyers** remain. The correction can only make the test stricter.
- **Absurd ratios are data errors, not findings.** Eleven chains showed payments of 10x to 1,000x the contract value. They carried a quarter of the overpayment exposure and would have topped the queue, so they are flagged `implausible` and excluded.
- **Requiring the same title cut duplicate-payment leads by about 75%** (7,250 groups became 1,796). Most "duplicates" by amount alone were different invoices that happen to match.
- **The bunching test is blind to most buyers.** The median buyer has 46 awards in range. In planted-anomaly tests, a buyer with 30 to 50 awards was never detected when 60% of its sub-limit awards were moved just under the limit, and only 30% of the time at 100%. Buyers with more than 100 awards were reliably found. See `results/power_by_buyer_size_30k.csv`.

## Honest limits

- **No ground truth.** Validation is by injecting synthetic anomalies into a copy of the real data. That tests the machinery (power, false-alarm rate), not real-world fraud detection.
- **Seven months of data** (acts issued 2026-03-01 to 2026-10-07). Contracts are often unfinished, so under-payment is never flagged.
- **VAT.** About 82% of Diavgeia amounts silently include VAT, so the legal limits are tested on KIMDIS net amounts only. Payments are compared with contract gross value (the median paid-to-contract-gross ratio of linked chains is exactly 1.00, which supports this).
- **Framework agreements and repeat deliveries** look like split orders and duplicate payments. They are leads, not findings.
- **Hit rates, review cost and recoverable share are assumptions**, not estimates from data. Change them in the app and watch the queue reorder. The euro totals are exposure if every lead were real, not losses.
- Source typos exist: single-lead exposure is capped (default EUR 1,000,000, adjustable).
- Coverage of the source varies by system (TED ~99%, Diavgeia ~96%, KIMDIS ~81%), so counts are a large sample, not a census.

## Privacy

Natural persons are pseudonymised in the source and are never re-identified here. Buyer and supplier labels in `results/` are salted SHA-256 hashes; the salt stays on the author's machine, so the labels cannot be turned back into tax IDs. Rerunning the pipeline with a new salt produces identical numbers under different labels.

## Run it

```bash
pip install -r requirements.txt
# download the dataset (138 MB, CC-BY-4.0) into data/raw/
python -c "from huggingface_hub import snapshot_download as s; s('diavgis/greek-public-procurement', repo_type='dataset', local_dir='data/raw')"
python run_pipeline.py          # about 70 seconds, writes results/
python -m pytest tests -q       # 8 tests, no raw data needed
streamlit run app/streamlit_app.py
```

## Layout

```
src/data.py       load and clean (KIMDIS-only threshold base, amount cap, string IDs)
src/bunching.py   buyer-level excess-mass test with peer baseline, empirical null, BH FDR
src/splits.py     split-order clusters
src/overpay.py    chain overpayment and duplicate payments
src/queue.py      anonymised, priced review queue
src/synth.py      planted-anomaly validation
results/          anonymised outputs the app reads
```

## Data and attribution

Diavgis, Greek public procurement dataset (cross-linked Diavgeia, KIMDIS and EU TED), https://diavgis.gr, licensed CC-BY 4.0. Diavgis is an independent project and is not endorsed by the Greek State. This project is not affiliated with it.

The code in this repository is released under the MIT License (see `LICENSE`). The source data keeps its own CC-BY 4.0 licence.
