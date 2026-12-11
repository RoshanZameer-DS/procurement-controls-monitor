"""Load and clean the Diavgis Greek public procurement snapshot.

Rules that come straight from the dataset README:
- Thresholds (EUR 30,000 and 60,000 net of VAT) may only be tested on KIMDIS acts,
  because ~82% of Diavgeia amounts silently include VAT.
- Identifiers are strings (a tax ID can start with 0).
- Cancelled or superseded acts are dropped.
- A few source typos carry absurd amounts, so amounts are capped.
"""
from pathlib import Path
import pandas as pd

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
THRESHOLDS = (30_000, 60_000)
AMOUNT_CAP = 50_000_000  # EUR, above this is treated as a source typo

ACT_COLS = [
    "id", "kind", "source", "buyer_afm", "supplier_afm", "amount_net", "amount_gross",
    "cancelled", "superseded", "issued_at", "cpv_primary", "nuts", "redacted", "spend_repr",
]


def load_acts(path: Path = RAW / "acts.parquet") -> pd.DataFrame:
    acts = pd.read_parquet(path, columns=ACT_COLS)
    acts["issued_at"] = pd.to_datetime(acts["issued_at"], utc=True).dt.tz_localize(None)
    acts["cpv_div"] = acts["cpv_primary"].str[:2]
    return acts


def kimdis_decisions(acts: pd.DataFrame, kind: str = "award") -> pd.DataFrame:
    """KIMDIS awards (or contracts) with a usable net amount: the base for threshold tests."""
    m = (
        (acts["source"] == "kimdis")
        & (acts["kind"] == kind)
        & (acts["cancelled"] == 0)
        & (acts["superseded"] == 0)
        & acts["amount_net"].between(1, AMOUNT_CAP)
        & acts["buyer_afm"].notna()
    )
    return acts.loc[m].copy()


def load_payment_titles(path: Path = RAW / "acts.parquet") -> pd.Series:
    """Titles of payment acts only (verbatim Greek text), indexed by act id."""
    t = pd.read_parquet(path, columns=["id", "kind", "title"])
    t = t[t["kind"] == "payment"]
    return t.set_index("id")["title"]
