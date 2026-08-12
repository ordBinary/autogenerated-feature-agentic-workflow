"""Loader for PaySim -- the second fraud dataset.

PaySim is a synthetic mobile-money log (Lopez-Rojas et al.), deliberately a
DIFFERENT shape from IEEE-CIS so the framework's fraud claim does not rest on
one dataset:

  * 6.3M rows, 11 raw columns, one file (`paysim.csv` -> `paysim.parquet`).
  * Transactions are money transfers between accounts, not card purchases.
  * Fraud is rare and concentrated: ~0.13% overall, and it occurs ONLY in
    TRANSFER and CASH_OUT rows (the other three types never carry fraud).
  * The known signal is not card-history aggregation but BALANCE ERRORS: a
    fraudulent transfer empties the origin account, so `newbalanceOrig` is 0
    and `oldbalanceOrg - amount` does not reconcile with `newbalanceOrig`.
    The DSL expresses this with `sub`/`div` on the balance columns -- no
    hard-coded feature, just a family the planner can reach.

Raw schema:
    step            integer hour index, 1..743 (30 days)
    type            PAYMENT | TRANSFER | CASH_OUT | CASH_IN | DEBIT
    amount          transaction amount
    nameOrig        origin account id (near-unique; a weak group key)
    oldbalanceOrg   origin balance before
    newbalanceOrig  origin balance after
    nameDest        destination account id (repeats -- mule/merchant reuse)
    oldbalanceDest  destination balance before
    newbalanceDest  destination balance after
    isFraud         target
    isFlaggedFraud  PaySim's own rule flag -- DROPPED, see below

Three modelling decisions, each stated because a later reader will want the
reasoning:

1. **Time is `step * 3600` seconds**, exposed as `TransactionDT`, so the
   temporal machinery works unchanged: the 1-day purge is 86400 s = 24 steps,
   and `hour_of(TransactionDT)` recovers the hour of day (`step % 24`). Rows
   inside one step share a timestamp; the stable sort breaks ties by row order.

2. **`isFlaggedFraud` is dropped.** It is not a raw observation -- it is the
   output of PaySim's own naive rule (flag TRANSFER > 200000), a prior model.
   Keeping it would let the loop "discover" a hand-rule that is a weak copy of
   the label, which is exactly the recitation the synthetic oracle exists to
   avoid. It is not the target, but it is not an input either.

3. **`nameOrig` and `nameDest` are forced categorical**, so they are available
   as aggregation keys even though they are near-unique and a generic heuristic
   might file them as ids and drop them. `count_by(nameDest)` -- how often a
   destination receives money -- is a real cash-out/mule signal.
"""

from __future__ import annotations

import os
import time as _time
from pathlib import Path

import polars as pl

from afd.contracts import DatasetSpec
from afd.data.schema import infer_spec

__all__ = ["load_paysim", "PAYSIM_CORE", "DEFAULT_RAW_DIR", "DEFAULT_PROCESSED_DIR"]

# afd/data/paysim.py -> afd/data -> afd -> <framework> -> <repo root>
_REPO_ROOT = Path(__file__).resolve().parents[3]
_ENV_DIR = os.environ.get("AFD_DATA_DIR")
_DATA_ROOT = Path(_ENV_DIR) if _ENV_DIR else _REPO_ROOT / "data"

DEFAULT_RAW_DIR = _DATA_ROOT / "raw"
DEFAULT_PROCESSED_DIR = _DATA_ROOT / "processed"

CSV_FILE = "paysim.csv"
PARQUET_FILE = "paysim.parquet"

TARGET = "isFraud"
TIME_COL = "TransactionDT"
ID_COLS = ("txn_id",)

_DROP = ("isFlaggedFraud",)
_FORCE_CATEGORICAL = {"type", "nameOrig", "nameDest"}
_FORCE_NUMERIC = {
    "step", "amount", TIME_COL,
    "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest",
}

# A curated, fixed base-column set -- the analogue of ieee-core. It excludes
# the near-unique account ids (raw integer codes are noise to the model; they
# earn their keep only as DSL group keys) and the derived time column. Fixed in
# advance so it cannot be tuned to flatter a run.
PAYSIM_CORE = [
    "step", "type", "amount",
    "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest",
]


def _build_processed(raw_dir: Path) -> pl.DataFrame:
    """Read the CSV (or cached parquet source), derive time, sort, add id."""
    pq = raw_dir / PARQUET_FILE
    src = pq if pq.exists() else raw_dir / CSV_FILE
    df = pl.read_parquet(src) if src.suffix == ".parquet" else pl.read_csv(src)
    if src.suffix == ".csv" and not pq.exists():
        # Cache a parquet copy beside the CSV so repeat loads skip the 471 MB
        # parse. The CSV stays as the redistributable source of truth.
        df.write_parquet(pq)

    df = df.drop([c for c in _DROP if c in df.columns])
    # Time in seconds so the temporal ops and the 1-day purge work unchanged.
    df = df.with_columns((pl.col("step") * 3600).alias(TIME_COL))
    # Deterministic order and a primary key: sort by time, break ties by the
    # original row position, then number the rows. Temporal DSL ops require the
    # frame sorted ascending by time (invariant 3); the leakage checker asserts
    # it.
    df = df.with_row_index("_orig").sort([TIME_COL, "_orig"])
    df = df.drop("_orig").with_row_index("txn_id")
    return df


def load_paysim(
    path: str | Path = DEFAULT_RAW_DIR,
    sample_rows: int | None = None,
    *,
    cache_dir: str | Path = DEFAULT_PROCESSED_DIR,
    use_cache: bool = True,
    name: str = "paysim",
) -> tuple[pl.DataFrame, DatasetSpec]:
    """Load PaySim and its DatasetSpec.

    `sample_rows` takes a TIME-CONTIGUOUS slice (the first N rows after the
    time sort), never a random one, because a random sample would destroy the
    ordering that `time_since_prev_by` / `cum_count_by` / velocity features
    depend on. The covered window and its fraud rate go into `spec.notes` --
    watch the fraud rate: PaySim is ~0.13% positive, so a small slice can carry
    very few frauds and give unstable folds. Prefer larger samples here than on
    IEEE.
    """
    raw_dir = Path(path)
    cache_dir = Path(cache_dir)
    cache_file = cache_dir / "paysim_sorted.parquet"

    if use_cache and cache_file.exists():
        df = pl.read_parquet(cache_file)
    else:
        df = _build_processed(raw_dir)
        if use_cache:
            cache_dir.mkdir(parents=True, exist_ok=True)
            df.write_parquet(cache_file)

    notes_bits = [f"source={raw_dir}", "time=step*3600s", "dropped=isFlaggedFraud"]

    if sample_rows is not None:
        n = min(sample_rows, df.height)
        window = df.slice(0, n)
        t_min, t_max = window[TIME_COL].min(), window[TIME_COL].max()
        fraud_rate = float(window[TARGET].cast(pl.Float64).mean())
        notes_bits.append(
            f"sample_rows={sample_rows}: rows [0:{n}) (time-contiguous), "
            f"TransactionDT in [{t_min}, {t_max}] "
            f"({(t_max - t_min) / 86400.0:.2f} days), fraud_rate={fraud_rate:.5f}"
        )
        df = window

    spec = infer_spec(
        df,
        target=TARGET,
        time_col=TIME_COL,
        id_cols=ID_COLS,
        name=name,
        force_categorical=_FORCE_CATEGORICAL,
        force_numeric=_FORCE_NUMERIC,
        # `nameOrig` is near-unique, so the generic id auto-detector would file
        # it as an identifier and strip it from the usable group keys -- but a
        # near-unique origin is exactly a key the loop should be free to weigh
        # (and reject). PaySim's only true id is `txn_id`, passed explicitly, so
        # auto-detection has nothing to add and one thing to wrongly take away.
        auto_detect_id=False,
        notes=" | ".join(notes_bits),
    )
    return df, spec


if __name__ == "__main__":  # pragma: no cover - manual smoke test
    t0 = _time.time()
    frame, spec = load_paysim(sample_rows=200_000)
    print(f"loaded {frame.shape} in {_time.time() - t0:.2f}s")
    print("numeric:", spec.numeric())
    print("categorical:", spec.categorical())
    print(spec.notes)
