"""Loader for the real IEEE-CIS fraud-detection dataset.

Two parquet files on disk:
    train_transaction.parquet  (590540 x 394, target `isFraud`, time col
                                 `TransactionDT` in seconds, ~182 day span)
    train_identity.parquet     (144233 x 41, joins to transactions on
                                 `TransactionID`, left join since most
                                 transactions have no identity record)

`load_ieee` loads, optionally joins, optionally sorts by time, optionally
takes a time-contiguous sample, caches the processed (joined+sorted) frame to
parquet so repeat loads are cheap, and hands the result to
`afd.data.schema.infer_spec` with domain knowledge about the 394-column mix
baked in as explicit dtype overrides (see `_dtype_overrides` below) --
generic cardinality-based dtype sniffing alone gets some of these wrong (for
example several `V*` and `C*` columns happen to have low cardinality in this
particular sample and would be misclassified as categorical by a purely
data-driven rule, even though they are semantically anonymised numerics /
counts).
"""

from __future__ import annotations

import os
import re
import time as _time
from pathlib import Path

import polars as pl

from afd.contracts import DatasetSpec
from afd.data.schema import infer_spec

__all__ = ["load_ieee", "DEFAULT_RAW_DIR", "DEFAULT_PROCESSED_DIR"]

# Resolved from this file's location, not hardcoded: the repository has to
# clone and run on a machine that is not the one it was written on.
# afd/data/ieee.py -> afd/data -> afd -> <framework> -> <repo root>
_REPO_ROOT = Path(__file__).resolve().parents[3]

# AFD_DATA_DIR overrides both, for a machine that keeps the 710 MB dataset
# somewhere other than inside the checkout.
_ENV_DIR = os.environ.get("AFD_DATA_DIR")
_DATA_ROOT = Path(_ENV_DIR) if _ENV_DIR else _REPO_ROOT / "data"

DEFAULT_RAW_DIR = _DATA_ROOT / "raw"
DEFAULT_PROCESSED_DIR = _DATA_ROOT / "processed"

TRANSACTION_FILE = "train_transaction.parquet"
IDENTITY_FILE = "train_identity.parquet"

TARGET = "isFraud"
TIME_COL = "TransactionDT"
ID_COLS = ("TransactionID",)

# Columns that are unambiguously categorical-ish per the IEEE-CIS data
# dictionary, even where storage dtype or in-sample cardinality would fool a
# generic heuristic (card2/card3/card5/addr1/addr2 are Float64 due to how
# nulls were encoded upstream, but are id-like group keys, not quantities).
_CATEGORICAL_PREFIXES = (
    "ProductCD",
    "P_emaildomain",
    "R_emaildomain",
    "DeviceType",
    "DeviceInfo",
)
_CATEGORICAL_EXACT = {f"card{i}" for i in range(1, 7)} | {"addr1", "addr2"}

# V1..V339 (anonymised PCA-style numerics), C1..C14 (event counts), D1..D15
# (timedeltas) are numeric by data-dictionary definition. Force them so a
# column that happens to have few distinct values in this sample (e.g. C3,
# D9, many V-columns) is not silently reclassified as categorical.
_NUMERIC_PATTERNS = (re.compile(r"^V\d+$"), re.compile(r"^C\d+$"), re.compile(r"^D\d+$"))


def _dtype_overrides(columns: list[str]) -> tuple[set[str], set[str]]:
    """Return (force_categorical, force_numeric) column-name sets."""
    force_categorical = {
        c
        for c in columns
        if c in _CATEGORICAL_EXACT or any(c.startswith(p) for p in _CATEGORICAL_PREFIXES)
    }
    force_numeric = {
        c for c in columns if any(p.match(c) for p in _NUMERIC_PATTERNS)
    }
    # M1..M9 are left to the generic heuristic on purpose: they are plain
    # "T"/"F" strings (<=2 distinct non-null values), which infer_spec's
    # string-like rule already classifies as "bool" without help, and M4
    # (3 levels: M0/M1/M2) falls out as "categorical", both correct per the
    # data dictionary ("M1..M9 booleans/strings").
    return force_categorical, force_numeric


def _cache_path(cache_dir: Path, join_identity: bool, sort_by_time: bool) -> Path:
    bits = ["ieee_transaction"]
    if join_identity:
        bits.append("identity")
    if sort_by_time:
        bits.append("sorted")
    return cache_dir / ("_".join(bits) + ".parquet")


def _build_processed(path: Path, join_identity: bool, sort_by_time: bool) -> pl.DataFrame:
    df = pl.read_parquet(path / TRANSACTION_FILE)
    if join_identity:
        identity = pl.read_parquet(path / IDENTITY_FILE)
        df = df.join(identity, on="TransactionID", how="left")
    if sort_by_time:
        # Downstream temporal ops (afd/dsl.py's shift-based `time_since_prev_by`,
        # `delta_prev_by`, `cum_count_by`) are only causally correct on a frame
        # sorted ascending by time, and the leakage checker asserts sortedness.
        # ProductCD-time ties are broken by TransactionID for determinism.
        df = df.sort([TIME_COL, "TransactionID"])
    return df


def load_ieee(
    path: str | Path = DEFAULT_RAW_DIR,
    sample_rows: int | None = None,
    join_identity: bool = True,
    sort_by_time: bool = True,
    *,
    cache_dir: str | Path = DEFAULT_PROCESSED_DIR,
    use_cache: bool = True,
    name: str = "ieee-cis",
) -> tuple[pl.DataFrame, DatasetSpec]:
    """Load the IEEE-CIS transaction (+identity) data and its DatasetSpec.

    Parameters
    ----------
    path:
        Directory containing `train_transaction.parquet` and (if
        `join_identity`) `train_identity.parquet`.
    sample_rows:
        If set, return only the first `sample_rows` rows of the processed
        frame -- a TIME-CONTIGUOUS slice, not a random sample, because a
        random sample would destroy the temporal structure that
        `time_since_prev_by` / `cum_count_by` / velocity features depend on.
        This is only a genuine time-contiguous window when `sort_by_time` is
        True (the default); with `sort_by_time=False` the "slice" is just
        the first N rows in on-disk order, which is documented in
        `spec.notes` for that case. The covered time window and its fraud
        rate are always recorded in `spec.notes`.
    join_identity:
        Left-join `train_identity.parquet` on `TransactionID`. Most
        transactions have no identity record, so this only adds columns
        (with many new nulls), never drops rows.
    sort_by_time:
        Sort ascending by `TransactionDT` (ties broken by `TransactionID`).
        Should stay True for any temporal-DSL use; exposed mainly for tests
        that want to check the "unsorted" path is rejected downstream.
    cache_dir, use_cache:
        The joined+sorted (pre-sampling) frame is cached to
        `cache_dir/ieee_transaction[_identity][_sorted].parquet` so repeat
        loads skip the join and sort. Sampling always happens after the
        cache is read, so the cache is shared across different
        `sample_rows` values.
    name:
        `DatasetSpec.name`.

    Returns
    -------
    (frame, spec) where `frame` is the (possibly sampled) polars DataFrame
    and `spec` is its `DatasetSpec`, with `TARGET`="isFraud" (role target),
    `TIME_COL`="TransactionDT" (role time), `TransactionID` (role id, both
    because it is passed as `id_cols` and because it is a primary key), and
    domain-informed dtype overrides applied (see module docstring).
    """
    path = Path(path)
    cache_dir = Path(cache_dir)
    cache_file = _cache_path(cache_dir, join_identity, sort_by_time)

    if use_cache and cache_file.exists():
        df = pl.read_parquet(cache_file)
    else:
        df = _build_processed(path, join_identity, sort_by_time)
        if use_cache:
            cache_dir.mkdir(parents=True, exist_ok=True)
            df.write_parquet(cache_file)

    notes_bits = [
        f"source={path}",
        f"join_identity={join_identity}",
        f"sort_by_time={sort_by_time}",
    ]

    if sample_rows is not None:
        n = min(sample_rows, df.height)
        window = df.slice(0, n)
        t_min = window[TIME_COL].min()
        t_max = window[TIME_COL].max()
        fraud_rate = float(window[TARGET].cast(pl.Float64).mean())
        contiguity = "time-contiguous" if sort_by_time else "row-order-contiguous (NOT time-sorted)"
        notes_bits.append(
            f"sample_rows={sample_rows}: took rows [0:{n}) ({contiguity}), "
            f"TransactionDT in [{t_min}, {t_max}] "
            f"({(t_max - t_min) / 86400.0:.2f} days), fraud_rate={fraud_rate:.5f}"
        )
        df = window

    force_categorical, force_numeric = _dtype_overrides(df.columns)

    spec = infer_spec(
        df,
        target=TARGET,
        time_col=TIME_COL,
        id_cols=ID_COLS,
        name=name,
        force_categorical=force_categorical,
        force_numeric=force_numeric,
        notes=" | ".join(notes_bits),
    )
    return df, spec


if __name__ == "__main__":  # pragma: no cover - manual smoke test
    t0 = _time.time()
    frame, spec = load_ieee(sample_rows=100_000)
    print(f"loaded {frame.shape} in {_time.time() - t0:.2f}s")
    print(spec.notes)
