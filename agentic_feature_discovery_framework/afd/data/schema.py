"""The schema agent, as real code.

`infer_spec` turns a raw frame into a `DatasetSpec` (see afd/contracts.py):
per-column dtype in the planner's restricted vocabulary
("numeric" | "categorical" | "datetime" | "bool"), a role
("target" | "time" | "id" | "feature"), and a few summary statistics
(n_unique, null_rate, sample_values).

CRITICAL / DO NOT REMOVE THIS COMMENT:
This module never computes anything conditioned on the target column beyond
recording which column *is* the target. No per-column correlation with the
target, no target means-by-group, no mutual information, nothing that lets a
downstream LLM planner infer "this column looks predictive" from the spec
alone. `DatasetSpec` is serialised straight into the planner prompt
(`DatasetSpec.to_prompt_json`); if it carried target-conditioned statistics
the planner could trivially reconstruct "propose the top-correlated columns"
and the loop would look brilliant while having leaked the answer through the
prompt. Keep it that way -- any addition to this file must pass a "would this
statistic differ if I permuted the target column?" test; if yes, it does not
belong here.

Dtype heuristic (the part that matters)
----------------------------------------
Raw storage dtype is not the same thing as "how should the planner treat this
column". IEEE-CIS is the running example: `card1` is stored as an integer but
functions as a grouping key (a few thousand distinct card identifiers) --
useless as a continuous numeric feature but exactly the kind of column
`count_by`/`ratio_to_mean_by` in afd/dsl.py want as their categorical
argument. Naive dtype-sniffing (int -> numeric, string -> categorical) would
hand the planner a 13553-level "numeric" column and hide the one thing that
makes it useful.

The rule, in order, per column:

1. Native polars Boolean -> "bool".
2. Native polars temporal (Date/Datetime/Time/Duration) -> "datetime".
3. String/Categorical/Enum with <=2 distinct non-null values -> "bool"
   (IEEE-CIS's M1-M9 columns are literally "T"/"F" strings; catching this
   generically avoids hand listing every such column).
4. Remaining String/Categorical/Enum -> "categorical".
5. Remaining numeric (int or float) with <=2 distinct values -> "bool"
   (0/1-coded flag columns are common in tabular data and are not usefully
   "numeric").
6. Remaining numeric with n_unique <= `cardinality_threshold` (absolute,
   default 50) -> "categorical".
7. Remaining *integer* numeric with n_unique / n_rows <= `cardinality_ratio`
   (default 0.03) -> "categorical". This is the card1 rule: 13553 distinct
   values out of 590540 rows is a ~2.3% ratio, comfortably a grouping key,
   even though 13553 blows past any reasonable absolute threshold. The ratio
   check is integer-only on purpose -- floats in this domain (amounts,
   engineered ratios, anonymised V-columns) are almost always continuous, and
   applying the same ratio rule to them produces false positives (e.g. a
   noisy float with 4% unique values that is not actually a group key).
8. Otherwise -> "numeric".

Both thresholds are constructor arguments, not constants, because what counts
as "low cardinality" is dataset-dependent. Callers with real domain knowledge
(see afd/data/ieee.py) can also short-circuit this heuristic entirely for
specific columns via `force_categorical` / `force_numeric` / `force_bool` --
storage dtype alone cannot always recover "this float column is secretly a
categorical id" (e.g. IEEE-CIS's `addr1`, stored as Float64 because of how
nulls were encoded upstream, but semantically an address-region id).
"""

from __future__ import annotations

from typing import Iterable, Sequence

import polars as pl

from afd.contracts import ColumnSpec, DatasetSpec

__all__ = ["infer_spec"]

_TEMPORAL_DTYPES = (pl.Date, pl.Datetime, pl.Time, pl.Duration)

_DEFAULT_SAMPLE_SIZE = 5


def _as_lazy(frame: pl.DataFrame | pl.LazyFrame) -> pl.LazyFrame:
    return frame.lazy() if isinstance(frame, pl.DataFrame) else frame


def _classify_dtype(
    dtype: pl.DataType,
    n_unique: int,
    n_rows: int,
    *,
    cardinality_threshold: int,
    cardinality_ratio: float,
) -> str:
    """Pure function implementing the ordered rule described in the module
    docstring. Kept separate from the aggregation code so it is trivially
    unit-testable without touching polars I/O.
    """
    if dtype == pl.Boolean:
        return "bool"
    if dtype in _TEMPORAL_DTYPES:
        return "datetime"

    is_string_like = dtype in (pl.Utf8, pl.String) or isinstance(
        dtype, (pl.Categorical, pl.Enum)
    )
    if is_string_like:
        if n_unique <= 2:
            return "bool"
        return "categorical"

    # Everything else that reaches here is expected to be numeric (int/float
    # family). If it is genuinely something exotic (e.g. Struct, List), fall
    # back to "categorical" rather than crash -- it is not usable by any
    # numeric op anyway, and the planner will just skip it.
    if not dtype.is_numeric():
        return "categorical"

    if n_unique <= 2:
        return "bool"
    if n_unique <= cardinality_threshold:
        return "categorical"
    if dtype.is_integer() and n_rows > 0 and (n_unique / n_rows) <= cardinality_ratio:
        return "categorical"
    return "numeric"


def infer_spec(
    frame: pl.DataFrame | pl.LazyFrame,
    target: str,
    time_col: str | None = None,
    id_cols: Sequence[str] = (),
    name: str = "",
    *,
    cardinality_threshold: int = 50,
    cardinality_ratio: float = 0.03,
    force_categorical: Iterable[str] = (),
    force_numeric: Iterable[str] = (),
    force_bool: Iterable[str] = (),
    sample_size: int = _DEFAULT_SAMPLE_SIZE,
    auto_detect_id: bool = True,
    notes: str = "",
) -> DatasetSpec:
    """Infer a `DatasetSpec` from a frame.

    Parameters
    ----------
    frame:
        A polars DataFrame or LazyFrame. Never mutated.
    target:
        Name of the target column. Gets role "target"; excluded from every
        statistic computed here beyond existence (see module docstring).
    time_col:
        Name of the time column, if any. Gets role "time" and sets
        `DatasetSpec.time_col` (which drives `DatasetSpec.is_temporal`).
    id_cols:
        Column names the caller already knows are identifiers. Get role
        "id".
    cardinality_threshold, cardinality_ratio:
        See the dtype heuristic in the module docstring.
    force_categorical, force_numeric, force_bool:
        Column names for which the heuristic is skipped entirely and the
        dtype is set directly. Last-write-wins if a name appears in more
        than one of these sets (categorical, then numeric, then bool).
    sample_size:
        Number of non-null example values to record per column.
    auto_detect_id:
        If True, any non-target/non-time column whose n_unique equals the
        row count (i.e. it is a primary key, every value distinct) is
        additionally given role "id" even if not listed in `id_cols`. This
        is a data-driven signal (not a hardcoded column name) so it
        generalises past IEEE-CIS's `TransactionID`.
    notes:
        Free-text, copied verbatim into `DatasetSpec.notes`.

    Runtime: a single polars aggregation pass computes n_unique, null_count
    and a bounded sample per column for all columns at once (no python-level
    row loops), so this comfortably handles 394 columns x 590k rows -- see
    tests/test_schema.py for a wall-clock measurement on the real data.
    """
    lf = _as_lazy(frame)
    schema = lf.collect_schema()
    columns = list(schema.names())
    if target not in columns:
        raise ValueError(f"target column {target!r} not found in frame")
    if time_col is not None and time_col not in columns:
        raise ValueError(f"time_col {time_col!r} not found in frame")
    id_cols = list(id_cols)
    missing_ids = [c for c in id_cols if c not in columns]
    if missing_ids:
        raise ValueError(f"id_cols not found in frame: {missing_ids}")

    force_categorical = set(force_categorical)
    force_numeric = set(force_numeric)
    force_bool = set(force_bool)

    aggs: list[pl.Expr] = [pl.len().alias("__n_rows__")]
    for c in columns:
        aggs.append(pl.col(c).n_unique().alias(f"{c}\x1fnunique"))
        aggs.append(pl.col(c).null_count().alias(f"{c}\x1fnulls"))
        aggs.append(
            pl.col(c).drop_nulls().head(sample_size).implode().alias(f"{c}\x1fsamples")
        )

    result = lf.select(aggs).collect()
    row = result.row(0, named=True)
    n_rows = int(row["__n_rows__"])

    col_specs: list[ColumnSpec] = []
    for c in columns:
        n_unique = int(row[f"{c}\x1fnunique"])
        n_nulls = int(row[f"{c}\x1fnulls"])
        samples = row[f"{c}\x1fsamples"] or []
        null_rate = (n_nulls / n_rows) if n_rows else 0.0
        dtype = schema[c]

        if c in force_categorical:
            dclass = "categorical"
        elif c in force_numeric:
            dclass = "numeric"
        elif c in force_bool:
            dclass = "bool"
        else:
            dclass = _classify_dtype(
                dtype,
                n_unique,
                n_rows,
                cardinality_threshold=cardinality_threshold,
                cardinality_ratio=cardinality_ratio,
            )

        if c == target:
            role = "target"
        elif c == time_col:
            role = "time"
        elif c in id_cols:
            role = "id"
        elif auto_detect_id and n_rows > 0 and n_unique == n_rows:
            role = "id"
        else:
            role = "feature"

        col_specs.append(
            ColumnSpec(
                name=c,
                dtype=dclass,
                n_unique=n_unique,
                null_rate=null_rate,
                sample_values=list(samples),
                role=role,
            )
        )

    # positive_rate: the one place the target's own values are read, since
    # DatasetSpec.positive_rate is a dataset-level statistic (base rate),
    # not a per-column association between a feature and the target.
    positive_rate = float(lf.select(pl.col(target).cast(pl.Float64).mean()).collect().item())

    return DatasetSpec(
        name=name,
        target=target,
        columns=col_specs,
        time_col=time_col,
        id_cols=list(id_cols),
        n_rows=n_rows,
        positive_rate=positive_rate,
        notes=notes,
    )
