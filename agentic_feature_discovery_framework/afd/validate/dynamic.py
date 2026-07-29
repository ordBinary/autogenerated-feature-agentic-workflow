"""Execute a candidate on a sample, in a separate process, and profile it.

Three things this stage exists to do, in order of importance:

1. **Keep the traceback.** When a candidate blows up, the traceback is the
   single highest-value learning signal the loop produces -- it tells the
   planner *why* `zscore_by(dist2, card4)` failed on this dataset, not just
   that it did. Most feature-discovery frameworks catch `Exception as e` and
   store `str(e)`, which throws away the frame that actually explains it. We
   format the full traceback inside the worker (where it still exists) and
   ship it back as text, because an exception pickled across a process
   boundary loses `__traceback__`.

2. **Contain the blast radius.** A candidate is an expression, not arbitrary
   code, but polars still executes it: a `combine3` over three high-cardinality
   keys can allocate tens of gigabytes and take the parent process down with
   it. So the expression runs in a child process with a wall-clock timeout and
   the parent kills it if it overruns.

   The child is spawned (Windows has no fork), which forces two design
   constraints that are easy to get wrong if retrofitted: the worker entry
   point must be a module-level function, and everything crossing the boundary
   must be picklable. We ship the frame as Arrow IPC bytes containing only the
   columns the expression actually reads -- shipping a 394-column DataFrame
   through a pipe costs more than the computation.

3. **Profile cheaply.** Null rate, cardinality and moments, plus the two
   rejections that no amount of model fitting can rescue: a constant feature
   and a duplicate of something the model already has.

On duplicate detection: correlation is computed on *ranks*, not raw values.
`log1p(TransactionAmt)` has a Pearson correlation of about 0.8 with
`TransactionAmt` and would sail through a Pearson filter, while being exactly
the same information to a tree model. Spearman puts it at 1.0.
"""

from __future__ import annotations

import io
import multiprocessing as mp
import queue as queue_mod
import time
import traceback
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np
import polars as pl

from ..contracts import DatasetSpec, FeatureCandidate, RejectReason, Stage
from ..dsl import compile_expr
from .static import referenced_columns

__all__ = [
    "execute_candidate",
    "sample_frame",
    "prepare_base_ranks",
    "BaseRanks",
    "FEATURE_COL",
    "DEFAULT_TIMEOUT_S",
    "DEFAULT_SAMPLE_ROWS",
    "DUP_CORR_THRESHOLD",
    "NEAR_CONSTANT_SHARE",
]

FEATURE_COL = "__afd_feature__"

DEFAULT_TIMEOUT_S = 30.0
DEFAULT_SAMPLE_ROWS = 50_000

# A rank correlation this high means the model already has the information.
# Not 1.0: floating point and tie handling make exact 1.0 unreliable, and a
# feature at 0.999 rank correlation with an existing column has never once
# been worth a model fit.
DUP_CORR_THRESHOLD = 0.999

# A feature whose modal value covers this share of rows is constant for
# practical purposes -- LightGBM cannot split on the remaining 50 rows in a
# way that survives cross-validation.
NEAR_CONSTANT_SHARE = 0.999

# Below this many jointly non-null rows a correlation is noise, not evidence.
_MIN_CORR_ROWS = 50


# ---------------------------------------------------------------------------
# Worker: runs in the child process. Module-level and picklable by necessity
# (Windows spawns rather than forks, so closures and bound methods are out).
# ---------------------------------------------------------------------------


def _execute_payload(payload: dict) -> dict:
    """Pure function: payload in, result dict out. Runs in the child.

    Kept separate from the process plumbing so the same code path can be
    exercised in-process by tests without paying for a spawn.
    """
    # Test hook: proves the timeout mechanism actually kills a live worker.
    sleep_s = payload.get("_sleep_seconds")
    if sleep_s:
        time.sleep(float(sleep_s))

    try:
        df = pl.read_ipc(io.BytesIO(payload["ipc"]))
        expr = compile_expr(
            payload["expr"], set(payload["columns"]), payload.get("time_col")
        )
        out = df.select(expr.alias(FEATURE_COL))
        buf = io.BytesIO()
        out.write_ipc(buf)
        return {"ok": True, "ipc": buf.getvalue()}
    except MemoryError:
        return {
            "ok": False,
            "error_type": "MemoryError",
            "traceback": traceback.format_exc(),
        }
    except BaseException:  # noqa: BLE001 - deliberately total
        return {
            "ok": False,
            "error_type": _exc_name(),
            "traceback": traceback.format_exc(),
        }


def _exc_name() -> str:
    import sys

    exc = sys.exc_info()[1]
    return type(exc).__name__ if exc is not None else "Exception"


def _worker_entry(result_queue, payload: dict) -> None:
    """Child process entry point. Must stay module-level for spawn pickling."""
    try:
        result_queue.put(_execute_payload(payload))
    except BaseException:  # noqa: BLE001 - the child must never hang the parent
        try:
            result_queue.put(
                {
                    "ok": False,
                    "error_type": "WorkerCrash",
                    "traceback": traceback.format_exc(),
                }
            )
        except Exception:
            pass


def _run_isolated(payload: dict, timeout_s: float) -> dict:
    """Run the payload in a spawned child, enforcing a wall-clock timeout.

    Returns the worker's result dict, or `{"ok": False, "error_type":
    "Timeout"}` after killing the child. We use raw `multiprocessing` rather
    than `ProcessPoolExecutor` because a pool's `future.result(timeout=...)`
    gives up waiting but leaves the runaway worker alive and allocating -- and
    a runaway is precisely the case this exists to handle.
    """
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    proc = ctx.Process(target=_worker_entry, args=(q, payload), daemon=True)
    started = time.time()
    proc.start()
    try:
        try:
            result = q.get(timeout=timeout_s)
        except queue_mod.Empty:
            return {
                "ok": False,
                "error_type": "Timeout",
                "traceback": (
                    f"worker exceeded {timeout_s:.1f}s wall clock and was killed "
                    f"(pid {proc.pid})"
                ),
                "elapsed": time.time() - started,
            }
        result["elapsed"] = time.time() - started
        return result
    finally:
        if proc.is_alive():
            proc.terminate()
            proc.join(timeout=5)
            if proc.is_alive():  # pragma: no cover - terminate almost always wins
                proc.kill()
                proc.join(timeout=5)
        else:
            proc.join(timeout=5)
        # A child killed mid-write can leave the queue's feeder thread blocked.
        q.cancel_join_thread()
        q.close()


# ---------------------------------------------------------------------------
# Sampling and rank preparation
# ---------------------------------------------------------------------------


def sample_frame(frame: pl.DataFrame, sample_rows: int | None) -> pl.DataFrame:
    """Take the sample every downstream stage must agree on.

    `head`, not a random sample. Two reasons: it is deterministic, and it
    preserves time ordering, which the temporal leakage check depends on. A
    random sample of a time-sorted frame is still time-sorted, but a random
    sample breaks `time_since_prev_by` semantics -- the gap to the previous
    row in the sample is not the gap to the previous real event.
    """
    if sample_rows is None or sample_rows <= 0 or frame.height <= sample_rows:
        return frame
    return frame.head(sample_rows)


def _to_float_array(s: pl.Series) -> np.ndarray:
    """Numeric view of a series with nulls and non-finite values as NaN."""
    if s.dtype == pl.Boolean:
        s = s.cast(pl.Int8)
    if not s.dtype.is_numeric():
        raise TypeError(f"not numeric: {s.dtype}")
    a = s.cast(pl.Float64).to_numpy(allow_copy=True).astype(np.float64, copy=False)
    a = np.where(np.isfinite(a), a, np.nan)
    return a


def _rank(a: np.ndarray) -> np.ndarray:
    """Average ranks of the non-NaN entries; NaN stays NaN.

    Average (not ordinal) ranks matter here: IEEE-CIS columns like `C3` are
    90% zeros, and ordinal ranking would impose an arbitrary order on the ties
    and manufacture correlations that are not there.
    """
    out = np.full(a.shape, np.nan, dtype=np.float64)
    m = ~np.isnan(a)
    if not m.any():
        return out
    vals = a[m]
    try:
        from scipy.stats import rankdata  # type: ignore

        out[m] = rankdata(vals, method="average")
    except Exception:  # pragma: no cover - scipy ships with sklearn
        order = np.argsort(vals, kind="stable")
        r = np.empty(vals.shape, dtype=np.float64)
        r[order] = np.arange(1, vals.size + 1, dtype=np.float64)
        out[m] = r
    return out


def _corr(x: np.ndarray, y: np.ndarray) -> float:
    """Pearson correlation over jointly non-NaN rows; NaN if undefined."""
    m = ~np.isnan(x) & ~np.isnan(y)
    n = int(m.sum())
    if n < _MIN_CORR_ROWS:
        return float("nan")
    xv, yv = x[m], y[m]
    xv = xv - xv.mean()
    yv = yv - yv.mean()
    dx = float(np.sqrt((xv * xv).sum()))
    dy = float(np.sqrt((yv * yv).sum()))
    if dx == 0.0 or dy == 0.0:  # one side is constant on the shared rows
        return float("nan")
    return float((xv * yv).sum() / (dx * dy))


@dataclass
class BaseRanks:
    """Pre-ranked existing columns, so dedup is one pass instead of N.

    Building this is the expensive half of duplicate detection (one rank per
    column). The orchestrator should build it once per dataset sample and pass
    it to every `execute_candidate` call.
    """

    names: list[str] = field(default_factory=list)
    ranks: dict[str, np.ndarray] = field(default_factory=dict)
    n_rows: int = 0

    def add(self, name: str, values: np.ndarray) -> None:
        if name not in self.ranks:
            self.names.append(name)
        self.ranks[name] = values


def prepare_base_ranks(
    frame: pl.DataFrame,
    spec: DatasetSpec | None = None,
    n_rows: int = 10_000,
    exclude: Sequence[str] = (),
) -> BaseRanks:
    """Rank the numeric columns a candidate could be a duplicate of.

    Non-numeric columns are skipped: a rank correlation against a string
    column is not defined, and any encoding we invented for it would be a
    modelling choice smuggled into a validator.
    """
    sub = frame.head(n_rows) if frame.height > n_rows else frame
    drop = set(exclude)
    if spec is not None:
        drop.add(spec.target)
        drop.update(spec.id_cols)
        allowed = set(spec.usable_columns())
        if spec.time_col:
            allowed.add(spec.time_col)
        cols = [c for c in sub.columns if c in allowed and c not in drop]
    else:
        cols = [c for c in sub.columns if c not in drop]

    br = BaseRanks(n_rows=sub.height)
    for name in cols:
        s = sub.get_column(name)
        if not (s.dtype.is_numeric() or s.dtype == pl.Boolean):
            continue
        try:
            br.add(name, _rank(_to_float_array(s)))
        except Exception:  # pragma: no cover - defensive
            continue
    return br


# ---------------------------------------------------------------------------
# Profiling
# ---------------------------------------------------------------------------


def _profile(series: pl.Series) -> dict[str, Any]:
    """Cheap descriptive stats. Non-numeric outputs get null moments."""
    n = series.len()
    n_null = int(series.null_count())
    stats: dict[str, Any] = {
        "dtype": str(series.dtype),
        "n_rows": n,
        "null_rate": (n_null / n) if n else 1.0,
        "n_unique": int(series.drop_nulls().n_unique()),
    }
    non_null = series.drop_nulls()
    if series.dtype.is_numeric() or series.dtype == pl.Boolean:
        s = non_null.cast(pl.Float64) if non_null.len() else non_null
        finite = s.filter(s.is_finite()) if s.len() else s
        stats["n_non_finite"] = int(s.len() - finite.len()) if s.len() else 0
        if finite.len():
            stats["mean"] = float(finite.mean())
            std = finite.std()
            stats["std"] = float(std) if std is not None else 0.0
            stats["min"] = float(finite.min())
            stats["max"] = float(finite.max())
        else:
            stats.update(mean=None, std=None, min=None, max=None)
    else:
        stats.update(mean=None, std=None, min=None, max=None, n_non_finite=0)

    # Modal share drives the near-constant rejection.
    if non_null.len():
        vc = non_null.value_counts(sort=True)
        top = vc.row(0)
        stats["top_value"] = str(top[0])
        stats["top_share"] = float(top[1]) / non_null.len()
    else:
        stats["top_value"] = None
        stats["top_share"] = 0.0
    return stats


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def execute_candidate(
    candidate: FeatureCandidate,
    frame: pl.DataFrame,
    spec: DatasetSpec,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    sample_rows: int = DEFAULT_SAMPLE_ROWS,
    *,
    accepted_columns: Mapping[str, pl.Series] | None = None,
    base_ranks: BaseRanks | None = None,
    dup_threshold: float = DUP_CORR_THRESHOLD,
    dup_sample_rows: int = 10_000,
    use_subprocess: bool = True,
) -> tuple[FeatureCandidate, pl.Series | None]:
    """Run `candidate.expr` on a sample and profile the result.

    Returns `(candidate, column)`. `column` is the computed feature over
    `sample_frame(frame, sample_rows)` and is `None` whenever the candidate
    was rejected. Callers that go on to `check_leakage` must pass that same
    sampled frame -- use `sample_frame()` so the row counts line up.

    `accepted_columns` maps already-accepted feature names to their columns
    over the same sample, for DUPLICATE_OF_CANDIDATE. `base_ranks` is an
    optional pre-computed `BaseRanks` (see `prepare_base_ranks`); without it
    one is built per call, which is correct but wasteful in a loop.

    `use_subprocess=False` runs in-process. That is faster and much easier to
    debug, and it is what the tests use for the non-isolation assertions, but
    it gives up the timeout and the memory blast radius -- so it is not the
    default and the orchestrator should not use it.
    """
    sample = sample_frame(frame, sample_rows)

    try:
        cols = referenced_columns(candidate.expr)
    except SyntaxError as e:  # pragma: no cover - static stage caught this
        return candidate.reject(RejectReason.PARSE_ERROR, str(e)), None

    missing = [c for c in cols if c not in sample.columns]
    if missing:
        return (
            candidate.reject(
                RejectReason.UNKNOWN_COLUMN,
                f"columns absent from the frame: {missing}",
            ),
            None,
        )

    buf = io.BytesIO()
    sample.select(cols).write_ipc(buf)
    payload = {
        "ipc": buf.getvalue(),
        "expr": candidate.expr,
        "columns": cols,
        "time_col": spec.time_col,
    }
    if "_sleep_seconds" in candidate.stats:  # test hook, see module docstring
        payload["_sleep_seconds"] = candidate.stats["_sleep_seconds"]

    t0 = time.time()
    if use_subprocess:
        result = _run_isolated(payload, timeout_s)
    else:
        result = _execute_payload(payload)
        result["elapsed"] = time.time() - t0

    candidate.stats["exec_seconds"] = round(float(result.get("elapsed", 0.0)), 4)

    if not result.get("ok"):
        err = result.get("error_type", "Exception")
        tb = result.get("traceback", "")
        if err == "Timeout":
            return (
                candidate.reject(
                    RejectReason.TIMEOUT,
                    f"exceeded {timeout_s:.1f}s on a {sample.height}-row sample. {tb}",
                ),
                None,
            )
        if err == "MemoryError":
            return candidate.reject(RejectReason.MEMORY_LIMIT, tb), None
        # The traceback, not str(e). This is the learning signal.
        return candidate.reject(RejectReason.RUNTIME_ERROR, tb), None

    try:
        out = pl.read_ipc(io.BytesIO(result["ipc"]))
    except Exception as e:  # pragma: no cover - defensive
        return (
            candidate.reject(
                RejectReason.RUNTIME_ERROR, f"could not read worker output: {e!r}"
            ),
            None,
        )
    column = out.get_column(FEATURE_COL)

    if column.len() != sample.height:
        # An aggregation that collapsed rows is not a feature; it cannot be
        # joined back onto the design matrix.
        return (
            candidate.reject(
                RejectReason.RUNTIME_ERROR,
                f"expression produced {column.len()} rows for a "
                f"{sample.height}-row frame; features must be row-aligned",
            ),
            None,
        )

    candidate.stats.update(_profile(column))

    # -- degeneracy --------------------------------------------------------
    if candidate.stats["null_rate"] >= 1.0:
        return candidate.reject(RejectReason.ALL_NULL, "every value is null"), None

    if candidate.stats["n_unique"] <= 1:
        return (
            candidate.reject(
                RejectReason.CONSTANT,
                f"only {candidate.stats['n_unique']} distinct non-null value "
                f"({candidate.stats.get('top_value')!r})",
            ),
            None,
        )

    if candidate.stats["top_share"] >= NEAR_CONSTANT_SHARE:
        return (
            candidate.reject(
                RejectReason.CONSTANT,
                f"near-constant: value {candidate.stats['top_value']!r} covers "
                f"{candidate.stats['top_share']:.5f} of non-null rows "
                f"(threshold {NEAR_CONSTANT_SHARE})",
            ),
            None,
        )

    # -- duplicates --------------------------------------------------------
    rejection, meta = _duplicate_check(
        column,
        sample,
        spec,
        accepted_columns=accepted_columns,
        base_ranks=base_ranks,
        dup_threshold=dup_threshold,
        dup_sample_rows=dup_sample_rows,
    )
    candidate.stats.update(meta)
    if rejection is not None:
        reason, detail = rejection
        return candidate.reject(reason, detail), None

    return candidate.advance(Stage.EXECUTED), column


def _duplicate_check(
    column: pl.Series,
    sample: pl.DataFrame,
    spec: DatasetSpec,
    *,
    accepted_columns: Mapping[str, pl.Series] | None,
    base_ranks: BaseRanks | None,
    dup_threshold: float,
    dup_sample_rows: int,
) -> tuple[tuple[RejectReason, str] | None, dict[str, Any]]:
    """Rank-correlate the new column against base and accepted columns.

    Returns `(rejection_or_None, stats)`. The stats are recorded either way --
    knowing that an accepted feature sits at 0.97 rank correlation with `C13`
    is useful context for the critic even when it clears the bar.
    """
    if not (column.dtype.is_numeric() or column.dtype == pl.Boolean):
        # Composite keys (`combine`) are Utf8. Cardinality, not correlation,
        # is the meaningful comparison for them and it is the scorer's job.
        return None, {"dup_check": "skipped_non_numeric"}

    n = min(dup_sample_rows, column.len())
    try:
        cand = _rank(_to_float_array(column.head(n)))
    except TypeError:  # pragma: no cover - guarded above
        return None, {"dup_check": "skipped_non_numeric"}

    if base_ranks is None:
        base_ranks = prepare_base_ranks(sample, spec, n_rows=n)

    best_name, best_r = None, 0.0
    for name in base_ranks.names:
        other = base_ranks.ranks[name]
        m = min(cand.size, other.size)
        r = _corr(cand[:m], other[:m])
        if np.isnan(r):
            continue
        if abs(r) > abs(best_r):
            best_name, best_r = name, r
    meta: dict[str, Any] = {
        "max_base_rank_corr": round(float(best_r), 6),
        "max_base_rank_corr_col": best_name,
    }
    if best_name is not None and abs(best_r) >= dup_threshold:
        return (
            (
                RejectReason.DUPLICATE_OF_EXISTING,
                f"rank correlation {best_r:+.6f} with existing column "
                f"{best_name!r} (threshold {dup_threshold}); the model already "
                "has this information",
            ),
            meta,
        )

    if accepted_columns:
        a_name, a_r = None, 0.0
        for name, series in accepted_columns.items():
            try:
                other = _rank(_to_float_array(series.head(n)))
            except TypeError:
                continue
            m = min(cand.size, other.size)
            r = _corr(cand[:m], other[:m])
            if not np.isnan(r) and abs(r) > abs(a_r):
                a_name, a_r = name, r
        meta["max_accepted_rank_corr"] = round(float(a_r), 6)
        meta["max_accepted_rank_corr_col"] = a_name
        if a_name is not None and abs(a_r) >= dup_threshold:
            return (
                (
                    RejectReason.DUPLICATE_OF_CANDIDATE,
                    f"rank correlation {a_r:+.6f} with already-accepted feature "
                    f"{a_name!r} (threshold {dup_threshold})",
                ),
                meta,
            )

    return None, meta
