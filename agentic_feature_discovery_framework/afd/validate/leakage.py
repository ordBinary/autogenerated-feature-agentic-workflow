"""Leakage checks: the stage that decides whether the result is real.

Everything upstream of here removes candidates that are broken. This module
removes candidates that look *too good*, which is a harder thing to do because
it means throwing away the results a discovery loop most wants to report.

Two families of check.

TARGET LEAKAGE
--------------
A single feature that scores 0.95+ AUC on IEEE-CIS is not a discovery. The
dataset is 3.5% positive; the best published single-model solutions land around
0.94-0.96 AUC using hundreds of features and heavy client-identity engineering.
A lone expression beating that has, in overwhelming probability, one of three
bugs behind it: the target got into the expression, the target got into a
column the expression reads, or the frame passed to the checker is not the
frame the feature was computed on. So the default posture is inverted from the
usual one: a very high solo AUC is *evidence of a bug*, and the burden of proof
is on the feature.

The threshold is configurable (`auc_threshold`) precisely because it is a
judgement call and not a law of nature. On a dataset with a genuinely strong
single predictor, 0.95 would be wrong. It is right here.

Note that the DSL cannot express target encoding at all (no op in the registry
takes the target as an argument, and `validate_static` rejects the target by
name), so this check is a backstop against leakage arriving through the *data*
-- a column that is a post-hoc artefact of the label -- rather than through the
expression. That is the failure mode a static check cannot see.

TEMPORAL LEAKAGE
----------------
Two distinct things, deliberately handled differently.

*Ordering* is a hard error. `time_since_prev_by` compiles to `shift(1).over(g)`,
which is only backward-looking if the frame is sorted ascending by time. On an
unsorted frame the same expression silently reads the future. There is no
methodological debate here: it is wrong, and it is a rejection.

*Full-data aggregation* is a warning, not a rejection, and this is the most
arguable decision in the validator. `count_by(card1)` computed over the whole
training frame uses rows that, at prediction time for any given transaction,
had not happened yet. Strictly, that is future information. In practice nearly
every published IEEE-CIS solution computes exactly these aggregations over the
full train+test frame, and treats it as a property of the competition setup
rather than a bug -- the test set is fully available offline, so the counts are
computable at scoring time.

We could reject those features and be methodologically pure while producing a
loop that cannot find the features the dataset is known to reward. We could
accept them silently and publish numbers that will not survive a rolling
deployment. We do neither: `future_information_test` recomputes the feature on
data truncated at each fold boundary, measures how much it changes, and records
the result on `candidate.stats["future_information"]` with severity `warning`.
The feature proceeds; the reader is told. `cum_count_by` scores 0.0 on this test
and `count_by` scores ~1.0, which makes the distinction concrete rather than
rhetorical.

Anyone reporting results from this framework should quote the warning count
alongside the AUC. That is the whole point of making it visible.
"""

from __future__ import annotations

import ast
from typing import Any, Sequence

import numpy as np
import polars as pl

from ..contracts import DatasetSpec, FeatureCandidate, RejectReason, Stage
from ..dsl import GROUP_OPS, OPS, TEMPORAL_OPS, compile_expr
from .dynamic import FEATURE_COL, _corr, _rank, _to_float_array
from .static import referenced_columns

__all__ = [
    "check_leakage",
    "future_information_test",
    "solo_auc",
    "expression_ops",
    "AUC_LEAKAGE_THRESHOLD",
    "TARGET_CORR_THRESHOLD",
    "FUTURE_INFO_FRAC_THRESHOLD",
]

# See module docstring. 0.95 on a 3.5%-positive fraud dataset is a bug signal.
AUC_LEAKAGE_THRESHOLD = 0.95

# Near-perfect rank correlation with the target. For a binary target this is
# closely related to AUC (rho is an affine function of AUC), so it rarely fires
# independently -- it exists to cover the cases where AUC is skipped, and
# because a monotone relationship this tight is worth naming explicitly.
TARGET_CORR_THRESHOLD = 0.95

# Share of rows whose value changes when the feature is recomputed on truncated
# data, above which we raise the future-information warning.
FUTURE_INFO_FRAC_THRESHOLD = 1e-3

_MIN_AUC_ROWS = 100


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def expression_ops(expr: str) -> set[str]:
    """Names of registry ops called anywhere in `expr`."""
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError:
        return set()
    return {
        n.func.id
        for n in ast.walk(tree)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in OPS
    }


def _resolve_target(
    target: str | pl.Series | np.ndarray | Sequence[Any] | None,
    frame: pl.DataFrame,
    spec: DatasetSpec,
) -> np.ndarray:
    """Accept a column name, a Series, or an array. Return float64 with NaN nulls."""
    if target is None:
        target = spec.target
    if isinstance(target, str):
        if target not in frame.columns:
            raise ValueError(
                f"target column {target!r} is not in the frame passed to "
                "check_leakage; pass the target values explicitly"
            )
        target = frame.get_column(target)
    if isinstance(target, pl.Series):
        return _to_float_array(target)
    arr = np.asarray(target, dtype=np.float64)
    return np.where(np.isfinite(arr), arr, np.nan)


def solo_auc(x: np.ndarray, y: np.ndarray) -> tuple[float, int]:
    """AUC of a single feature against a binary target, direction-agnostic.

    Returns `(auc, n_rows_used)`; `auc` is NaN when undefined. Rows where
    either side is NaN are dropped rather than imputed -- imputing a null to
    the median would make the null pattern itself invisible, and the null
    pattern is separately checked by the caller.

    Direction-agnostic (`max(auc, 1 - auc)`) because a feature that is
    perfectly *inversely* predictive is exactly as leaky as one that is
    perfectly predictive.
    """
    m = ~np.isnan(x) & ~np.isnan(y)
    n = int(m.sum())
    if n < _MIN_AUC_ROWS:
        return float("nan"), n
    xv, yv = x[m], y[m]
    classes = np.unique(yv)
    if classes.size != 2:
        return float("nan"), n
    try:
        from sklearn.metrics import roc_auc_score

        auc = float(roc_auc_score(yv, xv))
    except Exception:  # pragma: no cover - sklearn is a hard dependency
        return float("nan"), n
    return max(auc, 1.0 - auc), n


def _is_sorted_ascending(frame: pl.DataFrame, time_col: str) -> tuple[bool, str]:
    s = frame.get_column(time_col)
    if s.null_count():
        return False, f"{time_col} contains {s.null_count()} nulls"
    if s.len() < 2:
        return True, ""
    diffs = s.cast(pl.Float64).diff().drop_nulls()
    n_back = int((diffs < 0).sum())
    if n_back == 0:
        return True, ""
    return False, f"{n_back} of {diffs.len()} row transitions move backwards in time"


# ---------------------------------------------------------------------------
# Future information
# ---------------------------------------------------------------------------


def future_information_test(
    expr: str,
    frame: pl.DataFrame,
    spec: DatasetSpec,
    full_column: pl.Series | None = None,
    n_folds: int = 3,
    rtol: float = 1e-9,
) -> dict[str, Any]:
    """Recompute `expr` on time-truncated prefixes and measure the drift.

    For each fold boundary `b` (row index, on a time-ordered frame), compute
    the feature using only rows `[0, b)` and compare against the first `b`
    values of the full-data computation. A causal feature is identical; a
    full-data aggregation is not.

    Returns a dict with `severity` in {"ok", "warning", "error"}, the fraction
    of rows that changed at each boundary, and the maximum across boundaries.
    Never raises: a failure to recompute is reported as severity "error" with
    the message, because this is a diagnostic and must not take down a
    candidate that has already executed cleanly.
    """
    report: dict[str, Any] = {
        "test": "future_information",
        "n_folds": n_folds,
        "severity": "ok",
        "boundaries": [],
        "frac_changed": [],
        "max_frac_changed": 0.0,
        "note": "",
    }
    try:
        cols = referenced_columns(expr)
        columns = set(cols)
        compiled = compile_expr(expr, columns, spec.time_col)
        if full_column is None:
            full_column = frame.select(compiled.alias(FEATURE_COL)).get_column(
                FEATURE_COL
            )

        n = frame.height
        bounds = [int(n * k / n_folds) for k in range(1, n_folds)]
        bounds = [b for b in bounds if b >= 10]
        if not bounds:
            report["note"] = "frame too small to truncate"
            return report

        for b in bounds:
            prefix = frame.head(b).select(compiled.alias(FEATURE_COL)).get_column(
                FEATURE_COL
            )
            frac = _frac_changed(full_column.head(b), prefix, rtol)
            report["boundaries"].append(b)
            report["frac_changed"].append(round(frac, 6))

        report["max_frac_changed"] = max(report["frac_changed"], default=0.0)
        if report["max_frac_changed"] > FUTURE_INFO_FRAC_THRESHOLD:
            report["severity"] = "warning"
            report["note"] = (
                "feature values change when computed on data truncated at the "
                "fold boundary, i.e. it aggregates over rows that are in the "
                "future relative to the row being scored. This is the standard "
                "IEEE-CIS convention and is not rejected, but any reported "
                "improvement is conditional on the full frame being available "
                "at scoring time."
            )
    except Exception as e:  # noqa: BLE001 - diagnostic must not throw
        report["severity"] = "error"
        report["note"] = f"{type(e).__name__}: {e}"
    return report


def _frac_changed(full: pl.Series, prefix: pl.Series, rtol: float) -> float:
    """Fraction of rows whose value differs between the two computations."""
    n = min(full.len(), prefix.len())
    if n == 0:
        return 0.0
    full, prefix = full.head(n), prefix.head(n)
    if full.dtype.is_numeric() and prefix.dtype.is_numeric():
        a = _to_float_array(full)
        b = _to_float_array(prefix)
        both_nan = np.isnan(a) & np.isnan(b)
        close = np.isclose(a, b, rtol=rtol, atol=0.0, equal_nan=False)
        same = both_nan | close
        return float((~same).sum()) / n
    a_s = full.cast(pl.Utf8).fill_null("\x00")
    b_s = prefix.cast(pl.Utf8).fill_null("\x00")
    return float((a_s != b_s).sum()) / n


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def check_leakage(
    candidate: FeatureCandidate,
    column: pl.Series,
    frame: pl.DataFrame,
    target: str | pl.Series | np.ndarray | None,
    spec: DatasetSpec,
    *,
    auc_threshold: float = AUC_LEAKAGE_THRESHOLD,
    corr_threshold: float = TARGET_CORR_THRESHOLD,
    run_future_test: bool = True,
    n_folds: int = 3,
) -> FeatureCandidate:
    """Final gate before scoring. Advances to `Stage.VALIDATED` when clean.

    `column` must be the feature computed over `frame` -- same rows, same
    order (see `afd.validate.dynamic.sample_frame`). A mismatch is a caller
    bug that would silently produce meaningless correlations, so it raises
    rather than rejecting the candidate.

    `target` may be a column name, a polars Series, or an array; `None` means
    `spec.target`, looked up in `frame`.
    """
    if column.len() != frame.height:
        raise ValueError(
            f"column has {column.len()} rows but frame has {frame.height}; "
            "check_leakage must be given the same sample execute_candidate used"
        )

    ops_used = expression_ops(candidate.expr)

    # -- temporal ordering: hard error ------------------------------------
    temporal_used = sorted(ops_used & TEMPORAL_OPS)
    if temporal_used:
        if not spec.time_col:
            return candidate.reject(
                RejectReason.TEMPORAL_LEAKAGE,
                f"expression uses backward-looking op(s) {temporal_used} but the "
                "dataset spec declares no time column, so 'previous row' is "
                "undefined and the shift reads arbitrary rows",
            )
        if spec.time_col not in frame.columns:
            return candidate.reject(
                RejectReason.TEMPORAL_LEAKAGE,
                f"time column {spec.time_col!r} absent from the frame; cannot "
                f"prove ordering for {temporal_used}",
            )
        ok, why = _is_sorted_ascending(frame, spec.time_col)
        candidate.stats["time_sorted"] = ok
        if not ok:
            return candidate.reject(
                RejectReason.TEMPORAL_LEAKAGE,
                f"op(s) {temporal_used} are only backward-looking on a frame "
                f"sorted ascending by {spec.time_col}, but {why}. As computed, "
                "this feature can see the future.",
            )

    # -- target leakage ----------------------------------------------------
    y = _resolve_target(target, frame, spec)
    leak = _target_leakage_report(column, y, auc_threshold, corr_threshold)
    candidate.stats.update(leak)

    if leak.get("target_leak_fired"):
        return candidate.reject(
            RejectReason.TARGET_LEAKAGE, leak["target_leak_detail"]
        )

    # -- future information: visible warning, not a rejection --------------
    group_used = sorted(ops_used & GROUP_OPS)
    if run_future_test and group_used:
        report = future_information_test(
            candidate.expr, frame, spec, full_column=column, n_folds=n_folds
        )
        report["ops"] = group_used
        candidate.stats["future_information"] = report
        if report["severity"] == "warning":
            warnings = candidate.stats.setdefault("warnings", [])
            warnings.append(
                f"future_information: {report['max_frac_changed']:.3f} of rows "
                f"change under truncation (ops {group_used})"
            )

    return candidate.advance(Stage.VALIDATED)


def _target_leakage_report(
    column: pl.Series,
    y: np.ndarray,
    auc_threshold: float,
    corr_threshold: float,
) -> dict[str, Any]:
    """Compute solo AUC, rank correlation, and the null-pattern AUC."""
    out: dict[str, Any] = {
        "solo_auc": None,
        "target_rank_corr": None,
        "null_pattern_auc": None,
        "target_leak_fired": False,
        "target_leak_detail": "",
    }

    numeric = column.dtype.is_numeric() or column.dtype == pl.Boolean
    if numeric:
        x = _to_float_array(column)
        auc, n_used = solo_auc(x, y)
        out["solo_auc"] = None if np.isnan(auc) else round(auc, 6)
        out["solo_auc_rows"] = n_used

        rho = _corr(_rank(x), _rank(y))
        out["target_rank_corr"] = None if np.isnan(rho) else round(float(rho), 6)

        if not np.isnan(auc) and auc >= auc_threshold:
            out["target_leak_fired"] = True
            out["target_leak_detail"] = (
                f"solo AUC {auc:.4f} on {n_used} rows is at or above the "
                f"leakage threshold {auc_threshold}. On this dataset a single "
                "expression scoring that high is far more likely to be a bug "
                "(target contamination in a source column, or a misaligned "
                "frame) than a discovery. Rejected as suspected leakage; "
                "raise auc_threshold explicitly if you have verified it."
            )
        elif not np.isnan(rho) and abs(rho) >= corr_threshold:
            out["target_leak_fired"] = True
            out["target_leak_detail"] = (
                f"rank correlation {rho:+.4f} with the target is at or above "
                f"the leakage threshold {corr_threshold}; a near-monotone "
                "relationship with the label is a contamination signature."
            )
    else:
        out["note"] = (
            f"solo AUC skipped: feature dtype {column.dtype} is not numeric "
            "(composite keys are evaluated by the scorer, not here)"
        )

    # The null *pattern* can leak even when the values do not -- e.g. a column
    # only populated for reviewed (and therefore disproportionately fraudulent)
    # transactions.
    nulls = column.is_null().cast(pl.Int8)
    if 0 < int(nulls.sum()) < nulls.len():
        n_auc, n_rows = solo_auc(_to_float_array(nulls), y)
        out["null_pattern_auc"] = None if np.isnan(n_auc) else round(n_auc, 6)
        if not out["target_leak_fired"] and not np.isnan(n_auc) and n_auc >= auc_threshold:
            out["target_leak_fired"] = True
            out["target_leak_detail"] = (
                f"the feature's null pattern alone scores {n_auc:.4f} AUC on "
                f"{n_rows} rows. The values may be fine; missingness is "
                "carrying the label."
            )
    return out
