"""Candidate validation: kill bad features cheaply, catch leakage always.

Three stages, run in order, each strictly more expensive than the last:

    static   -- AST only, microseconds, no data touched
    dynamic  -- execute on a sample in a child process, seconds
    leakage  -- target/temporal checks on the executed column

The orchestrator normally calls `validate_pipeline`, which chains all three
and short-circuits on the first rejection. The individual entry points are
public because the loop sometimes wants to static-check a large batch of
proposals before deciding which ones to spend execution budget on.

Typical use::

    from afd.validate import prepare_base_ranks, sample_frame, validate_pipeline

    sample = sample_frame(frame, 50_000)
    ranks = prepare_base_ranks(sample, spec)          # once per dataset
    cand, col = validate_pipeline(cand, sample, spec, base_ranks=ranks)
    if cand.alive:
        ...                                           # hand `col` to the scorer
"""

from __future__ import annotations

import polars as pl

from ..contracts import DatasetSpec, FeatureCandidate
from .dynamic import (
    DEFAULT_SAMPLE_ROWS,
    DEFAULT_TIMEOUT_S,
    DUP_CORR_THRESHOLD,
    NEAR_CONSTANT_SHARE,
    BaseRanks,
    execute_candidate,
    prepare_base_ranks,
    sample_frame,
)
from .leakage import (
    AUC_LEAKAGE_THRESHOLD,
    TARGET_CORR_THRESHOLD,
    check_leakage,
    future_information_test,
    solo_auc,
)
from .static import estimate_cost, referenced_columns, validate_static

__all__ = [
    "validate_static",
    "estimate_cost",
    "referenced_columns",
    "execute_candidate",
    "sample_frame",
    "prepare_base_ranks",
    "BaseRanks",
    "check_leakage",
    "future_information_test",
    "solo_auc",
    "validate_pipeline",
    "DEFAULT_SAMPLE_ROWS",
    "DEFAULT_TIMEOUT_S",
    "DUP_CORR_THRESHOLD",
    "NEAR_CONSTANT_SHARE",
    "AUC_LEAKAGE_THRESHOLD",
    "TARGET_CORR_THRESHOLD",
]


def validate_pipeline(
    candidate: FeatureCandidate,
    frame: pl.DataFrame,
    spec: DatasetSpec,
    **kwargs,
) -> tuple[FeatureCandidate, pl.Series | None]:
    """Run static -> dynamic -> leakage, stopping at the first rejection.

    `frame` should already be the sample (call `sample_frame` once and reuse
    it) so that the executed column and the leakage checks see identical rows.
    Extra keyword arguments are routed to the stage that accepts them.

    Returns `(candidate, column)`; `column` is None for any rejected candidate.
    """
    exec_keys = {
        "timeout_s",
        "sample_rows",
        "accepted_columns",
        "base_ranks",
        "dup_threshold",
        "dup_sample_rows",
        "use_subprocess",
    }
    leak_keys = {
        "auc_threshold",
        "corr_threshold",
        "run_future_test",
        "n_folds",
        "target",
    }
    unknown = set(kwargs) - exec_keys - leak_keys
    if unknown:
        raise TypeError(f"unexpected keyword arguments: {sorted(unknown)}")

    exec_kwargs = {k: v for k, v in kwargs.items() if k in exec_keys}
    leak_kwargs = {k: v for k, v in kwargs.items() if k in leak_keys}
    target = leak_kwargs.pop("target", None)

    # The sample is fixed by the caller; do not re-sample inside the stage.
    exec_kwargs.setdefault("sample_rows", 0)

    validate_static(candidate, spec)
    if not candidate.alive:
        return candidate, None

    candidate, column = execute_candidate(candidate, frame, spec, **exec_kwargs)
    if not candidate.alive or column is None:
        return candidate, None

    candidate = check_leakage(candidate, column, frame, target, spec, **leak_kwargs)
    return candidate, (column if candidate.alive else None)
