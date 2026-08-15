"""Shared data contracts for the feature-discovery loop.

Every agent in the loop reads and writes these types and nothing else. If a
change to the loop requires a new field here, that is a signal the change is
architectural and deserves discussion -- which is the point of centralising it.

Stdlib dataclasses only, deliberately: this package must import on a bare
Python install so that a reviewer can read a run manifest without recreating
our environment.
"""

from __future__ import annotations

import hashlib
import json
import time
import uuid
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class Stage(str, Enum):
    """Where a candidate got to. Ordered: a candidate only moves forward."""

    PROPOSED = "proposed"
    PARSED = "parsed"
    STATIC_OK = "static_ok"
    EXECUTED = "executed"
    VALIDATED = "validated"
    EVALUATED = "evaluated"
    ACCEPTED = "accepted"
    REJECTED = "rejected"


class RejectReason(str, Enum):
    """Why a candidate died.

    These are the learning signal. Every rejection must carry one of these plus
    a human-readable detail string, because `failed_features.json` full of bare
    names teaches the planner nothing.
    """

    PARSE_ERROR = "parse_error"
    DISALLOWED_SYNTAX = "disallowed_syntax"
    UNKNOWN_COLUMN = "unknown_column"
    TARGET_REFERENCE = "target_reference"
    RUNTIME_ERROR = "runtime_error"
    TIMEOUT = "timeout"
    MEMORY_LIMIT = "memory_limit"
    ALL_NULL = "all_null"
    CONSTANT = "constant"
    DUPLICATE_OF_EXISTING = "duplicate_of_existing"
    DUPLICATE_OF_CANDIDATE = "duplicate_of_candidate"
    TEMPORAL_LEAKAGE = "temporal_leakage"
    TARGET_LEAKAGE = "target_leakage"
    NO_LIFT = "no_lift"
    BUDGET_EXHAUSTED = "budget_exhausted"


class Verdict(str, Enum):
    """Evaluator's call on a candidate, after noise is accounted for."""

    STRONG = "strong"  # delta > accept_threshold, and > noise_band
    WEAK = "weak"  # positive but inside the noise band
    NEUTRAL = "neutral"  # indistinguishable from zero
    HARMFUL = "harmful"  # reliably negative


# ---------------------------------------------------------------------------
# Feature candidate
# ---------------------------------------------------------------------------


@dataclass
class FeatureCandidate:
    """One proposed feature, from hypothesis through to verdict.

    `expr` is the single source of truth for what the feature *is*. It is a
    restricted Python expression (see afd.validate.static for the grammar),
    not free-form code, so that it can be statically checked, canonicalised
    and deduplicated. `hypothesis` is prose and carries no execution weight --
    it exists so a human (and the critic) can judge whether the loop is
    reasoning or pattern-matching.
    """

    expr: str
    hypothesis: str = ""
    name: str = ""

    # Provenance -- who proposed this and on what basis.
    proposed_by: str = "unknown"  # agent id, e.g. "planner.template.v1"
    iteration: int = 0
    parent_id: str | None = None  # set when a critic refines an earlier feature
    inspired_by: list[str] = field(default_factory=list)  # memory record ids

    # Lifecycle
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    stage: Stage = Stage.PROPOSED
    reject_reason: RejectReason | None = None
    reject_detail: str = ""

    # Filled in as the candidate moves through the pipeline.
    canonical: str = ""  # set by validate.static; the dedup key source
    stats: dict[str, Any] = field(default_factory=dict)  # nunique, null_rate...
    evaluation: "EvalResult | None" = None

    created_at: float = field(default_factory=time.time)

    # -- derived -----------------------------------------------------------

    @property
    def fingerprint(self) -> str:
        """Stable dedup key.

        Derived from the *canonical* form, not the raw expression, so that
        `a/b` and `a / b` and `(a)/(b)` collapse to one record. Falls back to
        the raw expression before canonicalisation has run, which is correct
        but weaker -- callers should dedup after static validation.
        """
        basis = self.canonical or self.expr
        return hashlib.sha1(basis.encode("utf-8")).hexdigest()[:16]

    @property
    def alive(self) -> bool:
        return self.reject_reason is None and self.stage is not Stage.REJECTED

    # -- transitions -------------------------------------------------------

    def reject(self, reason: RejectReason, detail: str = "") -> "FeatureCandidate":
        """Mark dead. Returns self so it can be used in a return statement."""
        self.stage = Stage.REJECTED
        self.reject_reason = reason
        self.reject_detail = detail[:2000]  # tracebacks can be enormous
        return self

    def advance(self, stage: Stage) -> "FeatureCandidate":
        if not self.alive:
            raise ValueError(f"cannot advance rejected candidate {self.id}")
        self.stage = stage
        return self

    # -- serialisation -----------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["stage"] = self.stage.value
        d["reject_reason"] = self.reject_reason.value if self.reject_reason else None
        d["fingerprint"] = self.fingerprint
        if self.evaluation is not None:
            d["evaluation"] = self.evaluation.to_dict()
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "FeatureCandidate":
        d = dict(d)
        d.pop("fingerprint", None)
        d["stage"] = Stage(d.get("stage", "proposed"))
        rr = d.get("reject_reason")
        d["reject_reason"] = RejectReason(rr) if rr else None
        ev = d.get("evaluation")
        d["evaluation"] = EvalResult.from_dict(ev) if ev else None
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in d.items() if k in known})


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


@dataclass
class FoldScore:
    """One (fold, seed) measurement. Kept raw so variance can be recomputed.

    `baseline` and `with_feature` hold the metric that is driving the accept
    gate. The two dicts hold every metric the fit was scored on, the driving
    one included. The duplication is deliberate: the pair of floats is what
    every consumer reads, and the dicts are what makes a finished run
    re-readable under a metric that was not the gate at the time.
    """

    fold: int
    seed: int
    baseline: float
    with_feature: float
    baseline_metrics: dict[str, float] = field(default_factory=dict)
    with_feature_metrics: dict[str, float] = field(default_factory=dict)

    @property
    def delta(self) -> float:
        return self.with_feature - self.baseline


@dataclass
class EvalResult:
    """The evaluator's output, with uncertainty attached.

    A single delta number is the thing that makes automated feature discovery
    untrustworthy: on IEEE-CIS a +0.0008 AUC move is indistinguishable from
    reseeding the model. So every result carries `delta_std` and the
    `noise_band` measured from null features on the *same* folds, and the
    verdict is a function of both.
    """

    metric: str = "auc"
    n_folds: int = 0
    n_seeds: int = 0

    baseline_mean: float = 0.0
    with_feature_mean: float = 0.0
    delta_mean: float = 0.0
    delta_std: float = 0.0

    # Measured empirically by scoring known-worthless features. A candidate
    # must clear this to count, no matter how good delta_mean looks.
    noise_band: float = 0.0

    verdict: Verdict = Verdict.NEUTRAL
    fold_scores: list[FoldScore] = field(default_factory=list)

    # Cost accounting -- an accepted feature that costs 40 min of fit time is
    # not free, and the loop needs to know that to spend its budget.
    fit_seconds: float = 0.0

    # Set only when the feature is carried into the final held-out scoring.
    holdout_delta: float | None = None

    @property
    def snr(self) -> float:
        """Signal-to-noise. |delta| in units of its own standard error."""
        n = max(len(self.fold_scores), 1)
        se = self.delta_std / (n**0.5) if self.delta_std > 0 else 0.0
        return abs(self.delta_mean) / se if se > 0 else 0.0

    def summary_for(self, metric: str) -> dict[str, float] | None:
        """The same delta arithmetic, read on a metric that was not the gate.

        Derived from `fold_scores` rather than stored, so a secondary metric
        cannot drift away from the measurements it came from. Returns None if
        the fits were never scored on that metric -- which is the case for any
        run recorded before the harness measured more than one.
        """
        pairs = [
            (fs.baseline_metrics[metric], fs.with_feature_metrics[metric])
            for fs in self.fold_scores
            if metric in fs.baseline_metrics and metric in fs.with_feature_metrics
        ]
        if not pairs:
            return None
        deltas = [w - b for b, w in pairs]
        n = len(deltas)
        mean = sum(deltas) / n
        if n > 1:
            var = sum((d - mean) ** 2 for d in deltas) / (n - 1)
            std = var**0.5
        else:
            std = 0.0
        se = std / (n**0.5) if std > 0 else 0.0
        return {
            "baseline_mean": sum(b for b, _ in pairs) / n,
            "with_feature_mean": sum(w for _, w in pairs) / n,
            "delta_mean": mean,
            "delta_std": std,
            "snr": abs(mean) / se if se > 0 else 0.0,
        }

    def all_metrics(self) -> list[str]:
        for fs in self.fold_scores:
            if fs.baseline_metrics:
                return sorted(fs.baseline_metrics)
        return [self.metric]

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["metric"] = self.metric
        d["verdict"] = self.verdict.value
        d["snr"] = self.snr
        # Every metric the fits were scored on, the gate metric included. This
        # is what makes a run re-readable later without re-running it.
        d["metrics"] = {
            m: s for m in self.all_metrics() if (s := self.summary_for(m)) is not None
        }
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "EvalResult":
        d = dict(d)
        d.pop("snr", None)
        d.pop("metrics", None)  # derived from fold_scores; never read back in
        d["verdict"] = Verdict(d.get("verdict", "neutral"))
        d["fold_scores"] = [FoldScore(**f) for f in d.get("fold_scores", [])]
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in d.items() if k in known})


# ---------------------------------------------------------------------------
# Budget and run state
# ---------------------------------------------------------------------------


@dataclass
class Budget:
    """Hard stops. The loop must not run 'until it converges'.

    Four axes, down from seven. The removed ones (max_candidates,
    max_accepted, max_llm_calls) never stopped a run in practice because
    max_evaluations always bound first: every candidate that survives
    screening costs one evaluation, and the planner makes one LLM call per
    iteration. They were ceilings on quantities that could not reach them.
    """

    max_iterations: int = 10
    max_evaluations: int = 200  # model fits are the expensive resource
    max_seconds: float = 3600.0
    patience_iterations: int = 3  # iterations with zero acceptances before halt


@dataclass
class RunState:
    """Everything the loop knows, passed between agents.

    This is the only mutable object shared across agents. Agents receive it,
    read what they need, and return new candidates or verdicts; the
    orchestrator is the only writer of counters.
    """

    run_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    dataset: str = ""
    target: str = ""
    seed: int = 0

    iteration: int = 0
    started_at: float = field(default_factory=time.time)

    budget: Budget = field(default_factory=Budget)

    # Counters -- checked against budget.
    n_candidates: int = 0
    n_evaluations: int = 0
    n_llm_calls: int = 0
    iterations_without_acceptance: int = 0

    # Accepted features, in acceptance order. This is the deliverable.
    accepted: list[FeatureCandidate] = field(default_factory=list)

    # Fingerprints seen this run, to avoid re-evaluating within a single run.
    seen_fingerprints: set[str] = field(default_factory=set)
    # The same set keyed by canonical expression string. The planner works in
    # canonical strings and never computes fingerprints, so it needs its own
    # view; keeping both avoids a silent no-op dedup check on one side.
    seen_canonical: set[str] = field(default_factory=set)

    # Free-form notes from the critic, fed back to the planner next iteration.
    critique: list[str] = field(default_factory=list)

    @property
    def elapsed(self) -> float:
        return time.time() - self.started_at

    def resource_exhausted(self) -> str | None:
        """Consumable resources only -- no iteration or patience axes.

        This is the check to use *inside* an iteration. Using the full
        `budget_exhausted` there causes an off-by-one: the orchestrator
        increments `iteration` before processing, so on the final iteration
        the `max_iterations` axis reports exhausted before any candidate has
        been processed and the iteration silently does nothing.
        """
        b = self.budget
        if self.n_evaluations >= b.max_evaluations:
            return "max_evaluations"
        if self.elapsed >= b.max_seconds:
            return "max_seconds"
        return None

    def budget_exhausted(self) -> str | None:
        """Return the name of the first exhausted budget axis, or None.

        Use between iterations. Within an iteration use `resource_exhausted`.
        """
        if self.iteration >= self.budget.max_iterations:
            return "max_iterations"
        if self.iterations_without_acceptance >= self.budget.patience_iterations:
            return "patience"
        return self.resource_exhausted()

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "dataset": self.dataset,
            "target": self.target,
            "seed": self.seed,
            "iteration": self.iteration,
            "elapsed": self.elapsed,
            "budget": asdict(self.budget),
            "n_candidates": self.n_candidates,
            "n_evaluations": self.n_evaluations,
            "n_llm_calls": self.n_llm_calls,
            "accepted": [c.to_dict() for c in self.accepted],
            "critique": self.critique,
        }


# ---------------------------------------------------------------------------
# Dataset description -- what the planner is allowed to see
# ---------------------------------------------------------------------------


@dataclass
class ColumnSpec:
    """One column, as the planner sees it.

    Deliberately excludes any target-conditioned statistic. If the planner can
    see per-column target correlations it will propose the top-correlated
    columns and the loop will look brilliant while having leaked the answer
    through the prompt.
    """

    name: str
    dtype: str  # "numeric" | "categorical" | "datetime" | "bool"
    n_unique: int = 0
    null_rate: float = 0.0
    sample_values: list[Any] = field(default_factory=list)
    role: str = "feature"  # "feature" | "id" | "time" | "target"

    @property
    def usable(self) -> bool:
        return self.role == "feature"


@dataclass
class DatasetSpec:
    """Schema-agent output: the loop's view of the data.

    `time_col` being set switches the whole pipeline into temporal mode --
    time-ordered folds, purged gaps, and an extra leakage check on any feature
    that aggregates across rows.
    """

    name: str
    target: str
    columns: list[ColumnSpec] = field(default_factory=list)
    time_col: str | None = None
    id_cols: list[str] = field(default_factory=list)
    n_rows: int = 0
    positive_rate: float = 0.0
    notes: str = ""

    @property
    def is_temporal(self) -> bool:
        return self.time_col is not None

    def usable_columns(self) -> list[str]:
        return [c.name for c in self.columns if c.usable]

    def by_name(self, name: str) -> ColumnSpec | None:
        for c in self.columns:
            if c.name == name:
                return c
        return None

    def numeric(self) -> list[str]:
        return [c.name for c in self.columns if c.usable and c.dtype == "numeric"]

    def categorical(self) -> list[str]:
        return [c.name for c in self.columns if c.usable and c.dtype == "categorical"]

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        return d

    def to_prompt_json(self, max_columns: int = 120) -> str:
        """Compact schema view for an LLM planner. Truncated on purpose."""
        cols = [c for c in self.columns if c.usable][:max_columns]
        payload = {
            "dataset": self.name,
            "n_rows": self.n_rows,
            "positive_rate": round(self.positive_rate, 5),
            "temporal": self.is_temporal,
            "time_col": self.time_col,
            "columns": [
                {
                    "name": c.name,
                    "dtype": c.dtype,
                    "n_unique": c.n_unique,
                    "null_rate": round(c.null_rate, 3),
                }
                for c in cols
            ],
            "truncated": len(self.columns) > max_columns,
        }
        return json.dumps(payload, indent=2, default=str)
