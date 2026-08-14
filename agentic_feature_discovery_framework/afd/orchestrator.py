"""The loop.

This is the component the previous design was missing entirely: it had seven
agents and no entry point, no shared state and nothing that decided when to
stop. Those are the parts that turn a set of components into a method.

Responsibilities, and deliberately nothing else:

  - own the budget; it is the only writer of the counters in RunState
  - move candidates through the pipeline in cost order
  - decide what to do with the critic's bias
  - write the run manifest

It does not propose features, score them, or judge them. Each of those lives
behind one interface so that swapping the LLM planner for the control planner
changes one constructor argument and nothing else -- which is what makes the
control-vs-treatment comparison in experiments/ieee_cis/ possible at all.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import polars as pl

from .agents.critic import Critique, RuleCritic
from .agents.planner import TemplatePlanner
from .contracts import (
    Budget,
    DatasetSpec,
    FeatureCandidate,
    RunState,
    Stage,
    Verdict,
)

log = logging.getLogger("afd.orchestrator")


class PlannerLike(Protocol):
    name: str

    def propose(
        self, spec: DatasetSpec, state: RunState, memory_digest: str = "", n: int = 10
    ) -> list[FeatureCandidate]: ...


@dataclass
class LoopConfig:
    """Knobs that change how the loop spends its budget, not what it measures."""

    proposals_per_iteration: int = 12
    # Fraction of each batch reserved for refinements of already-accepted
    # features. Exploitation is cheap and usually productive, but a loop that
    # only exploits collapses onto one family, so it is capped rather than
    # driven by whatever the critic feels like nominating.
    refine_fraction: float = 0.25
    execute_sample_rows: int = 50_000
    execute_timeout_s: int = 30
    # Skip candidates whose estimated cost exceeds this once the evaluation
    # budget is nearly spent.
    late_stage_cost_cap: int = 8
    late_stage_threshold: float = 0.8  # fraction of eval budget consumed
    recalibrate_every: int = 5  # iterations between noise recalibration
    runs_dir: str = "runs"
    # Score the holdout at the end of the run. True for every CLI run -- the
    # holdout number is the point of a run.
    #
    # Set False in two cases. First, when something downstream will score the
    # same holdout rows itself, and set it there rather than reading twice: a
    # baseline comparison (DESIGN.md item 11) scores several arms on one holdout
    # via `take_holdout_for`; letting the discovery run also score it would read
    # the same rows twice per seed, which is invariant 1 broken across two
    # objects instead of within one. Second, a FEASIBILITY run on a dataset with
    # no pre-registered study yet: it reads the noise band, the wall-clock and
    # the gate throughput to decide whether a study is affordable, and must not
    # see a holdout delta -- seeing one would let the study's sample and budget
    # be chosen to flatter it, the outer-loop selection PROTOCOL.md forbids.
    score_holdout: bool = True


@dataclass
class RunReport:
    """What a completed run yields. Serialised to runs/<run_id>/report.json."""

    run_id: str
    dataset: str
    planner: str
    stopped_because: str
    state: RunState
    noise_band: float = 0.0
    # 95% bootstrap interval for the band. The bar is a measurement, not a
    # constant -- see EvalHarness.calibrate_noise. Understates the spread.
    noise_band_ci: tuple[float, float] = (0.0, 0.0)
    accepted: list[FeatureCandidate] = field(default_factory=list)
    holdout: dict[str, Any] = field(default_factory=dict)
    memory_stats: dict[str, Any] = field(default_factory=dict)
    diversity: dict[str, Any] = field(default_factory=dict)
    rejections: dict[str, int] = field(default_factory=dict)
    elapsed: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "dataset": self.dataset,
            "planner": self.planner,
            "stopped_because": self.stopped_because,
            "elapsed_seconds": round(self.elapsed, 1),
            "noise_band": self.noise_band,
            "noise_band_ci": list(self.noise_band_ci),
            "n_accepted": len(self.accepted),
            "accepted": [
                {
                    "expr": c.expr,
                    "hypothesis": c.hypothesis,
                    "delta_mean": c.evaluation.delta_mean if c.evaluation else None,
                    "delta_std": c.evaluation.delta_std if c.evaluation else None,
                    "snr": c.evaluation.snr if c.evaluation else None,
                    "proposed_by": c.proposed_by,
                    "iteration": c.iteration,
                }
                for c in self.accepted
            ],
            "holdout": self.holdout,
            "rejections": self.rejections,
            "diversity": self.diversity,
            "memory_stats": self.memory_stats,
            "state": self.state.to_dict(),
        }


class Orchestrator:
    """Runs the discovery loop against one dataset.

    The constructor takes already-built components rather than building them,
    so a caller can substitute a planner, a protocol or a harness without this
    module knowing anything about the alternatives.
    """

    def __init__(
        self,
        frame: pl.DataFrame,
        spec: DatasetSpec,
        harness: Any,
        store: Any,
        planner: PlannerLike | None = None,
        critic: RuleCritic | None = None,
        budget: Budget | None = None,
        config: LoopConfig | None = None,
        seed: int = 0,
    ) -> None:
        self.frame = frame
        self.spec = spec
        self.harness = harness
        self.store = store
        self.planner = planner or TemplatePlanner(seed=seed)
        self.critic = critic or RuleCritic()
        self.config = config or LoopConfig()
        self.state = RunState(
            dataset=spec.name,
            target=spec.target,
            seed=seed,
            budget=budget or Budget(),
        )
        self.noise_band = 0.0
        self.noise_band_ci = (0.0, 0.0)
        self._accepted_columns: dict[str, pl.Series] = {}

        # Screening sample, built once and shared by execution and leakage
        # checking. Both must see exactly the same rows: a feature column
        # computed on a 50k sample cannot be compared against a target taken
        # from the full frame, and grouped aggregates differ between the two.
        # A leading slice keeps the rows time-contiguous, which the temporal
        # operations require.
        n = self.config.execute_sample_rows
        self.screen_frame = frame.head(n) if frame.height > n else frame

    # -- main entry point --------------------------------------------------

    def run(self) -> RunReport:
        t0 = time.time()
        log.info("run %s: %s via %s", self.state.run_id, self.spec.name, self.planner.name)

        # Calibrate before proposing anything. Without a noise band there is no
        # basis on which to call any measurement a discovery, so this is not
        # optional setup -- it is the first substantive step of the method.
        self.harness.baseline()
        self.noise_band = self.harness.calibrate_noise()
        self.noise_band_ci = self.harness.noise_band_ci
        log.info(
            "measured noise band: %.5f (95%% bootstrap %.5f-%.5f)",
            self.noise_band, *self.noise_band_ci,
        )

        stopped = ""
        critique = Critique()
        while True:
            axis = self.state.budget_exhausted()
            if axis:
                stopped = f"budget:{axis}"
                break

            self.state.iteration += 1
            batch = self._iteration(critique)
            critique = self.critic.review(batch, self.state)
            self._apply_bias(critique)
            log.info(
                "iter %d: %d proposed, %d accepted (total %d)",
                self.state.iteration,
                len(batch),
                sum(1 for c in batch if c.stage is Stage.ACCEPTED),
                len(self.state.accepted),
            )

        if self.state.iteration >= self.state.budget.max_iterations and not stopped:
            stopped = "budget:max_iterations"

        report = self._finalize(stopped, time.time() - t0)
        self._write_manifest(report)
        return report

    # -- one iteration -----------------------------------------------------

    def _iteration(self, critique: Critique) -> list[FeatureCandidate]:
        batch = self._propose(critique)
        processed: list[FeatureCandidate] = []

        for cand in batch:
            # Resource axes only: `iteration` was already incremented for this
            # pass, so the full check would abort the final iteration before
            # it processed anything.
            if self.state.resource_exhausted():
                break
            cand.iteration = self.state.iteration
            self.state.n_candidates += 1
            processed.append(self._process(cand))

        for cand in processed:
            self.store.record(cand)
        return processed

    def _propose(self, critique: Critique) -> list[FeatureCandidate]:
        n = self.config.proposals_per_iteration
        # Only reserve refinement slots for a planner that can actually refine.
        # Subtracting them unconditionally shorted the LLM arm, which has no
        # `refine()` method: it received fewer proposals per iteration than the
        # control arm whenever the critic nominated a target, so the two arms
        # were not being compared at equal budget after all.
        can_refine = hasattr(self.planner, "refine")
        n_refine = (
            int(n * self.config.refine_fraction)
            if (critique.refine_targets and can_refine)
            else 0
        )

        digest = ""
        try:
            from .memory.summarize import summarize_for_planner

            digest = summarize_for_planner(self.store, self.spec)
        except Exception as e:  # memory digest is an optimisation, not a
            log.debug("memory digest unavailable: %s", e)  # correctness input

        if critique.notes:
            digest = f"{digest}\n\n## Critique of the last iteration\n{critique.as_text()}"

        out = list(self.planner.propose(self.spec, self.state, digest, n - n_refine))

        # Refinements come from the planner's own mutation operator, driven by
        # targets the critic nominated. The critic never constructs candidates
        # itself -- see the docstring in agents/critic.py.
        if n_refine and can_refine:
            per = max(1, n_refine // len(critique.refine_targets))
            for target in critique.refine_targets:
                out.extend(self.planner.refine(target, self.spec, n=per))
        return out

    def _process(self, cand: FeatureCandidate) -> FeatureCandidate:
        """Push one candidate through screen -> execute -> guard -> measure."""
        from .validate.dynamic import execute_candidate
        from .validate.leakage import check_leakage
        from .validate.static import estimate_cost, validate_static

        from .contracts import RejectReason

        validate_static(cand, self.spec)
        if not cand.alive:
            return cand

        # Cross-run and within-run dedup. Cheap, and it is the difference
        # between a loop that learns and one that rediscovers.
        if cand.fingerprint in self.state.seen_fingerprints or self.store.seen(cand):
            return cand.reject(
                RejectReason.DUPLICATE_OF_CANDIDATE, "already tried in this or an earlier run"
            )
        self.state.seen_fingerprints.add(cand.fingerprint)
        self.state.seen_canonical.add(cand.canonical or cand.expr)

        # Late in the budget, stop starting work that cannot finish cheaply.
        spent = self.state.n_evaluations / max(self.state.budget.max_evaluations, 1)
        if spent > self.config.late_stage_threshold:
            if estimate_cost(cand.expr) > self.config.late_stage_cost_cap:
                return cand.reject(
                    RejectReason.BUDGET_EXHAUSTED,
                    "expensive candidate skipped near end of evaluation budget",
                )

        cand, column = execute_candidate(
            cand,
            self.screen_frame,
            self.spec,
            timeout_s=self.config.execute_timeout_s,
            # Already sliced; passing the full height stops a second sampling
            # pass that would desynchronise the column from screen_frame.
            sample_rows=self.screen_frame.height,
            # Without this the duplicate check only sees the base columns, so
            # monotone restatements of an already-accepted feature --
            # log1p(f), fillna(f, 0), abs(f) where f is non-negative -- pass
            # as new discoveries. They then measure the same lift as their
            # parent and inflate the accepted set with correlated copies.
            accepted_columns=self._accepted_columns,
        )
        if not cand.alive or column is None:
            return cand

        check_leakage(cand, column, self.screen_frame, self.spec.target, self.spec)
        if not cand.alive:
            return cand

        result = self.harness.score_feature(cand)
        self.state.n_evaluations += 1
        result.noise_band = self.noise_band
        result.verdict = self.harness.verdict(result, self.noise_band)
        cand.evaluation = result
        cand.advance(Stage.EVALUATED)

        if result.verdict is Verdict.STRONG:
            cand.advance(Stage.ACCEPTED)
            self.state.accepted.append(cand)
            self.state.iterations_without_acceptance = 0
            # Register the materialised column so later candidates are checked
            # against it for duplication, not just against the base columns.
            self._accepted_columns[cand.id] = column
        else:
            cand.reject(
                RejectReason.NO_LIFT,
                f"verdict={result.verdict.value} delta={result.delta_mean:+.5f} "
                f"band={self.noise_band:.5f} snr={result.snr:.2f}",
            )
        return cand

    # -- bookkeeping -------------------------------------------------------

    def _apply_bias(self, critique: Critique) -> None:
        """Hand the critic's exploration bias to the planner, if it accepts one."""
        if isinstance(self.planner, TemplatePlanner) and critique.column_bias:
            self.planner.column_bias = critique.column_bias

        accepted_this_iter = any(
            c.iteration == self.state.iteration for c in self.state.accepted
        )
        if not accepted_this_iter:
            self.state.iterations_without_acceptance += 1

    def _diversity_safe(self) -> dict:
        try:
            from .memory.summarize import diversity_report

            return diversity_report(self.store)
        except Exception:
            return {}

    def _finalize(self, stopped: str, elapsed: float) -> RunReport:
        import collections

        report = RunReport(
            run_id=self.state.run_id,
            dataset=self.spec.name,
            planner=self.planner.name,
            stopped_because=stopped,
            state=self.state,
            noise_band=self.noise_band,
            noise_band_ci=self.noise_band_ci,
            accepted=list(self.state.accepted),
            elapsed=elapsed,
        )

        try:
            report.memory_stats = self.store.stats()
        except Exception as e:
            log.debug("memory stats unavailable: %s", e)
        report.diversity = self._diversity_safe()

        counts: collections.Counter = collections.Counter()
        try:
            for rec in self.store.records("rejected"):
                reason = (rec or {}).get("reject_reason")
                if reason:
                    counts[reason] += 1
        except Exception as e:
            log.debug("rejection breakdown unavailable: %s", e)
        report.rejections = dict(counts)

        # The honest number. Scored once; the protocol enforces that.
        if not self.config.score_holdout:
            report.holdout = {
                "note": "holdout scoring disabled; a caller scores these rows"
            }
        elif self.state.accepted:
            try:
                report.holdout = self.harness.score_holdout(self.state.accepted)
            except Exception as e:
                log.warning("holdout scoring failed: %s", e)
                report.holdout = {"error": str(e)}
        else:
            report.holdout = {"note": "no features accepted; holdout not scored"}
        return report

    def _write_manifest(self, report: RunReport) -> None:
        """Persist enough to reproduce and audit the run.

        A research run whose configuration is not recorded cannot be defended
        later, and 'I think it was five seeds' is not a method section.
        """
        out = Path(self.config.runs_dir) / report.run_id
        out.mkdir(parents=True, exist_ok=True)
        (out / "report.json").write_text(
            json.dumps(report.to_dict(), indent=2, default=str), encoding="utf-8"
        )
        manifest = {
            "run_id": report.run_id,
            "dataset": self.spec.name,
            "target": self.spec.target,
            "time_col": self.spec.time_col,
            "n_rows": self.spec.n_rows,
            "seed": self.state.seed,
            "planner": self.planner.name,
            "critic": self.critic.name,
            "budget": self.state.budget.__dict__,
            "loop_config": self.config.__dict__,
            "noise_band": self.noise_band,
            "noise_band_ci": list(self.noise_band_ci),
        }
        for attr, key in (("protocol", "protocol"), ("config", "harness_config")):
            obj = getattr(self.harness, attr, None)
            if obj is not None:
                describe = getattr(obj, "describe", None)
                manifest[key] = describe() if callable(describe) else str(obj)
        (out / "manifest.json").write_text(
            json.dumps(manifest, indent=2, default=str), encoding="utf-8"
        )
        log.info("wrote %s", out / "report.json")
