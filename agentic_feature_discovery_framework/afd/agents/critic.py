"""The critic: turns a finished iteration into guidance for the next one.

Scope note, because this is where the original design was muddled. The old
architecture had the planner "generate hypotheses" and the critic "propose
refinements", which are the same verb. Two agents proposing features means
neither owns the budget and the loop double-counts its own ideas.

Here the split is by information, not by activity:

    planner  -- proposes, and is the only component that may propose.
    critic   -- reads outcomes and emits *bias*: what to try more of, what to
                stop trying, and which accepted features look worth refining.

The critic never returns a FeatureCandidate. It returns a Critique, and the
orchestrator decides what to do with it. That keeps a single place where
budget is spent.

This implementation is deliberately rule-based rather than model-based. The
rules encode failure modes that are known in advance and cost nothing to
check; spending an LLM call to be told "many of your candidates were constant"
is not a good trade. An LLM critic is worth adding only for the judgement the
rules cannot make -- whether a hypothesis is mechanistically plausible -- and
that is left as a documented extension point below.
"""

from __future__ import annotations

import collections
import re
from dataclasses import dataclass, field

from ..contracts import FeatureCandidate, RejectReason, RunState, Verdict
from ..dsl import GROUP_OPS, OPS


@dataclass
class Critique:
    """Advice for the next iteration. Consumed by the orchestrator."""

    notes: list[str] = field(default_factory=list)
    op_bias: tuple[str, ...] = ()
    column_bias: tuple[str, ...] = ()
    refine_targets: list[FeatureCandidate] = field(default_factory=list)
    # Set when the critic thinks the loop is spinning and should stop early
    # rather than spend the rest of its evaluation budget.
    recommend_stop: bool = False
    reason_stop: str = ""

    def as_text(self) -> str:
        return "\n".join(f"- {n}" for n in self.notes)


def _root_op(expr: str) -> str:
    head = expr.split("(", 1)[0].strip()
    return head if head in OPS else "(column)"


def _columns_in(expr: str) -> set[str]:
    names = set(re.findall(r"\b[A-Za-z_]\w*\b", expr))
    return names - set(OPS)


@dataclass
class RuleCritic:
    """Rule-based critic.

    Thresholds are attributes rather than literals so that a run manifest can
    record what policy produced a given set of accepted features.
    """

    name: str = "critic.rules.v1"
    high_failure_rate: float = 0.6
    min_batch_for_stats: int = 8
    max_refine_targets: int = 3
    stall_iterations: int = 3

    def review(
        self,
        batch: list[FeatureCandidate],
        state: RunState,
        diversity: dict | None = None,
    ) -> Critique:
        """Read one iteration's outcomes and produce bias for the next."""
        c = Critique()
        if not batch:
            c.notes.append("No candidates survived to evaluation this iteration.")
            return c

        accepted = [x for x in batch if x.stage.value == "accepted"]
        rejected = [x for x in batch if x.reject_reason is not None]

        self._critique_failures(rejected, batch, c)
        self._critique_evaluations(batch, c)
        self._critique_diversity(accepted, diversity, c)
        self._pick_refine_targets(accepted, c)
        self._check_stall(state, c)
        return c

    # -- individual rules --------------------------------------------------

    def _critique_failures(
        self, rejected: list[FeatureCandidate], batch: list[FeatureCandidate], c: Critique
    ) -> None:
        if len(batch) < self.min_batch_for_stats:
            return
        rate = len(rejected) / len(batch)
        if rate < self.high_failure_rate:
            return

        by_reason = collections.Counter(
            r.reject_reason.value for r in rejected if r.reject_reason
        )
        top, count = by_reason.most_common(1)[0]
        c.notes.append(
            f"{rate:.0%} of candidates were rejected; the dominant cause was "
            f"{top} ({count}). Adjust proposals to avoid this failure mode."
        )

        # Reason-specific, actionable guidance. Generic advice ("write better
        # features") changes nothing; naming the mechanism does.
        if top == RejectReason.CONSTANT.value:
            keys = collections.Counter()
            for r in rejected:
                if r.reject_reason is RejectReason.CONSTANT:
                    keys.update(_columns_in(r.expr))
            worst = [k for k, _ in keys.most_common(3)]
            c.notes.append(
                "Constant results usually mean the group key is near-unique, "
                "so each group has one row and the aggregate equals the input. "
                f"Columns most involved: {', '.join(worst)}. Prefer coarser "
                "keys, or combine a high-cardinality key with a coarse one."
            )
        elif top == RejectReason.DUPLICATE_OF_EXISTING.value:
            c.notes.append(
                "These features were monotone restatements of existing "
                "columns. A transform only helps a tree model if it changes "
                "the row ORDER; log1p and sqrt of a single column do not."
            )
        elif top == RejectReason.RUNTIME_ERROR.value:
            sample = next(
                (r.reject_detail.strip().splitlines()[-1] for r in rejected
                 if r.reject_reason is RejectReason.RUNTIME_ERROR and r.reject_detail),
                "",
            )
            if sample:
                c.notes.append(f"Representative error: {sample[:200]}")
        elif top == RejectReason.TARGET_REFERENCE.value:
            c.notes.append(
                "Candidates referenced the target column. This is never valid; "
                "the target is not available at prediction time."
            )

    def _critique_evaluations(
        self, batch: list[FeatureCandidate], c: Critique
    ) -> None:
        scored = [x for x in batch if x.evaluation is not None]
        if not scored:
            return
        verdicts = collections.Counter(x.evaluation.verdict for x in scored)
        n_weak = verdicts[Verdict.WEAK] + verdicts[Verdict.NEUTRAL]
        if n_weak and n_weak == len(scored):
            band = max(x.evaluation.noise_band for x in scored)
            best = max(scored, key=lambda x: x.evaluation.delta_mean)
            c.notes.append(
                f"All {len(scored)} evaluated features fell inside the "
                f"measured noise band ({band:.5f}); the best was "
                f"{best.expr} at {best.evaluation.delta_mean:+.5f}. These are "
                "not discoveries -- treat them as null results and change "
                "direction rather than proposing near neighbours."
            )
        if verdicts[Verdict.HARMFUL]:
            c.notes.append(
                f"{verdicts[Verdict.HARMFUL]} features measurably hurt the "
                "model. On a tree model that usually means added noise "
                "columns diluting split selection."
            )

    def _critique_diversity(
        self, accepted: list[FeatureCandidate], diversity: dict | None, c: Critique
    ) -> None:
        if not accepted:
            return
        roots = collections.Counter(_root_op(a.expr) for a in accepted)
        if len(accepted) >= 4 and len(roots) <= 2:
            dominant = roots.most_common(1)[0][0]
            c.notes.append(
                f"Accepted features have collapsed onto '{dominant}'. Mode "
                "collapse inflates apparent progress while adding correlated "
                "columns; forcing exploration of other operations."
            )
            # Push the sampler somewhere else on purpose.
            unused = [o for o in GROUP_OPS if o not in roots]
            c.op_bias = tuple(sorted(unused)[:6])

        if diversity:
            conc = diversity.get("op_concentration")
            if isinstance(conc, (int, float)) and conc > 0.5:
                c.notes.append(
                    f"Operation concentration across memory is {conc:.2f} "
                    "(1.0 = every accepted feature uses one op). Exploration "
                    "bias applied."
                )

    def _pick_refine_targets(
        self, accepted: list[FeatureCandidate], c: Critique
    ) -> None:
        """Nominate the strongest accepted features for neighbourhood search.

        Only STRONG verdicts are refined. Refining a WEAK feature -- one
        inside the noise band -- is how a loop talks itself into a family of
        features that all measure nothing.
        """
        strong = [
            a
            for a in accepted
            if a.evaluation and a.evaluation.verdict is Verdict.STRONG
        ]
        strong.sort(key=lambda a: a.evaluation.delta_mean, reverse=True)
        c.refine_targets = strong[: self.max_refine_targets]
        if c.refine_targets:
            cols: set[str] = set()
            for a in c.refine_targets:
                cols |= _columns_in(a.expr)
            c.column_bias = tuple(sorted(cols))
            c.notes.append(
                "Worth refining: "
                + ", ".join(
                    f"{a.expr} ({a.evaluation.delta_mean:+.5f})"
                    for a in c.refine_targets
                )
            )

    def _check_stall(self, state: RunState, c: Critique) -> None:
        if state.iterations_without_acceptance >= self.stall_iterations:
            c.recommend_stop = True
            c.reason_stop = (
                f"{state.iterations_without_acceptance} consecutive iterations "
                "without an acceptance; remaining budget is better spent "
                "elsewhere than on more samples from the same distribution."
            )
            c.notes.append(c.reason_stop)


# Extension point: an LLM critic would implement the same `review` signature
# and add the one judgement the rules cannot make -- whether a proposed
# mechanism is plausible for this domain, as opposed to a coincidence that
# happened to clear the noise band. It should receive hypotheses and measured
# deltas, never the raw data, so that it cannot become a second evaluator.
