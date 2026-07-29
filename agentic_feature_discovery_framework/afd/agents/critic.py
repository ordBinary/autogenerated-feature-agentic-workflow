"""The critic: turns a finished iteration into guidance for the next one.

Scope note. The planner proposes, and is the only component that may propose.
The critic reads outcomes and emits *bias*: what to try more of, and which
accepted features look worth refining. It never returns a FeatureCandidate.
That keeps a single place where budget is spent.

Two rules, down from five. The three removed ones were:

  - a stall detector, which duplicated `Budget.patience_iterations`; the
    orchestrator already stops on that axis, so the rule could only ever
    agree with a decision that had been made.
  - a verdict summariser, which restated numbers already in the report.
  - a diversity rule, which needed a populated memory digest to say anything
    and stayed silent on every run so far.

Rule-based rather than model-based on purpose. These failure modes are known
in advance and cost nothing to check; spending an LLM call to be told "many of
your candidates were constant" is a bad trade.
"""

from __future__ import annotations

import collections
import re
from dataclasses import dataclass, field

from ..contracts import FeatureCandidate, RejectReason, RunState, Verdict
from ..dsl import OPS


@dataclass
class Critique:
    """Advice for the next iteration. Consumed by the orchestrator."""

    notes: list[str] = field(default_factory=list)
    column_bias: tuple[str, ...] = ()
    refine_targets: list[FeatureCandidate] = field(default_factory=list)

    def as_text(self) -> str:
        return "\n".join(f"- {n}" for n in self.notes)


def _columns_in(expr: str) -> set[str]:
    return set(re.findall(r"\b[A-Za-z_]\w*\b", expr)) - set(OPS)


@dataclass
class RuleCritic:
    name: str = "critic.rules.v2"
    high_failure_rate: float = 0.6
    min_batch_for_stats: int = 8
    max_refine_targets: int = 3

    def review(self, batch: list[FeatureCandidate], state: RunState) -> Critique:
        c = Critique()
        if not batch:
            c.notes.append("No candidates survived to evaluation this iteration.")
            return c
        self._critique_failures(batch, c)
        self._pick_refine_targets(batch, c)
        return c

    def _critique_failures(self, batch: list[FeatureCandidate], c: Critique) -> None:
        """Name the dominant failure mode, with a mechanism the planner can act on."""
        if len(batch) < self.min_batch_for_stats:
            return
        rejected = [x for x in batch if x.reject_reason is not None]
        rate = len(rejected) / len(batch)
        if rate < self.high_failure_rate:
            return

        by_reason = collections.Counter(
            r.reject_reason.value for r in rejected if r.reject_reason
        )
        top, count = by_reason.most_common(1)[0]
        c.notes.append(
            f"{rate:.0%} of candidates were rejected; the dominant cause was "
            f"{top} ({count})."
        )

        # Reason-specific guidance. Generic advice changes nothing; naming the
        # mechanism does.
        if top == RejectReason.CONSTANT.value:
            keys: collections.Counter = collections.Counter()
            for r in rejected:
                if r.reject_reason is RejectReason.CONSTANT:
                    keys.update(_columns_in(r.expr))
            worst = ", ".join(k for k, _ in keys.most_common(3))
            c.notes.append(
                "Constant results mean the group key is near-unique, so each "
                f"group holds one row and the aggregate equals the input. "
                f"Columns most involved: {worst}. Prefer coarser keys."
            )
        elif top == RejectReason.DUPLICATE_OF_EXISTING.value:
            c.notes.append(
                "These were monotone restatements of existing columns. A "
                "transform only helps a tree model if it changes row ORDER; "
                "log1p and sqrt of a single column do not."
            )
        elif top == RejectReason.RUNTIME_ERROR.value:
            sample = next(
                (
                    r.reject_detail.strip().splitlines()[-1]
                    for r in rejected
                    if r.reject_reason is RejectReason.RUNTIME_ERROR
                    and r.reject_detail
                ),
                "",
            )
            if sample:
                c.notes.append(f"Representative error: {sample[:200]}")

    def _pick_refine_targets(
        self, batch: list[FeatureCandidate], c: Critique
    ) -> None:
        """Nominate the strongest accepted features for neighbourhood search.

        Only STRONG verdicts are refined. Refining a WEAK feature -- one inside
        the noise band -- is how a loop talks itself into a family of features
        that all measure nothing.
        """
        strong = [
            x
            for x in batch
            if x.stage.value == "accepted"
            and x.evaluation
            and x.evaluation.verdict is Verdict.STRONG
        ]
        strong.sort(key=lambda a: a.evaluation.delta_mean, reverse=True)
        c.refine_targets = strong[: self.max_refine_targets]
        if not c.refine_targets:
            return
        cols: set[str] = set()
        for a in c.refine_targets:
            cols |= _columns_in(a.expr)
        c.column_bias = tuple(sorted(cols))
        c.notes.append(
            "Worth refining: "
            + ", ".join(
                f"{a.expr} ({a.evaluation.delta_mean:+.5f})" for a in c.refine_targets
            )
        )
