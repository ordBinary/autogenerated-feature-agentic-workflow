"""Pre-registration and test rig for the cardinality prior over group keys.

DESIGN.md item 8. Written and committed BEFORE any number below was seen.

=============================================================================
WHAT IS BEING TESTED
=============================================================================

The claim: **cardinality is a domain-free proxy for how useful a group key is.**
`key_prior_weight(c, n) = log2(c) * (1 - c/n)` reweights key sampling by it.

This is a hypothesis, not a definition, and it has an obvious failure mode:
the prior might simply chase cardinality and find nothing. On the plain oracle
that failure mode is invisible, because the one signal-bearing key (`card_id`,
3000 levels) is also the highest-cardinality key in the frame. Any prior that
prefers many levels wins there for the wrong reason.

=============================================================================
THE LOSING CONDITION (primary, pre-registered)
=============================================================================

**The endpoint is the spread, not the mean.** Item 8 exists to cut the
between-seed variance that blocks item 10. A prior that lifts the mean holdout
delta and leaves sd at 0.0182 passes a mean test and unblocks nothing, so a
mean test is the wrong test.

Both arms run the oracle with `n_distractor_keys=3`: three keys shaped exactly
like `card_id` -- same level count, same Zipf skew -- and independent of the
target. The prior then cannot prefer `card_id` on cardinality alone, because
three equally attractive decoys sit beside it. Arms differ in the prior only
(protocol rule 3, one change per experiment).

**PRIMARY. The change FAILS if the between-seed sd of the holdout delta does
not fall by at least a third (sd ratio <= 0.67, i.e. 0.0182 -> 0.0122).**

**SECONDARY, a veto not a win condition. It also FAILS if the mean holdout
delta falls by more than the design can call noise.** Buying variance
reduction by making every run mediocre is not progress.

Seed count, stated before running. The F test on two variances at alpha 0.05
one-sided, 80% power, needs per arm:

    sd ratio   sd falls to   n/arm
      0.90       0.01637      559
      0.80       0.01455      127
      0.70       0.01273       51
      0.60       0.01091       26
      0.50       0.00910       15
      0.40       0.00728       10

n = 5 -- the design DESIGN.md already rejected for item 10 -- has power 0.33
against a halving of sd. It cannot measure this and is not an option.

**n = 26 per arm.**

AMENDMENT, recorded before any run of this experiment and before any holdout
number from it was seen. The figure was first set at 16 on an assumed ~7 min
per run, carried over from the IEEE timing in DESIGN.md. A synthetic run was
then timed at **2:43**, so 52 runs cost about 2.4 hours rather than 6. n was
raised to spend the budget that measurement freed. The trigger is wall-clock,
not a result; nothing about the endpoint or the bar has moved.

n = 26 resolves an sd ratio of 0.60 at 80% power and pins the sd itself to
about 0.78x-1.40x. It cannot resolve a ratio of 0.8; if the true reduction is
that small this experiment returns **"unresolved"**, and unresolved must be
reported as unresolved -- not as failure, and not as success. The same n
resolves a mean difference of 0.0113, still coarser than a whole run's 0.0270
gain, which is why the mean stays a veto rather than a win condition.

A PREDICTION IS RECORDED BEFORE THE RUN. The free proposal-level diagnostic
gives mean and sd of signal-key mentions per seed. If holdout delta is roughly
linear in mentions with r = 0.91, then 83% of its variance is mention-driven
and the predicted sd ratio is

    sqrt(0.83 * (mention_sd_ratio ** 2) + 0.17)

Under v1 that came to ~1.39 -- the prior was predicted to *widen* the spread,
not narrow it. The v2 figure is computed and logged before the arms start.
This prediction does not replace the experiment and cannot: r = 0.91 is
observational across seeds and need not survive intervention on the sampler.
It is here so that the run either confirms or breaks the model that the whole
"key selection drives the outcome" story rests on, which is worth more than
either result alone.

=============================================================================
WHAT IS *NOT* EVIDENCE HERE, AND WHY
=============================================================================

Four tempting endpoints are reported as diagnostics only. None of them is the
test. I first wrote that none of them *can fail* -- and one promptly did, which
is worth keeping on the record because it means this classification was itself
unreliable and should not be trusted for the rest.

Item 1 below was called mechanical. It was not: under v1 of the weight the
near-unique share went UP, 0.150 -> 0.162 on the oracle and 0.014 -> 0.056 on
IEEE, because log2(c) outgrew the (1 - c/n) decay. A diagnostic I had declared
incapable of failing is what caught the defect. Read the remaining three as
"probably mechanical, unverified", not as guaranteed.

0. "The prior raises the mean holdout delta." It might, and that is welcome,
   but it is not what blocks item 10. See PRIMARY above.

1. "The prior lowers the share of proposed keys with c/n > 0.10." Mechanical:
   the (1 - c/n) term is defined to do this.
2. "The prior raises mean `card_id` mentions." Mechanical: card_id has the
   most levels, log2(c) is defined to prefer that.
3. "The prior lowers the between-seed sd of `card_id` mentions." Partly
   mechanical: pushing a share toward 1 compresses its sd by saturation.

They are printed because they show the mechanism operating, and because the
proposal-level numbers are free -- no model fits. They are not the result.

=============================================================================
ONE MORE THING THE PROPOSAL-LEVEL NUMBERS CANNOT TELL YOU
=============================================================================

r = 0.91 (DESIGN.md Part 3) was measured on full runs, in which the critic's
refine bias compounds an early lucky key draw. This prior acts on the draws,
not on the compounding. So a drop in proposal-level sd will overstate the drop
in run-level sd. Any predicted run-level variance reduction quoted from the
cheap endpoint must be labelled a prediction, not a measurement.
"""

from __future__ import annotations

import ast
import collections
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from afd.agents.planner import (  # noqa: E402
    TemplatePlanner,
    frame_key_cardinality,
    key_prior_weight,
)
from afd.contracts import RunState  # noqa: E402
from afd.dsl import CAT, OPS  # noqa: E402

N_SEEDS = 200
N_PER_SEED = 30


def key_subexprs(expr: str) -> list[str]:
    """Every sub-expression that lands in a group-key argument slot."""
    out: list[str] = []

    def walk(node: ast.AST) -> None:
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
            return
        op = OPS.get(node.func.id)
        if op is None:
            return
        for i, arg in enumerate(node.args):
            kind = op.arg_kinds[i] if i < len(op.arg_kinds) else op.arg_kinds[-1]
            if kind == CAT:
                out.append(ast.unparse(arg))
            walk(arg)

    walk(ast.parse(expr, mode="eval").body)
    return out


def survey(frame, spec, *, causal_only: bool, prior: bool, signal_key: str) -> dict:
    """Proposal-level diagnostics. No model fits, so this is nearly free."""
    cardinality = frame_key_cardinality(frame, spec)
    per_seed = []
    ratios = []
    keys = collections.Counter()
    for seed in range(N_SEEDS):
        planner = TemplatePlanner(
            seed=seed,
            causal_only=causal_only,
            key_cardinality=cardinality if prior else None,
        )
        drawn = [
            k
            for cand in planner.propose(spec, RunState(), n=N_PER_SEED)
            for k in key_subexprs(cand.expr)
        ]
        keys.update(drawn)
        per_seed.append(sum(1 for k in drawn if signal_key in k))
        ratios.extend(cardinality(k) / spec.n_rows for k in drawn)

    mentions = np.array(per_seed, dtype=float)
    ratios = np.array(ratios, dtype=float)
    return {
        "n_keys": len(ratios),
        "near_unique_share": float((ratios > 0.10).mean()) if len(ratios) else 0.0,
        "signal_mentions_mean": float(mentions.mean()),
        "signal_mentions_sd": float(mentions.std(ddof=1)),
        "top_keys": keys.most_common(6),
    }


def main() -> None:
    from afd.data.synthetic import make_synthetic

    print(__doc__)
    for n_distractors in (0, 3):
        frame, spec, _ = make_synthetic(
            n_rows=120_000, seed=0, n_distractor_keys=n_distractors
        )
        print(f"\n{'=' * 70}\nORACLE, n_distractor_keys={n_distractors}\n{'=' * 70}")
        cardinality = frame_key_cardinality(frame, spec)
        for col in spec.categorical():
            c = cardinality(col)
            print(
                f"  {col:12s} c={c:6d}  c/n={c / spec.n_rows:.4f}  "
                f"weight={key_prior_weight(c, spec.n_rows):6.2f}"
            )
        for prior in (False, True):
            r = survey(
                frame, spec, causal_only=True, prior=prior, signal_key="card_id"
            )
            print(f"\n  prior={prior}")
            print(f"    keys sampled          {r['n_keys']}")
            print(f"    share c/n > 0.10      {r['near_unique_share']:.3f}")
            print(
                f"    card_id mentions      mean {r['signal_mentions_mean']:.2f}"
                f"  sd {r['signal_mentions_sd']:.2f}"
            )
            print(f"    top keys              {r['top_keys']}")

    from afd.data.ieee import load_ieee

    frame, spec = load_ieee(sample_rows=120_000)
    print(f"\n{'=' * 70}\nIEEE-CIS, 120k rows\n{'=' * 70}")
    for prior in (False, True):
        r = survey(frame, spec, causal_only=True, prior=prior, signal_key="card1")
        print(f"\n  prior={prior}")
        print(f"    keys sampled          {r['n_keys']}")
        print(f"    share c/n > 0.10      {r['near_unique_share']:.3f}")
        print(
            f"    card1 mentions        mean {r['signal_mentions_mean']:.2f}"
            f"  sd {r['signal_mentions_sd']:.2f}"
        )
        print(f"    top keys              {r['top_keys']}")


if __name__ == "__main__":
    main()
