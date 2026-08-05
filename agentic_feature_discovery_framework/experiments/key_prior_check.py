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

Run the oracle with `n_distractor_keys=3`: three keys shaped exactly like
`card_id` -- same level count, same Zipf skew -- and independent of the target.
The prior now cannot prefer `card_id` on cardinality alone; three equally
attractive decoys sit beside it.

**The change FAILS if, with distractors present, the prior does not raise the
mean holdout delta over the no-prior arm on the same seeds.**

A prior that only chases cardinality spends its reallocated budget on the
dkeys and gains nothing. A prior that is a real proxy still gains, because
`card_id` remains the key whose aggregates predict.

Report the sign and the magnitude on every seed, not the mean alone. Part 3 of
DESIGN.md is about what a single run's delta is worth (invariant 9).

=============================================================================
WHAT IS *NOT* EVIDENCE HERE, AND WHY
=============================================================================

Three tempting endpoints are reported by this script as diagnostics only. None
of them can fail, so none of them are the test:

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
