"""Item 9: do rolling-window ops earn their place, or only dilute the sampler?

Pre-registration. Written and committed BEFORE the ops exist and BEFORE any
number below was produced.

=============================================================================
WHY WINDOWS, AND WHY THIS IS NOT THE IEEE ANSWER KEY
=============================================================================

The DSL has expanding causal aggregates (`cmean_by`, `cum_count_by`): statistics
over *every* earlier row of a key. It has no **bounded lookback** — nothing that
says "this card's last five charges" or "how fast those five arrived".

In fraud that distinction is the whole point of a velocity feature. A card with
two years of quiet history and four charges in ninety seconds has an unremarkable
expanding mean and a violent recent one. The expanding form averages the burst
away; that is exactly the event worth catching.

This is domain knowledge of the allowed kind, under the line CLAUDE.md draws:
"aggregations over an entity key matter in fraud" generalises, "use
`card1 + addr1 + D1n`" is one dataset's answer. Bounded lookback is a family of
operations, not a feature, and the planner still has to find the key and the
column on its own.

=============================================================================
THE OPS, FIXED HERE SO THE PREDICTION BELOW IS NOT FITTED TO THEM
=============================================================================

Five ops, all `(NUM|TIME, CAT, CONST) -> NUM`, k drawn from {3, 5, 10, 25}:

    wmean_by(x, g, k)            mean of x over this key's previous k rows
    wstd_by(x, g, k)             sd of x over this key's previous k rows
    wmax_by(x, g, k)             largest x among this key's previous k rows
    wratio_to_mean_by(x, g, k)   x against that windowed mean
    wspan_by(t, g, k)            seconds spanned by this key's previous k
                                 events -- small span = burst

**All five shift by one row within the key before the window opens**, so the
current row never enters its own statistic. That is not a stylistic choice:
a rolling window is precisely where a leak gets reintroduced, because an
inclusive or centred window looks correct and is not. Invariants 6 and 8 hold —
no op takes the target, and the first row of each key is null.

=============================================================================
WHAT IS MEASURED, AND WHAT IT IS A PROXY FOR
=============================================================================

**No model fits.** This runs the planner's proposal stream only, which costs
seconds. The endpoint is whether the planner ever *writes down* each planted
expression inside one run's budget.

That is a proxy for end-to-end recall, and it is the proxy this project has
already validated once: the r = 0.91 key-selection model made a correct advance
prediction of an end-to-end result (0.801 predicted, 0.829 observed) from a
proposal-level measurement. It is not a substitute for the end-to-end number,
and adoption does not follow from a pass here alone — see the decision rule.

Two arms, over the synthetic oracle:

  * **A (control)** — the current 36 ops.
  * **B** — the same 36 plus the five above.

Five planted signals: the four the oracle already plants, plus one new
window-only term enabled by `window_weight`. **The new term defaults to 0.0, so
every oracle number measured so far is unchanged and stays comparable.** It is
`wspan_by(TransactionDT, card_id, 5)` — the five-event burst — chosen because
no existing op can express it. Arm A therefore caps at 4 of 5 by construction.
That asymmetry is the experiment, not a flaw in it: the question is whether a
new op family buys more than it costs the ops already there.

=============================================================================
THE DECISION RULE (pre-registered)
=============================================================================

Stated relative to the incumbent, and deliberately not as a threshold. Item 13
wrote an absolute constraint that nothing could satisfy and item 18 wrote one
that sat inside its own confidence interval; the one rule of the three that
held, item 14's, compared against the status quo. A comparison cannot be
unsatisfiable and cannot straddle its own noise.

**PRIMARY. Adopt the window ops only if arm B's hit rate over all five planted
signals beats arm A's, paired by seed, at t > 2.**

**VETO. Reject regardless if the hit rate on the four ORIGINAL signals falls by
more than 20% relative** (ratio < 0.80). A family that finds its own signal by
crowding out four others is a bad trade at a fixed budget, whatever the total
says.

**IF NEITHER: unresolved, and the ops stay out of the default registry.**

n = 60 seeds per arm. Proposals cost milliseconds, so there is no reason to
skimp and no power calculation to get wrong. Paired: both arms see the same
seed, the same frame and the same schema.

**ADOPTION IS NOT AUTOMATIC ON A PASS.** A pass moves the ops into the default
op set and obliges an end-to-end re-measurement of the headline, because more
ops at a fixed evaluation budget can move the accepted set. That is a separate
cost and it is stated here so it cannot be discovered afterwards as a surprise.

**ONE SHOT.** No re-running with different k values, a different op count, or a
different window signal.

=============================================================================
PREDICTION, FIXED IN ADVANCE
=============================================================================

The sampler picks a NUM-returning op with weight 1/sqrt(cost). Adding five ops
of cost 6, 6, 6, 7, 6 adds 2.010 to a total NUM weight of 22.789, so each NUM
op-choice node in arm B lands on an original op with probability

    22.789 / 24.799 = 0.919

Each of the four original planted expressions has exactly one NUM op node
(`count_by(combine(...))` has two nodes but the inner one is CAT, which this
change does not touch). **So the predicted hit-rate ratio on the four original
signals is 0.92.**

One force pushes the other way and is not in that number: `propose` rejects
duplicates, and a larger op set collides less, so arm B fills its budget with
fewer wasted draws. If the observed ratio comes in **above 1.00**, dedup relief
dominates dilution and the single-factor model is wrong in a way worth writing
down.

**LOSING CONDITION for the dilution model.** Observed four-signal ratio outside
**0.85 - 1.00**. Below 0.85 means dilution compounds more than one op-choice
node explains; above 1.00 means it is not the dominant effect at all.

    python -m experiments.window_ops_check
"""

from __future__ import annotations

import argparse
import json

import numpy as np

N_SEEDS = 60
VETO_RATIO = 0.80
T_BAR = 2.0
PREDICTED_DILUTION = 0.92


def hits(planner_kwargs: dict, spec, gt_exprs: list[str], iterations: int,
         evaluations: int) -> set[str]:
    """Canonical planted expressions the planner writes down inside a budget."""
    from afd.agents.planner import TemplatePlanner
    from afd.contracts import RunState
    from afd.dsl import canonicalize

    planner = TemplatePlanner(**planner_kwargs)
    state = RunState()
    want = {canonicalize(e) for e in gt_exprs}
    found: set[str] = set()
    for it in range(iterations):
        state.iteration = it
        for cand in planner.propose(spec, state, n=evaluations):
            canon = canonicalize(cand.expr)
            state.seen_canonical.add(canon)
            if canon in want:
                found.add(canon)
    return found


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rows", type=int, default=20_000)
    p.add_argument("--seeds", type=int, default=N_SEEDS)
    p.add_argument("--iterations", type=int, default=5)
    p.add_argument("--evaluations", type=int, default=40)
    p.add_argument("--out", default="experiments/window_ops_check.json")
    args = p.parse_args()

    from afd.data.synthetic import make_synthetic
    from afd.dsl import WINDOW_OPS, canonicalize

    rows: list[dict] = []
    for seed in range(args.seeds):
        # window_weight > 0 plants the burst term. The frame is small on
        # purpose: only the SCHEMA reaches the planner, so rows cost time and
        # buy nothing here.
        _, spec, gt = make_synthetic(n_rows=args.rows, seed=seed, window_weight=0.7)
        exprs = [g.expr for g in gt]
        window_expr = canonicalize(exprs[-1])
        original = [canonicalize(e) for e in exprs[:-1]]

        a = hits({"seed": seed, "exclude_ops": WINDOW_OPS}, spec, exprs,
                 args.iterations, args.evaluations)
        b = hits({"seed": seed}, spec, exprs, args.iterations, args.evaluations)
        rows.append({
            "seed": seed,
            "a_all": len(a) / len(exprs), "b_all": len(b) / len(exprs),
            "a_orig": len(a & set(original)) / len(original),
            "b_orig": len(b & set(original)) / len(original),
            "a_window": int(window_expr in a), "b_window": int(window_expr in b),
        })
        if seed % 10 == 0:
            print(f"seed {seed:>3}: A {len(a)}/{len(exprs)}  B {len(b)}/{len(exprs)}",
                  flush=True)

    a_all = np.array([r["a_all"] for r in rows])
    b_all = np.array([r["b_all"] for r in rows])
    a_or = np.array([r["a_orig"] for r in rows])
    b_or = np.array([r["b_orig"] for r in rows])
    d = b_all - a_all
    t = float(d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))) if d.std(ddof=1) else float("nan")
    ratio = float(b_or.mean() / a_or.mean()) if a_or.mean() else float("nan")

    print(f"\n{'=' * 70}\nITEM 9 ({len(rows)} seeds, proposal level, no fits)\n{'=' * 70}")
    print(f"  all five signals    A {a_all.mean():.3f}   B {b_all.mean():.3f}   "
          f"paired diff {d.mean():+.3f}, t = {t:.2f}")
    print(f"  four originals      A {a_or.mean():.3f}   B {b_or.mean():.3f}   "
          f"ratio {ratio:.3f}   (predicted {PREDICTED_DILUTION})")
    print(f"  window signal       A {np.mean([r['a_window'] for r in rows]):.3f}   "
          f"B {np.mean([r['b_window'] for r in rows]):.3f}")

    veto = ratio < VETO_RATIO
    win = t > T_BAR
    verdict = ("REJECT: veto, the four originals lost more than 20%" if veto
               else "ADOPT window ops into the default registry" if win
               else "UNRESOLVED: ops stay out")
    print(f"\n  primary  t = {t:.2f} > {T_BAR}          {'PASS' if win else 'FAIL'}")
    print(f"  veto     ratio {ratio:.3f} >= {VETO_RATIO}   "
          f"{'PASS' if not veto else 'FAIL'}")
    print(f"\n  VERDICT: {verdict}")
    if PREDICTED_DILUTION and not (0.85 <= ratio <= 1.00):
        print("  NOTE: dilution ratio outside 0.85-1.00 -- the single-node "
              "model is refuted, write that up.")

    with open(args.out, "w") as fh:
        json.dump({"rows": rows, "t": t, "dilution_ratio": ratio,
                   "verdict": verdict}, fh, indent=2)
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
