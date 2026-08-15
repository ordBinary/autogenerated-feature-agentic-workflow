"""Item 18: is the recall gain from 6 folds free, or bought with junk?

Pre-registration. Written and committed BEFORE any number below was produced.

=============================================================================
THE QUESTION
=============================================================================

Item 17 measured, over six oracle seeds, that 6 folds lowers the bar to 0.782x
and raises expected recall from 0.792 to 0.890 at 2x the fits, with planted
deltas unchanged. What it did not measure — and this was a defect in that
script, not a caveat about it — is the **false-accept rate**: a lower bar could
simply be admitting more junk.

There is a reason to expect it is free. `mean + 3 sd` is scale-equivariant: if
the null |delta| distribution at 6 folds is the 3-fold distribution multiplied
by a constant, the bar scales identically and the share of nulls above it is
unchanged. The recall gain would then be real, because planted deltas do *not*
shrink (0.012412 -> 0.012268, measured).

That argument fails if the *shape* changes. Smaller validation blocks could
make the null distribution heavier-tailed, in which case mean + 3 sd sits
relatively lower and admits more. Shape is what this measures.

=============================================================================
THE DECISION RULE (pre-registered)
=============================================================================

The recall side is already known (0.890 against 0.792) and is NOT a free
parameter here. The rule hinges only on the unmeasured quantity, as in item 14.

**CONSTRAINT.** Adopt 6 folds only if BOTH hold:
  1. false-accept rate at 6 folds <= **0.05** absolute, and
  2. it is <= **1.5x** the rate at 3 folds.

The absolute bar is the level at which a 5-9 feature accepted set expects fewer
than half a junk feature per run — most runs clean. The relative bar stops a
large proportional worsening hiding under a small absolute one. Both are
declared preferences, not derivations.

**IF SATISFIED: adopt `n_folds=6` as the default.** 12 points of recall for 2x
the fits, with the junk rate held, is worth paying.

**IF NOT: keep 3 folds** and record it as a negative result. The recall figure
from item 17 stays in DESIGN.md as measured, with the reason it was not acted
on beside it.

**ONE SHOT.** No re-running with a different allowance or a different seed set.

=============================================================================
COSTS OF ADOPTING, STATED IN ADVANCE
=============================================================================

**Compute doubles, permanently.** Every run costs 2x the fits. Model fits are
the scarce resource in this project, so this is the real price and it is not
recovered anywhere.

**The headline needs re-measuring again.** Item 15 spent 31 runs re-measuring
after the gate change; adopting 6 folds would require the same. That becomes
item 19 and the project would again have no current headline until it is done.

**It would be the session's second structural change.** The gate moved in item
14 and the fold count would move here, both unattended, both invalidating
earlier numbers. That is a great deal to review at once, and the owner may
reasonably want the second one reverted — it is one field in
`TemporalProtocol`, so reverting is cheap even though re-measuring is not.

The holdout boundary does NOT move with `n_folds` (`_dev_boundary` depends only
on `holdout_frac`), so holdout numbers stay comparable across fold counts. That
is the one thing that makes this cheaper than the gate change was.

    python -m experiments.fold_false_accept_check
"""

from __future__ import annotations

import argparse
import json

import numpy as np

N_NULL = 8
TRIALS = 2000
ABS_BAR = 0.05
REL_BAR = 1.5


def false_accept_rate(nulls: np.ndarray, est, rng) -> float:
    """Share of held-out nulls clearing a bar built from an independent 8."""
    draws = rng.choice(len(nulls), size=(TRIALS, N_NULL), replace=True)
    rates = []
    for row in draws:
        bar = est(nulls[row], 0.95)
        others = np.delete(nulls, np.unique(row))
        if others.size:
            rates.append(float((others > bar).mean()))
    return float(np.mean(rates))


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rows", type=int, default=120_000)
    p.add_argument("--n-pool", type=int, default=24)
    p.add_argument("--seeds", type=int, nargs="+", default=[14, 15, 16, 17, 18, 19])
    p.add_argument("--fold-counts", type=int, nargs="+", default=[3, 6])
    p.add_argument("--out", default="experiments/fold_false_accept_check.json")
    args = p.parse_args()

    from afd.data.synthetic import make_synthetic
    from afd.evaluation.harness import NOISE_ESTIMATORS, EvalHarness, HarnessConfig
    from afd.evaluation.protocol import TemporalProtocol

    est = NOISE_ESTIMATORS["mean_plus_3sd"]
    rng = np.random.default_rng(0)
    pools: dict[int, dict[int, list[float]]] = {}

    for seed in args.seeds:
        frame, spec, _ = make_synthetic(n_rows=args.rows, seed=seed)
        y = frame[spec.target].to_numpy().astype(np.int8)
        pools[seed] = {}
        for nf in args.fold_counts:
            h = EvalHarness(
                frame=frame, y=y, spec=spec,
                protocol=TemporalProtocol(n_folds=nf, seed=seed),
                config=HarnessConfig(n_seeds=3, seed_base=seed),
            )
            h.baseline()
            nulls = [abs(h.score_feature(n, values=c).delta_mean)
                     for n, c in h._null_columns(args.n_pool, seed=7)]
            # STORED this time. Item 17 did not, and could not answer this
            # question afterwards without re-running everything.
            pools[seed][nf] = nulls
            print(f"seed {seed:>2} folds {nf}: {len(nulls)} nulls, "
                  f"median {np.median(nulls):.6f}", flush=True)

    print(f"\n{'=' * 70}\nFALSE-ACCEPT RATE\n{'=' * 70}")
    summary = {}
    for nf in args.fold_counts:
        rates = [false_accept_rate(np.array(pools[s][nf]), est, rng) for s in args.seeds]
        # shape, scale-free: does the null distribution get heavier-tailed?
        skews = []
        for s in args.seeds:
            a = np.array(pools[s][nf])
            skews.append(float(((a - a.mean()) ** 3).mean() / a.std() ** 3))
        summary[nf] = {"false_accept": float(np.mean(rates)),
                       "sd": float(np.std(rates, ddof=1)),
                       "skew": float(np.mean(skews))}
        print(f"  {nf} folds: false-accept {np.mean(rates):.4f} "
              f"(sd {np.std(rates, ddof=1):.4f})   null skew {np.mean(skews):+.3f}")

    a, b = args.fold_counts[0], args.fold_counts[-1]
    fa_a, fa_b = summary[a]["false_accept"], summary[b]["false_accept"]
    ok_abs = fa_b <= ABS_BAR
    ok_rel = fa_b <= REL_BAR * fa_a
    print(f"\n  constraint 1: {fa_b:.4f} <= {ABS_BAR}        {'PASS' if ok_abs else 'FAIL'}")
    print(f"  constraint 2: {fa_b:.4f} <= {REL_BAR} x {fa_a:.4f} = "
          f"{REL_BAR * fa_a:.4f}   {'PASS' if ok_rel else 'FAIL'}")
    verdict = ("ADOPT n_folds=6" if ok_abs and ok_rel
               else "KEEP n_folds=3 (constraint failed)")
    print(f"\n  VERDICT: {verdict}")
    print(f"  (recall was already measured at {0.792:.3f} -> {0.890:.3f})")

    with open(args.out, "w") as fh:
        json.dump({"pools": pools, "summary": summary, "verdict": verdict,
                   "abs_bar": ABS_BAR, "rel_bar": REL_BAR}, fh, indent=2)
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
