"""Item 17: does raising n_folds lower the bar, and by how much?

Pre-registration. Written and committed BEFORE any number below was produced.

=============================================================================
WHAT ITEM 16 PREDICTED, AND THE CORRECTION FOUND WHILE WRITING THIS
=============================================================================

Item 16 decomposed the variance of `delta_mean` from recorded fold scores:

    Var(delta_mean) = between_fold / n_folds
                    + within_fold / (n_folds * n_seeds)

with between_fold = 2.608e-06 (53% of the total) and within_fold = 2.302e-06.
Both terms carry 1/n_folds, so folds beat seeds per unit of compute, and 6
folds x 3 seeds was predicted to give **0.707x** the current bar at 2x the fits.

That prediction treats fold effects as exchangeable draws — more folds means
more draws from one distribution. **It is wrong in a way that is now
quantified.** `TemporalProtocol` partitions the development period into
n_folds + 1 blocks, so raising n_folds *shrinks every validation block*: from
20% of rows at 3 folds to 11.4% at 6. Fewer validation rows means a noisier AUC
per fold, so `within_fold` does not stay put — it should rise by roughly the
inverse block-size ratio, 1.75x.

Feeding that back gives a second prediction of **0.765x**.

**Both are recorded here and the run discriminates between them.** That is the
point of running it: they differ by 8% of the bar, which is small, but which
model is right determines whether 9 or 12 folds is worth costing later.

A THIRD THING, and it corrects me rather than item 16. When item 17 was opened
I wrote that `n_folds` "moves the holdout boundary as well as the bar, so
results either side are not comparable". **That is false.** `_dev_boundary`
depends only on `holdout_frac`; the holdout is always the last 20% of rows by
time whatever `n_folds` is. Holdout numbers across fold counts are comparable.
This was the fourth unchecked premise of the session and the only one that was
mine, written hours earlier in the same file that keeps catching them.

=============================================================================
WHAT IS MEASURED
=============================================================================

Oracle seeds 14-19, none used for any earlier question. For each seed, score a
null pool and the four planted features under n_folds=3 and n_folds=6, seeds
held at 3 in both. Report, per configuration:

  * the bar under the production estimator (`mean_plus_3sd`)
  * expected recall, the same statistic item 14 used
  * the observed variance split, so the decomposition can be checked directly
    at 6 folds rather than extrapolated to it

**PREDICTIONS, fixed in advance.** Bar ratio at 6 folds vs 3:
    A (exchangeable folds)          0.707
    B (blocks shrink, within rises) 0.765

**LOSING CONDITION for item 16's analysis.** If the observed ratio is **> 0.95**
— that is, more folds buy essentially nothing — the decomposition is refuted as
a guide and the "folds beat seeds" conclusion comes out of DESIGN.md. A ratio
between the two predictions confirms the approach and leaves the exact model
open. Below 0.707 means something is happening that neither model contains, and
gets written up as unexplained rather than as a win.

**NO ADOPTION FOLLOWS.** This measures a prediction. Changing `n_folds` in the
default configuration would be a separate decision with its own
pre-registration, and it would cost another full re-measurement of the headline
— item 15 took 31 runs to clean up after the last such change. Cheaper to know
the size of the prize first.

    python -m experiments.fold_count_check
"""

from __future__ import annotations

import argparse
import json

import numpy as np

BOOTSTRAP = 5_000
N_NULL = 8
PREDICTION_A = 0.707
PREDICTION_B = 0.765


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rows", type=int, default=120_000)
    p.add_argument("--n-pool", type=int, default=24)
    p.add_argument("--seeds", type=int, nargs="+", default=[14, 15, 16, 17, 18, 19])
    p.add_argument("--fold-counts", type=int, nargs="+", default=[3, 6])
    p.add_argument("--out", default="experiments/fold_count_check.json")
    args = p.parse_args()

    from afd.data.synthetic import make_synthetic
    from afd.evaluation.harness import NOISE_ESTIMATORS, EvalHarness, HarnessConfig
    from afd.evaluation.protocol import TemporalProtocol

    rng = np.random.default_rng(0)
    est = NOISE_ESTIMATORS["mean_plus_3sd"]
    out: dict = {"predictions": {"A": PREDICTION_A, "B": PREDICTION_B}, "per_seed": {}}

    for seed in args.seeds:
        frame, spec, gt = make_synthetic(n_rows=args.rows, seed=seed)
        y = frame[spec.target].to_numpy().astype(np.int8)
        row: dict = {}
        for nf in args.fold_counts:
            h = EvalHarness(
                frame=frame, y=y, spec=spec,
                protocol=TemporalProtocol(n_folds=nf, seed=seed),
                config=HarnessConfig(n_seeds=3, seed_base=seed),
            )
            h.baseline()
            nulls, per_fold = [], []
            for name, col in h._null_columns(args.n_pool, seed=7):
                res = h.score_feature(name, values=col)
                nulls.append(abs(res.delta_mean))
                M = np.zeros((nf, 3))
                for fs in res.fold_scores:
                    M[fs.fold, fs.seed - seed] = fs.with_feature - fs.baseline
                per_fold.append(M)
            nulls = np.array(nulls)
            planted = np.array([abs(h.score_feature(g.expr).delta_mean) for g in gt])

            draws = nulls[rng.choice(len(nulls), size=(BOOTSTRAP, N_NULL), replace=True)]
            bars = np.array([est(d, 0.95) for d in draws])
            recall = float((planted[None, :] > bars[:, None]).mean())
            bf = float(np.mean([M.mean(axis=1).var(ddof=1) for M in per_fold]))
            wi = float(np.mean([np.mean([M[i].var(ddof=1) for i in range(nf)])
                                for M in per_fold]))
            row[nf] = {"bar": float(bars.mean()), "recall": recall,
                       "between_fold": bf, "within_fold": wi,
                       "planted": planted.tolist()}
            print(f"seed {seed:>2} folds {nf}: bar {bars.mean():.6f}  "
                  f"recall {recall:.3f}  between {bf:.3e}  within {wi:.3e}",
                  flush=True)
        out["per_seed"][seed] = row

    a, b = args.fold_counts[0], args.fold_counts[-1]
    bars_a = np.array([out["per_seed"][s][a]["bar"] for s in args.seeds])
    bars_b = np.array([out["per_seed"][s][b]["bar"] for s in args.seeds])
    rec_a = np.array([out["per_seed"][s][a]["recall"] for s in args.seeds])
    rec_b = np.array([out["per_seed"][s][b]["recall"] for s in args.seeds])
    ratio = float(bars_b.mean() / bars_a.mean())

    print(f"\n{'=' * 70}\nRESULT ({len(args.seeds)} seeds, {a} folds vs {b})\n{'=' * 70}")
    print(f"  bar     {bars_a.mean():.6f} -> {bars_b.mean():.6f}   ratio {ratio:.3f}")
    print(f"  recall  {rec_a.mean():.3f} -> {rec_b.mean():.3f}")
    print(f"\n  predicted A (exchangeable folds)   {PREDICTION_A:.3f}")
    print(f"  predicted B (blocks shrink)        {PREDICTION_B:.3f}")
    if ratio > 0.95:
        verdict = "REFUTES item 16: more folds buy essentially nothing"
    elif ratio < PREDICTION_A:
        verdict = "BELOW both predictions: unexplained, not a win"
    elif abs(ratio - PREDICTION_A) < abs(ratio - PREDICTION_B):
        verdict = "closer to A (exchangeable folds)"
    else:
        verdict = "closer to B (within-fold variance rises as blocks shrink)"
    print(f"  VERDICT: {verdict}")

    wa = float(np.mean([out["per_seed"][s][a]["within_fold"] for s in args.seeds]))
    wb = float(np.mean([out["per_seed"][s][b]["within_fold"] for s in args.seeds]))
    print(f"\n  within-fold variance {wa:.3e} -> {wb:.3e}  ({wb / wa:.2f}x, "
          f"model B assumed 1.75x)")
    out["summary"] = {"ratio": ratio, "verdict": verdict,
                      "bar": [float(bars_a.mean()), float(bars_b.mean())],
                      "recall": [float(rec_a.mean()), float(rec_b.mean())],
                      "within_ratio": wb / wa}
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
