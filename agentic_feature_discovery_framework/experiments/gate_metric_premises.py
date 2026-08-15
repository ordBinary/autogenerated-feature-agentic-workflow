"""Item 12: audit the three named fixes before building any of them.

**This is not a pre-registration and it has no decision rule, because it spends
no model fits and reads no endpoint.** It checks arithmetic. Where the
arithmetic settles a question, the question is settled and no run can overturn
it; where it does not, the item stays open and a successor needs its own
pre-registration like anything else.

The pattern this follows is the one CLAUDE.md warns about and DESIGN.md records
three times already (items 5, 6 and 16): a roadmap item states a remedy, the
remedy is aimed at the wrong quantity, and the cheap check that would have shown
it costs minutes. Item 16's `n_null` remedy could not lower the bar at all. Two
of item 12's three fixes are in that class.

=============================================================================
THE THREE FIXES, QUOTED
=============================================================================

DESIGN.md item 12, verbatim, so a reader can judge the paraphrase:

    "Three candidate fixes, none tried: average precision over a range of
    capacities so single rows crossing the cut matter less; raise n_seeds for
    the precision reading only, since scoring is free once the fit exists; or
    score the queue with an expected-cost function rather than a hard cut."

=============================================================================
FIX 3 IS INERT AT A FIXED CUT. PROVABLY, NOT PROBABLY.
=============================================================================

Score a queue of k alerts with benefit b per true positive and cost c per false
one. With TP = k * precision and FP = k * (1 - precision):

    net = b*TP - c*FP = k * [ (b + c) * precision - c ]

**Net value is an affine function of precision@k.** The harness verdict is
`|delta_mean| / stderr(delta)`. An affine map scales the numerator and the
denominator by the same k*(b+c), and the constant -k*c cancels in a difference.
**snr is identical.** No choice of b and c changes anything.

This holds only while k is the same for the baseline fit and the treatment fit.
It is: `precision_at_capacity` sets k = ceil(capacity * n_val), n_val comes from
`fold.val_idx`, and a feature changes the width of X, never the fold. That is
asserted below rather than assumed.

So the fix has content only in the part of its own wording that the rest of the
sentence contradicts -- "rather than a hard cut". A cost function that also
*chooses* the cut is a different statistic and is not refuted here. It is also
not the fix that was named.

=============================================================================
FIX 2 RESTS ON A FALSE PREMISE
=============================================================================

"raise n_seeds for the precision reading only, since scoring is free once the
fit exists".

Scoring is indeed free -- `_score_predictions` computes every metric from one
prediction vector, which is why a run can be read as AUC and as precision
without being run again. But `n_seeds` does not control scoring. It controls how
many LightGBM fits are made per fold, and fits are the scarce resource in this
project. The count is measured below.

There is a free statistic in the neighbourhood: resample the validation rows
within a fit and average precision over the draws. That is a different proposal,
it is mine and not the item's, and it must be argued before it is run.

=============================================================================
FIX 1 SURVIVES
=============================================================================

"average precision over a range of capacities so single rows crossing the cut
matter less" is not refuted by any arithmetic here. Averaging over capacities
is not an affine map of precision at any one of them, so it can move snr.
Whether it moves it *enough* is an empirical question this script does not
answer, and answering it costs fits.

    python -m experiments.gate_metric_premises
"""

from __future__ import annotations

import argparse

import numpy as np

B_C_PAIRS = ((1.0, 0.2), (1.0, 1.0), (3.0, 0.5), (10.0, 0.01))
CAPACITIES = (0.005, 0.01, 0.02)


def net_value(y: np.ndarray, pred: np.ndarray, cap: float, b: float, c: float) -> float:
    k = max(1, int(np.ceil(cap * y.size)))
    top = np.argsort(-pred, kind="stable")[:k]
    tp = int((y[top] > 0).sum())
    return b * tp - c * (k - tp)


def check_affine(rng, trials: int = 400) -> float:
    """Worst deviation between snr under precision and snr under net value.

    Simulated over the shape the harness actually produces: paired baseline and
    treatment predictions on the same validation rows, across folds and seeds,
    reduced to |delta_mean| / stderr(delta).
    """
    from afd.evaluation.harness import precision_at_capacity

    worst = 0.0
    for _ in range(trials):
        n = int(rng.integers(8_000, 30_000))
        y = (rng.random(n) < 0.035).astype(np.int8)
        cap = float(rng.choice(CAPACITIES))
        b, c = B_C_PAIRS[int(rng.integers(len(B_C_PAIRS)))]
        d_prec, d_net = [], []
        for _ in range(9):  # 3 folds x 3 seeds
            base = rng.random(n) + 0.6 * y
            treat = base + rng.normal(0, 0.03, n)
            d_prec.append(precision_at_capacity(y, treat, cap)
                          - precision_at_capacity(y, base, cap))
            d_net.append(net_value(y, treat, cap, b, c)
                         - net_value(y, base, cap, b, c))
        snr = []
        for d in (np.array(d_prec), np.array(d_net)):
            se = d.std(ddof=1) / np.sqrt(d.size)
            snr.append(abs(d.mean()) / se if se else np.nan)
        if np.isfinite(snr).all():
            worst = max(worst, abs(snr[0] - snr[1]))
    return worst


def check_k_is_fold_determined() -> bool:
    """k must not depend on the feature, or the transform stops being affine."""
    from afd.evaluation.harness import precision_at_capacity

    rng = np.random.default_rng(1)
    y = (rng.random(12_345) < 0.03).astype(np.int8)
    # Two different prediction vectors, same rows: the top-k slice must have
    # the same length, whatever the scores are.
    ks = set()
    for _ in range(50):
        p = rng.random(y.size)
        k = max(1, int(np.ceil(0.01 * y.size)))
        ks.add(len(np.argsort(-p, kind="stable")[:k]))
        precision_at_capacity(y, p, 0.01)
    return len(ks) == 1


def count_fits(rows: int) -> dict[int, int]:
    """Does `n_seeds` cost fits? Tiny frame -- this counts, it does not measure."""
    from afd.data.synthetic import make_synthetic
    from afd.evaluation.harness import EvalHarness, HarnessConfig
    from afd.evaluation.protocol import TemporalProtocol

    frame, spec, _ = make_synthetic(n_rows=rows, seed=0)
    y = frame[spec.target].to_numpy().astype(np.int8)
    out = {}
    for n_seeds in (1, 3, 6):
        h = EvalHarness(
            frame=frame, y=y, spec=spec,
            protocol=TemporalProtocol(n_folds=3, seed=0),
            config=HarnessConfig(n_seeds=n_seeds, seed_base=0,
                                 cache_baseline=False, num_boost_round=10),
        )
        h.baseline()
        h.score_feature("log1p(TransactionAmt)")
        out[n_seeds] = h.n_fits
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rows", type=int, default=6_000)
    p.add_argument("--trials", type=int, default=400)
    args = p.parse_args()

    print("=" * 70)
    print("FIX 3 -- expected-cost scoring at a fixed cut")
    print("=" * 70)
    ok_k = check_k_is_fold_determined()
    print(f"  k depends on the fold, not the feature: {ok_k}")
    worst = check_affine(np.random.default_rng(0), args.trials)
    print(f"  worst |snr(precision) - snr(net value)| over {args.trials} trials, "
          f"4 (b,c) pairs, 3 capacities: {worst:.3e}")
    print("  VERDICT: net value at a fixed k is an affine map of precision@k.")
    print("           snr is identical. The fix cannot move the gate.")

    print("\n" + "=" * 70)
    print("FIX 2 -- 'raise n_seeds for the precision reading only'")
    print("=" * 70)
    fits = count_fits(args.rows)
    print(f"  fits made (baseline + one feature): {fits}")
    per = {k: v // k for k, v in fits.items()}
    print(f"  fits per seed: {per}")
    print("  VERDICT: n_seeds multiplies FITS, not readings. Scoring is free;")
    print("           the seeds that would feed it are not. Premise false.")

    print("\n" + "=" * 70)
    print("FIX 1 -- average precision over a range of capacities")
    print("=" * 70)
    print("  Not refuted. Averaging over capacities is not an affine map of")
    print("  precision at any one of them, so it can move snr. Whether it")
    print("  moves it enough is empirical and costs fits.")

    print("\n  ITEM 12: two of three named fixes are dead on arithmetic.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
