"""How noisy is the accept/reject bar itself? (DESIGN.md item 7)

The band is `np.quantile(|delta|, 0.95)` over `n_null=8` worthless features.
Two properties follow, and only one of them was intended.

**Intended.** With 8 points the 0.95 quantile is essentially the maximum, which
buys a conservative gate: a false accept contaminates every later comparison,
a false reject costs one more proposal.

**Not intended, and this is the item.** With n=8, numpy's linear interpolation
puts q=0.95 at position 0.95*(8-1) = 6.65 — strictly between the 7th and 8th
largest. So **exactly one null column sits above the band, always, whatever the
metric and whatever the data.** It is an artefact of the estimator, not a
finding about the data, and DESIGN.md previously recorded it as an observation
about the precision experiment when it is true of every run ever made.

The band is also a single realisation with no uncertainty attached. Every
accept decision in this project has been made against a bar that was itself a
draw from a distribution nobody had measured.

WHAT THIS SCRIPT MEASURES. It is a measurement, not a gate change, so it has no
losing condition — nothing here decides anything. Any change to the estimator
that follows must be pre-registered separately (protocol rule 1).

Score a large pool of null features once, then bootstrap-resample groups of 8
from that pool. That gives the sampling distribution of the band at the real
n_null, for the price of one pool rather than one run per replicate.

Reported:
  1. sd and 95% interval of the band at n_null=8, and how the interval
     compares with the feature effects the band is asked to judge.
  2. The same for candidate estimators: max, 0.95 quantile, and a
     mean+k*sd parametric form that uses all 8 points instead of the top 2.
  3. The false-accept rate each estimator would give — the share of *other*
     null features that clear a band built from an independent 8.
  4. n_null needed to bring the band's own spread under a stated fraction of
     itself, so the cost of a tighter bar is known before anyone pays it.

    python -m experiments.noise_band_check --n-pool 48
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from afd.data.synthetic import make_synthetic
from afd.evaluation.harness import EvalHarness, HarnessConfig
from afd.evaluation.protocol import TemporalProtocol

BOOTSTRAP = 20_000


def estimators() -> dict:
    """Candidate bar-from-nulls rules. Each takes |delta| values, returns a bar."""
    return {
        "quantile_0.95": lambda d: float(np.quantile(d, 0.95)),
        "max": lambda d: float(np.max(d)),
        "mean_plus_2sd": lambda d: float(np.mean(d) + 2.0 * np.std(d, ddof=1)),
        "mean_plus_3sd": lambda d: float(np.mean(d) + 3.0 * np.std(d, ddof=1)),
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rows", type=int, default=120_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-seeds", type=int, default=3)
    p.add_argument("--folds", type=int, default=3)
    p.add_argument("--n-pool", type=int, default=48)
    p.add_argument("--n-null", type=int, default=8, help="the production value")
    p.add_argument("--out", default="experiments/noise_band_check.json")
    args = p.parse_args()

    frame, spec, ground_truth = make_synthetic(n_rows=args.rows, seed=args.seed)
    y = frame[spec.target].to_numpy().astype(np.int8)
    h = EvalHarness(
        frame=frame,
        y=y,
        spec=spec,
        protocol=TemporalProtocol(n_folds=args.folds, seed=args.seed),
        config=HarnessConfig(n_seeds=args.n_seeds, seed_base=args.seed),
    )
    h.baseline()

    print(f"scoring {args.n_pool} null features (pool)...")
    deltas = []
    for name, col in h._null_columns(args.n_pool, seed=7):
        deltas.append(abs(h.score_feature(name, values=col).delta_mean))
    deltas = np.array(deltas)
    print(f"  |delta| over nulls: median {np.median(deltas):.6f}  "
          f"max {deltas.max():.6f}  sd {deltas.std(ddof=1):.6f}\n")

    # -- planted features, for scale: what is the band being asked to judge? --
    planted = {}
    for gt in ground_truth:
        try:
            planted[gt.expr] = abs(h.score_feature(gt.expr).delta_mean)
        except Exception:
            pass

    rng = np.random.default_rng(0)
    draws = rng.choice(len(deltas), size=(BOOTSTRAP, args.n_null), replace=True)
    sampled = deltas[draws]

    print(f"=== the band's own distribution at n_null={args.n_null} ===")
    print(f"{'estimator':>16} {'mean':>10} {'sd':>10} {'95% interval':>22} {'CV':>7}")
    results = {}
    for label, fn in estimators().items():
        bars = np.array([fn(row) for row in sampled])
        lo, hi = np.percentile(bars, [2.5, 97.5])
        cv = bars.std(ddof=1) / bars.mean()
        results[label] = {
            "mean": float(bars.mean()),
            "sd": float(bars.std(ddof=1)),
            "lo": float(lo),
            "hi": float(hi),
            "cv": float(cv),
        }
        print(f"{label:>16} {bars.mean():>10.6f} {bars.std(ddof=1):>10.6f} "
              f"{lo:>10.6f}-{hi:<11.6f} {cv:>6.2f}")

    # -- false accepts: nulls that clear a band built from an independent 8 ---
    print(f"\n=== share of null features that clear the bar ===")
    print("(a bar that admits nulls is a bar that admits junk; 'by construction'")
    print(" is the share forced by the estimator's own interpolation)")
    for label, fn in estimators().items():
        rate = []
        forced = []
        for row_idx in draws[:2000]:
            bar = fn(deltas[row_idx])
            others = np.delete(deltas, np.unique(row_idx))
            rate.append(float((others > bar).mean()))
            forced.append(float((deltas[row_idx] > bar).mean()))
        results[label]["false_accept_rate"] = float(np.mean(rate))
        results[label]["nulls_above_own_bar"] = float(np.mean(forced))
        print(f"{label:>16}  held-out nulls above bar {np.mean(rate):>7.3f}   "
              f"of its own 8: {np.mean(forced):>6.3f}")

    print(f"\n=== what the band is judging (planted features, same fits) ===")
    for expr, d in sorted(planted.items(), key=lambda kv: -kv[1]):
        q = results["quantile_0.95"]
        verdict = "accept" if d > q["hi"] else ("reject" if d < q["lo"] else "DEPENDS ON THE DRAW")
        print(f"  |delta| {d:.6f}  {verdict:<20} {expr[:52]}")

    # -- how much would a tighter bar cost? ---------------------------------
    print(f"\n=== n_null needed for the band's CV to fall below a target ===")
    print(f"{'target CV':>10} {'n_null':>8} {'extra fits vs 8':>17}")
    for target in (0.30, 0.20, 0.15, 0.10):
        found = None
        for n in range(4, len(deltas) + 1):
            d2 = rng.choice(len(deltas), size=(4000, n), replace=True)
            bars = np.array([np.quantile(deltas[r], 0.95) for r in d2])
            if bars.std(ddof=1) / bars.mean() <= target:
                found = n
                break
        extra = f"+{found - 8}" if found else f">{len(deltas) - 8}"
        print(f"{target:>10.2f} {str(found or '>' + str(len(deltas))):>8} {extra:>17}")

    payload = {
        "n_pool": args.n_pool,
        "n_null": args.n_null,
        "null_deltas": deltas.tolist(),
        "planted": planted,
        "estimators": results,
    }
    with open(args.out, "w") as fh:
        json.dump(payload, fh, indent=2)
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
