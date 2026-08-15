"""Which rule should turn null deltas into the accept bar? (DESIGN.md item 13)

Pre-registration. Written and committed BEFORE any number below was produced.

=============================================================================
WHY THIS NEEDS A HELD-OUT CONFIGURATION
=============================================================================

Item 7 measured four candidate estimators on the synthetic oracle at seed 0 and
found that `mean + 3 sd` cuts the false-accept rate from 14.6% to 2.0% at the
same cost and the same CV. Those numbers have been read. Adopting the rule that
wins on them would be selection against the oracle one level up, which is the
failure PROTOCOL exists to prevent, and the accept gate is the worst place in
the system to commit it.

So the decision is made on configurations whose numbers have not been looked at:

  * **False-accept side: IEEE-CIS, 120k rows.** The estimator comparison has
    never been run on IEEE. It is also the dataset the shipped number comes
    from, so it is the one that matters.
  * **True-accept side: the oracle at seeds 1, 2, 3.** Ground truth exists only
    on the oracle, and only seed 0 has been examined. Planted-feature deltas
    vary by seed; the null distribution does not vary much, so treat this as
    the weaker of the two hold-outs and read it as a power check rather than as
    independent evidence.

I have a prior about the outcome and it is stated here so it cannot be
retrofitted: I expect `mean + 3 sd` to win the false-accept comparison and I
expect it to be at risk on the true-accept constraint. If the held-out data
disagrees, the held-out data decides.

=============================================================================
THE DECISION RULE (pre-registered)
=============================================================================

Candidates, fixed in advance, no others considered afterwards:

    quantile_0.95   (current)
    max
    mean_plus_2sd
    mean_plus_3sd

**CONSTRAINT (must hold, evaluated first).** On EVERY held-out oracle seed
(1, 2, 3), every planted feature must still be accepted when the bar lands at
the **97.5th percentile** of its own bootstrap distribution. The upper end is
used rather than the mean because the bar is a draw: a genuine discovery should
survive an unlucky calibration, not merely an average one.

**SELECTION.** Among the estimators that satisfy the constraint, adopt the one
with the lowest **false-accept rate on IEEE** — the share of held-out null
features that clear a bar built from an independent 8.

**LOSING CONDITION.** If no candidate satisfies the constraint, or if no
satisfying candidate has a lower IEEE false-accept rate than `quantile_0.95`,
**the gate stays exactly as it is** and this is written up as a negative
result. A tie goes to the incumbent.

**ONE SHOT.** Whatever this returns is what gets recorded. No re-running with
a different candidate set, a different percentile, or a different seed set. If
the rule turns out to be badly specified, that is a finding about the rule and
it stands.

=============================================================================
WHAT ADOPTING A NEW ESTIMATOR WOULD COST
=============================================================================

Stated in advance so it is not discovered as a surprise afterwards: changing
the estimator changes the bar, so **every accept decision after this differs
from every accept decision before it.** Run-to-run comparisons that span the
change are not valid. The five-seed IEEE result (+0.00451 ± 0.00208) and the
26-seed oracle variance (+0.03622 ± 0.01562) were measured under
`quantile_0.95` and do not transfer.

That cost is why the constraint comes first and the improvement second.

    python -m experiments.band_estimator_check
"""

from __future__ import annotations

import argparse
import json

import numpy as np

BOOTSTRAP = 20_000
N_NULL = 8  # the production value; not a variable here
CONSTRAINT_PCT = 97.5

ESTIMATORS = {
    "quantile_0.95": lambda d: float(np.quantile(d, 0.95)),
    "max": lambda d: float(np.max(d)),
    "mean_plus_2sd": lambda d: float(np.mean(d) + 2.0 * np.std(d, ddof=1)),
    "mean_plus_3sd": lambda d: float(np.mean(d) + 3.0 * np.std(d, ddof=1)),
}


def null_pool(harness, n_pool: int, seed: int = 7) -> np.ndarray:
    deltas = []
    for name, col in harness._null_columns(n_pool, seed=seed):
        deltas.append(abs(harness.score_feature(name, values=col).delta_mean))
    return np.array(deltas)


def bar_distribution(deltas: np.ndarray, fn, rng) -> np.ndarray:
    draws = rng.choice(len(deltas), size=(BOOTSTRAP, N_NULL), replace=True)
    return np.array([fn(row) for row in deltas[draws]])


def false_accept_rate(deltas: np.ndarray, fn, rng, n_trials: int = 2000) -> float:
    """Share of held-out nulls clearing a bar built from an independent 8."""
    draws = rng.choice(len(deltas), size=(n_trials, N_NULL), replace=True)
    rates = []
    for row in draws:
        bar = fn(deltas[row])
        others = np.delete(deltas, np.unique(row))
        if others.size:
            rates.append(float((others > bar).mean()))
    return float(np.mean(rates))


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n-pool-ieee", type=int, default=48)
    p.add_argument("--n-pool-oracle", type=int, default=32)
    p.add_argument("--rows", type=int, default=120_000)
    p.add_argument("--oracle-seeds", type=int, nargs="+", default=[1, 2, 3])
    p.add_argument("--out", default="experiments/band_estimator_check.json")
    args = p.parse_args()

    from afd.data.ieee import load_ieee
    from afd.data.synthetic import make_synthetic
    from afd.evaluation.harness import EvalHarness, HarnessConfig
    from afd.evaluation.protocol import TemporalProtocol

    rng = np.random.default_rng(0)
    payload: dict = {"constraint_pct": CONSTRAINT_PCT, "n_null": N_NULL}

    # -- constraint side: oracle seeds with ground truth --------------------
    print("=== CONSTRAINT: do planted features survive an unlucky bar? ===")
    constraint_ok = {k: True for k in ESTIMATORS}
    payload["oracle"] = {}
    for seed in args.oracle_seeds:
        frame, spec, gt = make_synthetic(n_rows=args.rows, seed=seed)
        y = frame[spec.target].to_numpy().astype(np.int8)
        h = EvalHarness(
            frame=frame, y=y, spec=spec,
            protocol=TemporalProtocol(n_folds=3, seed=seed),
            config=HarnessConfig(n_seeds=3, seed_base=seed),
        )
        h.baseline()
        deltas = null_pool(h, args.n_pool_oracle)
        planted = {g.expr: abs(h.score_feature(g.expr).delta_mean) for g in gt}
        weakest = min(planted.values())
        payload["oracle"][seed] = {"planted": planted, "nulls": deltas.tolist()}
        print(f"\n  seed {seed}: weakest planted |delta| = {weakest:.6f}")
        for label, fn in ESTIMATORS.items():
            hi = float(np.percentile(bar_distribution(deltas, fn, rng), CONSTRAINT_PCT))
            n_lost = sum(1 for d in planted.values() if d <= hi)
            ok = n_lost == 0
            constraint_ok[label] &= ok
            print(f"    {label:>16}  bar@p{CONSTRAINT_PCT:g} {hi:.6f}  "
                  f"planted lost: {n_lost}  {'ok' if ok else 'FAILS'}")

    # -- selection side: IEEE false-accept rate -----------------------------
    print("\n=== SELECTION: false-accept rate on IEEE-CIS (held out) ===")
    frame, spec = load_ieee(sample_rows=args.rows)
    y = frame[spec.target].to_numpy().astype(np.int8)
    h = EvalHarness(
        frame=frame, y=y, spec=spec,
        protocol=TemporalProtocol(n_folds=3, seed=0),
        config=HarnessConfig(n_seeds=3, seed_base=0),
    )
    h.baseline()
    ieee = null_pool(h, args.n_pool_ieee)
    payload["ieee_nulls"] = ieee.tolist()
    print(f"  |delta| over {len(ieee)} IEEE nulls: median {np.median(ieee):.6f} "
          f"max {ieee.max():.6f}\n")

    rows = {}
    print(f"{'estimator':>16} {'bar mean':>10} {'CV':>6} {'false-accept':>13} "
          f"{'constraint':>11}")
    for label, fn in ESTIMATORS.items():
        bars = bar_distribution(ieee, fn, rng)
        far = false_accept_rate(ieee, fn, rng)
        rows[label] = {
            "bar_mean": float(bars.mean()),
            "cv": float(bars.std(ddof=1) / bars.mean()),
            "false_accept_ieee": far,
            "constraint_ok": bool(constraint_ok[label]),
        }
        print(f"{label:>16} {bars.mean():>10.6f} {bars.std(ddof=1)/bars.mean():>6.2f} "
              f"{far:>12.3f} {'ok' if constraint_ok[label] else 'FAILS':>11}")
    payload["ieee"] = rows

    # -- apply the pre-registered rule --------------------------------------
    eligible = {k: v for k, v in rows.items() if v["constraint_ok"]}
    incumbent = rows["quantile_0.95"]
    print("\n=== VERDICT under the pre-registered rule ===")
    if not eligible:
        verdict, winner = "KEEP quantile_0.95 (no candidate satisfies the constraint)", None
    else:
        winner = min(eligible, key=lambda k: eligible[k]["false_accept_ieee"])
        if winner == "quantile_0.95":
            verdict, winner = "KEEP quantile_0.95 (incumbent already best)", None
        elif eligible[winner]["false_accept_ieee"] >= incumbent["false_accept_ieee"]:
            verdict, winner = "KEEP quantile_0.95 (no eligible candidate beats it)", None
        else:
            verdict = (
                f"ADOPT {winner}: false-accept "
                f"{incumbent['false_accept_ieee']:.3f} -> "
                f"{eligible[winner]['false_accept_ieee']:.3f} on IEEE"
            )
    print(f"  {verdict}")
    payload["verdict"] = verdict
    payload["winner"] = winner

    with open(args.out, "w") as fh:
        json.dump(payload, fh, indent=2)
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
