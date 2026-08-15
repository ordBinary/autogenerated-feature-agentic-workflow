"""Item 14: re-decide the noise-band estimator, on a rule that can still fail.

Pre-registration. Written and committed BEFORE any number below was produced.

=============================================================================
WHY ITEM 13 HAD TO BE REDONE, AND WHAT IS DIFFERENT HERE
=============================================================================

Item 13's constraint was absolute — every planted feature must survive a bar at
the 97.5th percentile — and it was written without checking that the incumbent
meets it. It does not: on oracle seed 2 the current gate rejects
`count_by(combine(card_id, addr_id))`, which is genuinely planted. So the rule
eliminated the status quo along with every alternative and returned "none of
the above", which reads like a decision and is not one.

Two changes follow.

**The constraint is relative to the incumbent, not absolute.** The question is
not "does this estimator find everything" — nothing does — but "does it find
materially less than what we already run".

**The decision hinges on a quantity that has NOT been read.** This is the part
that matters, and it is why the rule is shaped the way it is. The IEEE
false-accept rates are known: 0.146 / 0.122 / 0.082 / 0.031 for
quantile_0.95 / max / mean+2sd / mean+3sd. Any threshold placed on *those*
numbers picks the winner deterministically, and writing such a rule now would
be selection with a pre-registration wrapped around it. **Expected recall has
never been measured for any estimator.** The rule below therefore treats the
false-accept rates as fixed known inputs and puts its only free parameter on
recall.

If that still feels like too much freedom, it should — see LIMITS at the end.

=============================================================================
THE DECISION RULE (pre-registered)
=============================================================================

**Statistic.** For each estimator and each seed, bootstrap the bar from that
seed's null pool, then take **expected recall** = the mean over bootstrap draws
of (fraction of planted features whose |delta| exceeds the bar). Expected
recall, not recall at some percentile: item 13 failed partly by judging on one
extreme of the bar's distribution, and the mean over the distribution is what a
run actually experiences.

**Configuration.** Oracle seeds 4–13, none of which has been examined for this
question. Seeds 0–3 are burned: 0 by item 7, 1–3 by item 13.

**Constraint (relative).** A candidate is eligible if its mean expected recall
across the ten seeds is at least **0.90 ×** the incumbent's. Declared, not
tuned, and it is a preference rather than a measurement: this framework exists
to discover features, and giving up more than one in ten of what it currently
finds is too high a price for a cleaner gate. Someone who values precision more
would set it lower and should say so out loud.

**Selection.** Among eligible candidates, adopt the one with the lowest IEEE
false-accept rate (known, fixed, listed above). Ties to the incumbent.

**Losing condition.** If no candidate other than `quantile_0.95` is eligible,
**the gate stays** and this is a negative result. The incumbent is eligible by
definition — a relative constraint cannot eliminate its own reference point,
which is exactly the defect being fixed.

**One shot.** No re-running with a different recall bar, a different seed
range, or a different statistic.

=============================================================================
PRIOR, RECORDED SO IT CANNOT BE RETROFITTED
=============================================================================

I expect `mean_plus_3sd` to fail the constraint. `count_by(combine(...))` is
one of four planted features, so losing it outright costs 0.25 of recall and
the 0.90 bar allows 0.10. I expect `mean_plus_2sd` to be marginal and `max` to
pass easily. If `max` is the only eligible improvement it is a small one:
0.122 against 0.146.

If the data disagrees with any of this, the data decides.

=============================================================================
LIMITS OF THIS EXPERIMENT, STATED IN ADVANCE
=============================================================================

**The hold-out is weaker than item 13's.** Ten fresh seeds of the same
generator are not an independent configuration; they are more draws from a
distribution whose shape I have now seen four times. This design controls for
selecting on *recall*, which is unmeasured. It does not and cannot restore
innocence about the false-accept side.

**Choosing a point on a measured frontier is a preference, not a finding.**
Once recall is measured, the trade-off is fully characterised and the remaining
question — how much recall is a percentage point of precision worth — is a
value judgment. The 0.90 bar is where that judgment is written down. It is not
derived from anything, and a different owner could justify 0.80 or 0.95.

**If this returns KEEP again, the estimator question should be considered
closed on this evidence**, not re-opened with a third rule. At that point the
useful work is elsewhere: DESIGN.md's finding that at these effect sizes the
bar rather than the planner is the binding constraint on discovery.

    python -m experiments.band_recall_check
"""

from __future__ import annotations

import argparse
import json

import numpy as np

BOOTSTRAP = 5_000
N_NULL = 8
RECALL_BAR = 0.90

# Measured in item 13 on IEEE-CIS. Fixed inputs here, not free parameters.
IEEE_FALSE_ACCEPT = {
    "quantile_0.95": 0.146,
    "max": 0.122,
    "mean_plus_2sd": 0.082,
    "mean_plus_3sd": 0.031,
}

ESTIMATORS = {
    "quantile_0.95": lambda d: np.quantile(d, 0.95, axis=1),
    "max": lambda d: np.max(d, axis=1),
    "mean_plus_2sd": lambda d: d.mean(axis=1) + 2.0 * d.std(axis=1, ddof=1),
    "mean_plus_3sd": lambda d: d.mean(axis=1) + 3.0 * d.std(axis=1, ddof=1),
}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rows", type=int, default=120_000)
    p.add_argument("--n-pool", type=int, default=32)
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(4, 14)))
    p.add_argument("--out", default="experiments/band_recall_check.json")
    args = p.parse_args()

    from afd.data.synthetic import make_synthetic
    from afd.evaluation.harness import EvalHarness, HarnessConfig
    from afd.evaluation.protocol import TemporalProtocol

    rng = np.random.default_rng(0)
    per_seed: dict[int, dict[str, float]] = {}
    detail: dict = {}

    for seed in args.seeds:
        frame, spec, gt = make_synthetic(n_rows=args.rows, seed=seed)
        y = frame[spec.target].to_numpy().astype(np.int8)
        h = EvalHarness(
            frame=frame, y=y, spec=spec,
            protocol=TemporalProtocol(n_folds=3, seed=seed),
            config=HarnessConfig(n_seeds=3, seed_base=seed),
        )
        h.baseline()
        nulls = np.array([
            abs(h.score_feature(n, values=c).delta_mean)
            for n, c in h._null_columns(args.n_pool, seed=7)
        ])
        planted = np.array([abs(h.score_feature(g.expr).delta_mean) for g in gt])

        draws = nulls[rng.choice(len(nulls), size=(BOOTSTRAP, N_NULL), replace=True)]
        row = {}
        for label, fn in ESTIMATORS.items():
            bars = fn(draws)                       # (BOOTSTRAP,)
            # fraction of planted features above the bar, averaged over draws
            row[label] = float((planted[None, :] > bars[:, None]).mean())
        per_seed[seed] = row
        detail[seed] = {"nulls": nulls.tolist(),
                        "planted": {g.expr: float(d) for g, d in zip(gt, planted)}}
        print(f"seed {seed:>2}  " + "  ".join(
            f"{k}={v:.3f}" for k, v in row.items()), flush=True)

    print(f"\n=== expected recall over {len(args.seeds)} fresh seeds ===")
    print(f"{'estimator':>16} {'recall':>8} {'sd':>7} {'vs incumbent':>13} "
          f"{'IEEE FA':>9} {'eligible':>9}")
    means = {k: float(np.mean([per_seed[s][k] for s in args.seeds]))
             for k in ESTIMATORS}
    sds = {k: float(np.std([per_seed[s][k] for s in args.seeds], ddof=1))
           for k in ESTIMATORS}
    inc = means["quantile_0.95"]
    rows = {}
    for label in ESTIMATORS:
        rel = means[label] / inc if inc else float("nan")
        eligible = rel >= RECALL_BAR
        rows[label] = {
            "recall": means[label], "sd": sds[label], "relative": rel,
            "ieee_false_accept": IEEE_FALSE_ACCEPT[label], "eligible": bool(eligible),
        }
        print(f"{label:>16} {means[label]:>8.3f} {sds[label]:>7.3f} "
              f"{rel:>12.3f} {IEEE_FALSE_ACCEPT[label]:>9.3f} "
              f"{'yes' if eligible else 'no':>9}")

    eligible = {k: v for k, v in rows.items() if v["eligible"] and k != "quantile_0.95"}
    print(f"\n=== VERDICT under the pre-registered rule (bar {RECALL_BAR}) ===")
    if not eligible:
        verdict, winner = "KEEP quantile_0.95 (no eligible alternative)", None
    else:
        winner = min(eligible, key=lambda k: eligible[k]["ieee_false_accept"])
        if eligible[winner]["ieee_false_accept"] >= IEEE_FALSE_ACCEPT["quantile_0.95"]:
            verdict, winner = "KEEP quantile_0.95 (no eligible candidate beats it)", None
        else:
            verdict = (
                f"ADOPT {winner}: IEEE false-accept "
                f"{IEEE_FALSE_ACCEPT['quantile_0.95']:.3f} -> "
                f"{eligible[winner]['ieee_false_accept']:.3f}, "
                f"recall {inc:.3f} -> {rows[winner]['recall']:.3f}"
            )
    print(f"  {verdict}")

    with open(args.out, "w") as fh:
        json.dump({"recall_bar": RECALL_BAR, "per_seed": per_seed,
                   "summary": rows, "verdict": verdict, "winner": winner,
                   "detail": detail}, fh, indent=2)
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
