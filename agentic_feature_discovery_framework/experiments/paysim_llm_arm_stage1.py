"""Stage 1 of paysim_llm_arm_prereg.md — free, no holdout.

Precondition for the LLM-vs-control contrast: is the mule/velocity family over
`nameDest` reachable-and-real on the paysim-core base? This scores the family's
CEILING — a pre-specified set of well-specified destination aggregations, scored
by hand on the full 1.06M frame — against the per-seed noise band. A hand-built
feature scored at full rows is not screen-limited (the 50k screen only pre-filters
the planner), so this measures the best a perfectly-specified mule feature could
do; if even that is sub-band, no planner (LLM or random) can win with it and
Stage 2 is pointless.

The mule family is NAMED here before running, so this is a ceiling measurement of
a pre-specified family, not a fishing expedition. Feasibility put the best
planner-reached member at +0.00216 = 56% of a 0.00385 band; the number to beat is
100% of each seed's band.

Gate (pre-registered): PASS if the best mule feature clears the per-seed band on
>= 2 of 3 throwaway seeds (93, 94, 95 -- not 90/91, the item-11 probe's).
"""
from __future__ import annotations

import json
import sys

import numpy as np

from afd.data.paysim import PAYSIM_CORE, load_paysim
from afd.evaluation.harness import EvalHarness, HarnessConfig
from afd.evaluation.protocol import TemporalProtocol

ROWS = 1_060_000
SEEDS = (93, 94, 95)
OUT = "experiments/paysim_llm_arm_stage1.json"

# Pre-specified well-specified members of the mule / destination-velocity family.
# Named before running. Two are the feasibility-named forms; the rest are the
# obvious velocity / aggregation specifications over the destination entity.
MULE_FAMILY = [
    "cum_count_by(nameDest)",                    # destination velocity
    "cmean_by(amount, nameDest)",                # avg prior amount to dest
    "cmax_by(amount, nameDest)",                 # max prior amount to dest
    "cstd_by(amount, nameDest)",                 # amount variability to dest
    "cmax_by(newbalanceOrig, nameDest)",         # feasibility-named
    "delta_prev_by(oldbalanceOrg, nameDest)",    # feasibility-named
    "time_since_prev_by(TransactionDT, nameDest)",  # inter-arrival to dest
    "cratio_to_mean_by(amount, nameDest)",       # amount vs dest's typical
]


def run_seed(frame, spec, y, base_columns, seed) -> dict:
    protocol = TemporalProtocol(n_folds=3, seed=seed, purge_seconds=3600.0)
    harness = EvalHarness(
        frame=frame, y=y, spec=spec, protocol=protocol,
        config=HarnessConfig(n_seeds=3, seed_base=seed, metric="auc"),
        base_columns=base_columns,
    )
    band = harness.calibrate_noise(n_null=8)
    scores = []
    for expr in MULE_FAMILY:
        r = harness.score_feature(expr)
        scores.append({"expr": expr, "delta": float(r.delta_mean),
                       "snr": float(r.snr), "pct_band": 100 * r.delta_mean / band})
    best = max(scores, key=lambda s: s["delta"])
    clears = best["delta"] > band
    print(f"seed {seed}: band {band:.5f}  best {best['delta']:+.5f} "
          f"({best['pct_band']:+.0f}% band) {'CLEARS' if clears else 'below'}  "
          f"[{best['expr']}]", flush=True)
    for s in sorted(scores, key=lambda s: -s["delta"]):
        print(f"    {s['delta']:+.5f} ({s['pct_band']:+.0f}%)  {s['expr']}")
    return {"seed": seed, "band": band, "best": best, "clears": clears,
            "scores": scores}


def main() -> int:
    frame, spec = load_paysim(sample_rows=ROWS)
    y = frame[spec.target].to_numpy().astype(np.int8)
    present = set(frame.columns)
    base_columns = [c for c in PAYSIM_CORE if c in present]
    print(f"rows={frame.height} base={base_columns}\n"
          f"mule family ({len(MULE_FAMILY)} pre-specified forms), seeds {SEEDS}\n")

    try:
        rows = json.load(open(OUT)).get("rows", [])
    except Exception:
        rows = []
    done = {r["seed"] for r in rows}
    for seed in SEEDS:
        if seed in done:
            print(f"seed {seed}: already done, skip", flush=True)
            continue
        r = run_seed(frame, spec, y, base_columns, seed)
        rows.append(r)
        json.dump({"rows": rows}, open(OUT, "w"), indent=2)

    n_clear = sum(r["clears"] for r in rows)
    gate = ("PASS (proceed to Stage 2)" if n_clear >= 2
            else "FAIL (no clean LLM venue on PaySim; do not run Stage 2)")
    print(f"\nSTAGE 1: best mule feature clears the band on {n_clear}/{len(rows)} "
          f"seeds -> {gate}")
    json.dump({"rows": rows, "n_clear": n_clear, "gate": gate},
              open(OUT, "w"), indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
