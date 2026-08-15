"""Free proposal-level costing of the item-8 successor (structure prior).

No model fits, no holdout -- the same cheap endpoint item 8 used to predict its
holdout sd ratio (key_prior_check.py) BEFORE spending 26x2 seeds, and correctly
called that run UNRESOLVED without running it. This does the same for the
structure prior, so the expensive run is only launched if the free prediction
clears the bar.

=============================================================================
THE BAR, WRITTEN BEFORE THE PREDICTION IS READ
=============================================================================

Item 8's endpoint is the between-seed sd of the holdout delta, and its pass bar
is a fall of at least a third: sd ratio <= 0.67. The free predictor, from the
r = 0.91 link between holdout delta and signal-key mentions (DESIGN.md Part 3):

    predicted_sd_ratio = sqrt(0.83 * mention_sd_ratio**2 + 0.17)

where mention_sd_ratio = sd(card_id mentions, struct arm) / sd(card_id mentions,
control arm). The cardinality prior alone predicted 0.801 -> UNRESOLVED. The
structure prior is worth the 26x2 seeds ONLY IF:

    predicted_sd_ratio <= 0.67.

Above 0.67 is a FREE KILL: record it, do NOT spend the run. This is decided by
the arithmetic below, not re-argued after it.

A necessary second reading, because item 8's failure was concentration not
level: the prior must move budget onto card_id and NOT onto the same-cardinality
decoys. So decoy mentions and near-unique share are reported per arm; a struct
arm that lifts card_id while also lifting decoys has not fixed item 8.

This prediction does not replace the experiment and cannot -- r = 0.91 explains
83% of run-level variance, not all of it, and the critic's refinement adds
variance the proposal survey cannot see. Whatever it says, the run stays
pre-registered separately before any fit.
"""

from __future__ import annotations

import argparse
import collections
import warnings

import numpy as np

from experiments.key_prior_check import key_subexprs

N_SEEDS = 120
N_PER_SEED = 30
ARMS = ("control", "card", "struct")
PASS_BAR = 0.67


def survey(frame, spec, cardinality, structure, arm: str) -> dict:
    from afd.agents.planner import TemplatePlanner
    from afd.contracts import RunState

    kc = None if arm == "control" else cardinality
    ks = structure if arm == "struct" else None
    card_ment, decoy_ment, ratios = [], [], []
    top = collections.Counter()
    for seed in range(N_SEEDS):
        planner = TemplatePlanner(seed=seed, key_cardinality=kc, key_structure=ks)
        drawn = [k for cand in planner.propose(spec, RunState(), n=N_PER_SEED)
                 for k in key_subexprs(cand.expr)]
        top.update(drawn)
        card_ment.append(sum(1 for k in drawn if "card_id" in k))
        decoy_ment.append(sum(1 for k in drawn if "dkey_" in k))
        ratios.extend(cardinality(k) / spec.n_rows for k in drawn)
    card_ment = np.array(card_ment, float)
    decoy_ment = np.array(decoy_ment, float)
    r = np.array(ratios, float)
    return {
        "card_mean": card_ment.mean(), "card_sd": card_ment.std(ddof=1),
        "decoy_mean": decoy_ment.mean(),
        "near_unique_share": float((r > 0.10).mean()) if len(r) else 0.0,
        "top": top.most_common(5),
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rows", type=int, default=120_000)
    p.add_argument("--distractors", type=int, default=3)
    args = p.parse_args()
    warnings.filterwarnings("ignore")

    from afd.agents.planner import frame_key_cardinality, frame_key_structure
    from afd.data.synthetic import make_synthetic

    frame, spec, _ = make_synthetic(
        n_rows=args.rows, seed=0, n_distractor_keys=args.distractors)
    cardinality = frame_key_cardinality(frame, spec)
    structure = frame_key_structure(frame, spec)

    res = {arm: survey(frame, spec, cardinality, structure, arm) for arm in ARMS}

    print(f"\n{'=' * 74}\nSTRUCTURE PRIOR, FREE COSTING "
          f"({N_SEEDS} seeds x {N_PER_SEED}, oracle + {args.distractors} decoys)\n{'=' * 74}")
    print(f"  {'arm':8s}  {'card_id ment':>18s}  {'decoy ment':>11s}  {'near-uniq share':>15s}")
    for arm in ARMS:
        r = res[arm]
        print(f"  {arm:8s}  {r['card_mean']:6.2f} +- {r['card_sd']:5.2f}       "
              f"{r['decoy_mean']:6.2f}       {r['near_unique_share']:8.3f}")

    ctrl_sd = res["control"]["card_sd"]
    for arm in ("card", "struct"):
        ratio = res[arm]["card_sd"] / ctrl_sd if ctrl_sd else float("nan")
        pred = float(np.sqrt(0.83 * ratio ** 2 + 0.17))
        verdict = "CLEARS bar -> run is worth pre-registering" if pred <= PASS_BAR \
            else "ABOVE bar -> FREE KILL, do not spend the run"
        print(f"\n  {arm:6s} vs control:  mention_sd_ratio {ratio:.3f}  "
              f"-> predicted holdout sd ratio {pred:.3f}  (bar <= {PASS_BAR})")
        print(f"         {verdict}")

    # concentration check: struct must lift card_id WITHOUT lifting decoys
    d_ctrl, d_struct = res["control"]["decoy_mean"], res["struct"]["decoy_mean"]
    c_ctrl, c_struct = res["control"]["card_mean"], res["struct"]["card_mean"]
    print(f"\n  concentration:  card_id {c_ctrl:.2f} -> {c_struct:.2f}   "
          f"decoys {d_ctrl:.2f} -> {d_struct:.2f}")
    print("  (item 8 failed by lifting decoys too; struct must not repeat that)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
