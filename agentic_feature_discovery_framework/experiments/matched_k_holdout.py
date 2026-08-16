"""Item 10 follow-up: LLM per-feature quality at matched k, on the holdout.

The RUNNER for `experiments/matched_k_holdout_prereg.md`, which was committed
first and fixes every design choice below. This file only implements it. No
number in it existed when it was written.

=============================================================================
WHAT THIS ADDS OVER llm_arm.py
=============================================================================

Same machinery, same blinding rule (inherited verbatim -- `AgentBridgeClient`
and `_accepted_exprs` are imported, not re-implemented, so the arm cannot drift).
Two differences, both from the pre-registration:

  * Fresh seeds 200-211 (n=12). 100-105's holdout is spent; reusing them with a
    new protocol object is the exact failure `take_holdout_for` stops.

  * Four arms scored on ONE holdout per seed, declared before any score:
        base          the fixed reference
        control       the random arm's whole accepted set (k_control features)
        llm_matched   the FIRST k_control of the LLM's accepts, acceptance order
        llm_full      the LLM's whole accepted set -- a free re-read of the
                      item-10 total gain on fresh seeds, no extra holdout look

The LLM planner runs ONCE per seed; llm_matched and llm_full are both derived
from its one accepted list, so the matched arm costs no extra agent-bridge calls.

**The matching rule is by construction, not post-hoc.** llm_matched =
accepted_llm[:k_control], in acceptance order (`orch.run().accepted` is
append-ordered). NOT top-k by validation delta -- ranking on the statistic the
loop already optimised is selection, and re-introduces the bias this experiment
exists to remove. If k_control == 0, both control and llm_matched are the empty
set -> delta 0.0, and the seed is kept.

=============================================================================
ENDPOINT AND LOSING CONDITION (pre-registered)
=============================================================================

PRIMARY: paired holdout AUC gain over base, llm_matched - control, across 12
seeds. Report mean, se, paired t, sign count.

LOSING CONDITION: |t| < 2.0 -> per-feature claim UNRESOLVED at n=12; item 10's
advantage localises to feature quantity, and CLAUDE.md's caveat is upgraded from
"flagged, biased evidence" to "measured, holdout-clean". t >= 2 & mean > 0 ->
per-feature quality is real and the caveat is removed.

llm_full - control is reported too, as the item-10-style anchor, but the PRIMARY
is the matched contrast. ONE SHOT: no re-run with a different seed range or rule.
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np

from experiments.llm_arm import AgentBridgeClient, _accepted_exprs

N_SEEDS = 12
SEED_BASE = 200
ROWS = 120_000
ITERATIONS = 2
PROPOSALS = 20
EVALUATIONS = 40
# The two arms that require a discovery run. llm_matched / llm_full are derived
# from the llm arm's accepted list, not run separately.
RUN_ARMS = ("control", "llm")
# The four arms scored on the holdout, declared to take_holdout_for.
SCORE_ARMS = ("base", "control", "llm_matched", "llm_full")
IO_ROOT = Path("runs/matched_k")


def run_seed(seed: int, args) -> dict:
    import polars as pl

    from afd.agents.planner import LLMPlanner, TemplatePlanner
    from afd.data.synthetic import make_synthetic, recovery_report
    from afd.dsl import WINDOW_OPS, compile_expr
    from afd.evaluation.harness import _frame_to_matrix
    from afd.evaluation.protocol import TemporalProtocol
    from experiments.baseline_compare import fit_auc

    frame, spec, gt = make_synthetic(n_rows=args.rows, seed=seed)
    y = frame[spec.target].to_numpy().astype(np.int8)
    token = f"mk_{int(time.time())}_{seed}"

    planners = {
        "control": TemplatePlanner(seed=seed, exclude_ops=WINDOW_OPS),
        "llm": LLMPlanner(client=AgentBridgeClient(IO_ROOT / f"seed_{seed}")),
    }
    # control first (headless, no blocking), then llm (blocks per iteration on
    # the cold-agent fulfilment). Both use the same budget and memory contract.
    exprs = {arm: _accepted_exprs(frame, spec, y, seed, planners[arm], token, arm=arm)
             for arm in RUN_ARMS}

    k = len(exprs["control"])
    # The matched arm, by construction: first k the LLM accepted, in order.
    arm_exprs = {
        "control": exprs["control"],
        "llm_matched": exprs["llm"][:k],
        "llm_full": exprs["llm"],
    }

    proto = TemporalProtocol(n_folds=3, seed=seed)
    t = frame[spec.time_col].to_numpy().astype(np.float64)
    hold = proto.take_holdout_for(SCORE_ARMS, t, y)
    dev, ho = hold.train_idx, hold.val_idx
    used = np.concatenate([dev, ho])
    i_dev, i_ho = np.arange(dev.size), np.arange(dev.size, used.size)
    y_used = y[used]

    usable = set(spec.usable_columns())
    X_base = _frame_to_matrix(
        frame, [c for c in frame.columns if c in usable]
    ).astype(np.float64)[used]
    cols = set(frame.columns)

    def arm_matrix(es):
        if not es:
            return X_base
        extra = [frame.select(
            compile_expr(e, cols, time_col=spec.time_col).alias("v")
        )["v"].cast(pl.Float64).to_numpy()[used] for e in es]
        return np.column_stack([X_base] + extra)

    base_auc = fit_auc(X_base, y_used, i_dev, i_ho, seed)
    scores = {"base": base_auc}
    for arm, es in arm_exprs.items():
        scores[arm] = fit_auc(arm_matrix(es), y_used, i_dev, i_ho, seed)
    proto.confirm_arms(list(SCORE_ARMS))

    def recov(es):
        rep = recovery_report(es, gt, frame=frame, spec=spec)
        return rep.get("recall", rep.get("recovered_fraction"))

    return {
        "seed": seed, "base": base_auc, "k_control": k, "k_llm": len(exprs["llm"]),
        "control": scores["control"] - base_auc,
        "llm_matched": scores["llm_matched"] - base_auc,
        "llm_full": scores["llm_full"] - base_auc,
        "recov_control": recov(exprs["control"]),
        "recov_llm_matched": recov(arm_exprs["llm_matched"]),
        "recov_llm_full": recov(exprs["llm"]),
        "exprs_control": exprs["control"], "exprs_llm": exprs["llm"],
    }


def _paired(rows, a, b):
    x = np.array([r[a] for r in rows]); z = np.array([r[b] for r in rows])
    d = x - z
    se = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else float("nan")
    t = float(d.mean() / se) if se else float("nan")
    n_pos = int((d > 0).sum())
    return d.mean(), se, t, n_pos


def score(rows):
    print(f"\n{'=' * 72}\nMATCHED-K HOLDOUT ({len(rows)} seeds, oracle, equal budget)\n{'=' * 72}")
    for arm in ("control", "llm_matched", "llm_full"):
        v = np.array([r[arm] for r in rows])
        print(f"  {arm:12s} gain over base  {v.mean():+.5f} +- {v.std(ddof=1):.5f}")
    kc = np.array([r["k_control"] for r in rows]); kl = np.array([r["k_llm"] for r in rows])
    print(f"  k_control mean {kc.mean():.2f}   k_llm mean {kl.mean():.2f}")
    mean, se, t, n_pos = _paired(rows, "llm_matched", "control")
    print(f"\n  PRIMARY  paired llm_matched - control  {mean:+.5f}, se {se:.5f}, "
          f"t = {t:.2f}, positive {n_pos}/{len(rows)}")
    m2, se2, t2, p2 = _paired(rows, "llm_full", "control")
    print(f"  ANCHOR   paired llm_full    - control  {m2:+.5f}, se {se2:.5f}, "
          f"t = {t2:.2f}, positive {p2}/{len(rows)}")
    verdict = ("per-feature quality REAL (caveat removed)" if t > 2 and mean > 0
               else "CONTROL per-feature >= LLM" if t < -2
               else f"UNRESOLVED at n={len(rows)}: advantage localises to quantity")
    print(f"\n  PRIMARY VERDICT: {verdict}")
    return t, verdict


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rows", type=int, default=ROWS)
    p.add_argument("--seed", type=int, help="run one seed")
    p.add_argument("--out", default="experiments/matched_k_holdout.json")
    p.add_argument("--score-only", action="store_true")
    args = p.parse_args()
    warnings.filterwarnings("ignore")

    try:
        rows = json.load(open(args.out))["rows"]
    except Exception:
        rows = []
    done = {r["seed"] for r in rows}

    if not args.score_only:
        seeds = [args.seed] if args.seed is not None else [
            SEED_BASE + i for i in range(N_SEEDS)]
        for seed in seeds:
            if seed in done:
                continue
            r = run_seed(seed, args)
            rows.append(r)
            json.dump({"rows": rows}, open(args.out, "w"), indent=2)
            print(f"seed {seed}: control {r['control']:+.5f} (k={r['k_control']}) "
                  f"llm_matched {r['llm_matched']:+.5f} llm_full {r['llm_full']:+.5f} "
                  f"(k_llm={r['k_llm']})", flush=True)

    if rows:
        t, verdict = score(rows)
        json.dump({"rows": rows, "primary_t": t, "verdict": verdict},
                  open(args.out, "w"), indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
