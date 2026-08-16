"""LLM-domain vs LLM-generic on the oracle. Runner for domain_arm_prereg.md.

Committed before any number. Reuses AgentBridgeClient and _accepted_exprs from
llm_arm.py verbatim, so the blinding rule and the arm cannot drift. The ONLY
difference between arms is `domain_guidance` on the planner (protocol rule 3).

NOT run by this session: it needs 12 seeds x 2 arms of cold-agent fulfilment and
the owner starts it, so the pre-registration is reviewed before the fits (the gap
item 10's own pre-reg had). To run it, route pending prompts under
runs/domain_arm/ exactly as the item 10 / matched-k runs did.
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
SEED_BASE = 300
ROWS = 120_000
ITERATIONS = 2
PROPOSALS = 20
EVALUATIONS = 40
RUN_ARMS = ("generic", "domain")
SCORE_ARMS = ("base", "generic", "domain")
IO_ROOT = Path("runs/domain_arm")
GUIDANCE_FILE = Path(__file__).with_name("domain_guidance_v1.txt")


def load_guidance(path: Path = GUIDANCE_FILE) -> str:
    """The verbatim guidance -- every '#' provenance line stripped, nothing else."""
    return "".join(
        line for line in path.read_text().splitlines(keepends=True)
        if not line.startswith("#")
    ).strip()


def run_seed(seed: int, args, guidance: str) -> dict:
    import polars as pl

    from afd.agents.planner import LLMPlanner
    from afd.data.synthetic import make_synthetic, recovery_report
    from afd.dsl import compile_expr
    from afd.evaluation.harness import _frame_to_matrix
    from afd.evaluation.protocol import TemporalProtocol
    from experiments.baseline_compare import fit_auc

    frame, spec, gt = make_synthetic(n_rows=args.rows, seed=seed)
    y = frame[spec.target].to_numpy().astype(np.int8)
    token = f"dom_{int(time.time())}_{seed}"

    # Same client wiring for both arms; the prompts differ (domain block) so their
    # hashes differ and their files do not collide.
    planners = {
        "generic": LLMPlanner(client=AgentBridgeClient(IO_ROOT / f"seed_{seed}"),
                              domain_guidance=""),
        "domain": LLMPlanner(client=AgentBridgeClient(IO_ROOT / f"seed_{seed}"),
                             domain_guidance=guidance),
    }
    exprs = {arm: _accepted_exprs(frame, spec, y, seed, planners[arm], token, arm=arm)
             for arm in RUN_ARMS}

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
    for arm in RUN_ARMS:
        scores[arm] = fit_auc(arm_matrix(exprs[arm]), y_used, i_dev, i_ho, seed)
    proto.confirm_arms(list(SCORE_ARMS))

    def recov(es):
        rep = recovery_report(es, gt, frame=frame, spec=spec)
        return rep.get("recall", rep.get("recovered_fraction"))

    return {
        "seed": seed, "base": base_auc,
        "generic": scores["generic"] - base_auc,
        "domain": scores["domain"] - base_auc,
        "k_generic": len(exprs["generic"]), "k_domain": len(exprs["domain"]),
        "recov_generic": recov(exprs["generic"]), "recov_domain": recov(exprs["domain"]),
        "exprs_generic": exprs["generic"], "exprs_domain": exprs["domain"],
    }


def score(rows):
    g = np.array([r["generic"] for r in rows]); d = np.array([r["domain"] for r in rows])
    diff = d - g
    se = diff.std(ddof=1) / np.sqrt(len(diff)) if len(diff) > 1 else float("nan")
    t = float(diff.mean() / se) if se else float("nan")
    print(f"\n{'=' * 70}\nDOMAIN ARM ({len(rows)} seeds, oracle, equal budget)\n{'=' * 70}")
    print(f"  generic gain over base  {g.mean():+.5f} +- {g.std(ddof=1):.5f}   "
          f"recovery {np.mean([r['recov_generic'] for r in rows]):.3f}")
    print(f"  domain  gain over base  {d.mean():+.5f} +- {d.std(ddof=1):.5f}   "
          f"recovery {np.mean([r['recov_domain'] for r in rows]):.3f}")
    print(f"  paired domain - generic {diff.mean():+.5f}, se {se:.5f}, t = {t:.2f}, "
          f"positive {int((diff > 0).sum())}/{len(rows)}")
    verdict = ("DOMAIN beats generic" if t > 2 else "GENERIC beats domain" if t < -2
               else f"UNRESOLVED at n = {len(rows)}: domain knowledge not shown to help")
    print(f"\n  VERDICT: {verdict}")
    return t, verdict


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rows", type=int, default=ROWS)
    p.add_argument("--seed", type=int, help="run one seed")
    p.add_argument("--seed-base", type=int, default=SEED_BASE,
                   help="first seed of the batch; the corrected v2 run uses 312 "
                        "because 300-311's holdout is spent on the retracted run.")
    p.add_argument("--out", default="experiments/domain_arm.json")
    p.add_argument("--score-only", action="store_true")
    args = p.parse_args()
    warnings.filterwarnings("ignore")

    guidance = load_guidance()
    if not guidance:
        raise SystemExit("domain guidance is empty; check domain_guidance_v1.txt")

    try:
        rows = json.load(open(args.out))["rows"]
    except Exception:
        rows = []
    done = {r["seed"] for r in rows}

    if not args.score_only:
        seeds = [args.seed] if args.seed is not None else [
            args.seed_base + i for i in range(N_SEEDS)]
        for seed in seeds:
            if seed in done:
                continue
            r = run_seed(seed, args, guidance)
            rows.append(r)
            json.dump({"rows": rows}, open(args.out, "w"), indent=2)
            print(f"seed {seed}: generic {r['generic']:+.5f} (k={r['k_generic']}) "
                  f"domain {r['domain']:+.5f} (k={r['k_domain']})", flush=True)

    if rows:
        t, verdict = score(rows)
        json.dump({"rows": rows, "t": t, "verdict": verdict},
                  open(args.out, "w"), indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
