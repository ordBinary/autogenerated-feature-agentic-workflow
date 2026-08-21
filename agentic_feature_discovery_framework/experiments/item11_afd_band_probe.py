"""Condition 2 of the item-11 admissibility rule: does afd clear its per-run
noise band at 120k on the symmetric 40-column schema? Holdout-free -- it runs
only the discovery loop (score_holdout=False) and never calls take_holdout, so
no holdout is consumed. Throwaway seeds 90, 91 (not part of any scored run)."""
from __future__ import annotations
import json, sys, time
import numpy as np

from experiments.baseline_compare_ieee import reduced_frame

def run(seed: int, rows: int = 120_000) -> dict:
    from afd.agents.critic import RuleCritic
    from afd.agents.planner import TemplatePlanner
    from afd.contracts import Budget
    from afd.dsl import WITHHELD_OPS
    from afd.evaluation.harness import EvalHarness, HarnessConfig
    from afd.evaluation.protocol import TemporalProtocol
    from afd.memory.store import MemoryStore
    from afd.orchestrator import LoopConfig, Orchestrator

    frame, spec, cols40 = reduced_frame(rows)
    y = frame[spec.target].to_numpy().astype(np.int8)
    harness = EvalHarness(
        frame=frame, y=y, spec=spec,
        protocol=TemporalProtocol(n_folds=3, seed=seed),
        config=HarnessConfig(n_seeds=3, seed_base=seed))
    orch = Orchestrator(
        frame=frame, spec=spec, harness=harness,
        store=MemoryStore(f"runs/ieee_cmp/band_{int(time.time())}_{seed}"),
        # Match the deployable config: exclude the full WITHHELD set (window +
        # binning), not just WINDOW_OPS. This is the afd arm the pre-reg wants.
        planner=TemplatePlanner(seed=seed, causal_only=True,
                                exclude_ops=WITHHELD_OPS),
        critic=RuleCritic(),
        budget=Budget(max_iterations=12, max_evaluations=150),
        config=LoopConfig(score_holdout=False, runs_dir="runs/ieee_cmp"),
        seed=seed)
    rep = orch.run()
    acc = rep.accepted
    best = max((c.evaluation.delta_mean for c in acc if c.evaluation), default=0.0)
    return {"seed": seed, "n_cols": len(cols40), "noise_band": rep.noise_band,
            "n_accepted": len(acc), "best_delta": best,
            "exprs": [c.expr for c in acc]}

if __name__ == "__main__":
    out = []
    for s in (90, 91):
        r = run(s)
        out.append(r)
        print(f"seed {s}: cols {r['n_cols']} band {r['noise_band']:.5f} "
              f"accepted {r['n_accepted']} best_delta {r['best_delta']:+.5f}", flush=True)
        for e in r["exprs"]:
            print("   ", e)
    json.dump(out, open("experiments/item11_afd_band_120k.json", "w"), indent=2)
    clears = sum(r["n_accepted"] > 0 for r in out)
    print(f"\nCONDITION 2: afd clears the band on {clears}/2 throwaway seeds "
          f"at 120k on the symmetric schema")
