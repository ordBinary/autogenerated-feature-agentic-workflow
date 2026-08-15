"""Item 9, qbin: does adding quantile binning dilute the sampler?

Proposal level, no model fits, free. Committed BEFORE the numbers are read.

=============================================================================
WHY THIS IS A ONE-SIDED CHECK
=============================================================================

The window-op check (window_ops_check.py) could ask the real question -- do the
new ops EARN their place -- because it planted a fifth signal the window family
could hit. **qbin cannot be measured that way on the oracle**, and stating why
is half the result: the oracle's four planted signals all live in an existing
categorical key (`card_id`, `combine(card_id, addr_id)`); none of them needs a
continuous column turned into a band. So the oracle can measure whether qbin
HURTS (dilution) but not whether it HELPS (value). Its value needs a dataset
whose signal is "which amount/hour band", which the oracle is not.

So this check answers only the veto question, and the honest verdict it can
reach is "safe to carry, withheld, value not demonstrated here" -- exactly where
the window ops landed.

=============================================================================
THE VETO, WRITTEN FIRST
=============================================================================

Arm A: the current default -- exclude WITHHELD_OPS (window + qbin).
Arm B: adopt qbin -- exclude WINDOW_OPS only, so qbin is in the op set.

**qbin is rejected regardless if the hit rate on the four planted signals falls
by more than 15% relative: four-signal ratio B/A < 0.85.** (Same bar the window
family was held to.) qbin returns CAT, so it enlarges the group-key pool the
planted signals are drawn from; some dilution is expected. A ratio at or above
0.85 means it is cheap enough to carry withheld; below means it actively costs
the sampler its existing signals and should not even be an option.

Reachability is reported too: if qbin almost never appears, dilution is moot and
so is the op.
"""

from __future__ import annotations

import argparse

import numpy as np

N_SEEDS = 60
VETO_RATIO = 0.85


def hits(planner_kwargs, spec, gt_exprs, iterations, evaluations):
    from afd.agents.planner import TemplatePlanner
    from afd.contracts import RunState
    from afd.dsl import canonicalize

    planner = TemplatePlanner(**planner_kwargs)
    state = RunState()
    want = {canonicalize(e) for e in gt_exprs}
    found, n_qbin, n_total = set(), 0, 0
    for it in range(iterations):
        state.iteration = it
        for cand in planner.propose(spec, state, n=evaluations):
            canon = canonicalize(cand.expr)
            state.seen_canonical.add(canon)
            n_total += 1
            if "qbin(" in cand.expr:
                n_qbin += 1
            if canon in want:
                found.add(canon)
    return found, n_qbin, n_total


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rows", type=int, default=20_000)
    p.add_argument("--seeds", type=int, default=N_SEEDS)
    p.add_argument("--iterations", type=int, default=5)
    p.add_argument("--evaluations", type=int, default=40)
    p.add_argument("--out", default="experiments/qbin_dilution_check.json")
    args = p.parse_args()

    import json

    from afd.data.synthetic import make_synthetic
    from afd.dsl import WINDOW_OPS, WITHHELD_OPS, canonicalize

    rows = []
    for seed in range(args.seeds):
        _, spec, gt = make_synthetic(n_rows=args.rows, seed=seed)
        exprs = [canonicalize(g.expr) for g in gt]
        a, _, _ = hits({"seed": seed, "exclude_ops": WITHHELD_OPS}, spec, exprs,
                       args.iterations, args.evaluations)
        b, qb, tot = hits({"seed": seed, "exclude_ops": WINDOW_OPS}, spec, exprs,
                          args.iterations, args.evaluations)
        rows.append({
            "seed": seed,
            "a": len(a) / len(exprs), "b": len(b) / len(exprs),
            "qbin_share": qb / tot if tot else 0.0,
        })
        if seed % 10 == 0:
            print(f"seed {seed:>3}: A {len(a)}/{len(exprs)}  B {len(b)}/{len(exprs)}"
                  f"  qbin {rows[-1]['qbin_share']:.2%}", flush=True)

    a = np.array([r["a"] for r in rows]); b = np.array([r["b"] for r in rows])
    d = b - a
    t = float(d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))) if d.std(ddof=1) else float("nan")
    ratio = float(b.mean() / a.mean()) if a.mean() else float("nan")
    qbin_share = float(np.mean([r["qbin_share"] for r in rows]))

    print(f"\n{'=' * 70}\nITEM 9 qbin ({len(rows)} seeds, proposal level, no fits)\n{'=' * 70}")
    print(f"  four planted signals   A {a.mean():.3f}   B {b.mean():.3f}   "
          f"paired diff {d.mean():+.3f}, t = {t:.2f}")
    print(f"  dilution ratio B/A     {ratio:.3f}   (veto if < {VETO_RATIO})")
    print(f"  qbin reachability      {qbin_share:.2%} of proposals mention qbin")
    verdict = ("VETO: qbin costs the existing signals" if ratio < VETO_RATIO
               else "SAFE TO CARRY (withheld): dilution within bar; value not "
                    "measurable on the oracle")
    print(f"\n  VERDICT: {verdict}")
    json.dump({"rows": rows, "ratio": ratio, "t": t, "qbin_share": qbin_share,
               "verdict": verdict}, open(args.out, "w"), indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
