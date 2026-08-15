"""Item 11: this framework against OpenFE, at equal delivered feature count.

Pre-registration. Written and committed BEFORE any number below was produced.

=============================================================================
WHY ONLY OPENFE
=============================================================================

Item 11 named five baselines. Four cannot run here: featuretools imports
`pkg_resources` (gone in setuptools 81+), AutoFeat needs numpy<2 and pandas<3,
and CAAFE and LLM-FE need a paid API. See DESIGN.md item 11 for the matrix.
OpenFE is also the one that matters most -- it is the strongest published
non-LLM AutoFE baseline, and it beats the others in its own paper.

One arm is not a survey. It is one external number where there were none.

=============================================================================
THE COMPARISON, AND THE CHOICE INSIDE IT
=============================================================================

Three arms, on the synthetic oracle, where the right answer is known:

    base      the base columns, no added features
    afd       the features this framework accepted
    openfe    OpenFE's top-k, k = however many afd accepted on that seed

**Equal delivered feature count is a choice, and not the only one.** Equal
wall-clock would favour whichever tool is faster rather than better; equal
candidate count is not definable, since OpenFE enumerates ~1200 candidates and
ranks them while afd evaluates 40 under a gate. Feature count is what a team
actually receives, so that is the budget equalised here. A reader who prefers
another definition should read this as answering the question it asks.

**OpenFE is fit on the development period only**, never on holdout rows, and
both arms are scored by the same LightGBM configuration on the same rows.

=============================================================================
THE HOLDOUT IS SERVED ONCE, TO A DECLARED SET OF ARMS
=============================================================================

`take_holdout_for(("afd", "base", "openfe"))` fixes the arm names before the
fold exists, and `confirm_arms` refuses to report a different set. The
discovery run is configured with `score_holdout=False`, so the only reading of
those rows per seed is this one. Without that, afd's own run and this
comparison would read the same rows twice, which is invariant 1 broken across
two objects instead of inside one.

=============================================================================
POWER, COMPUTED BEFORE THE RUN
=============================================================================

Item 9's failure was choosing n because the resource was cheap. This one is
not cheap, so the calculation comes first.

The oracle holdout delta has sd **0.01642** at n = 26 (item 15). Arms here are
paired -- same seed, same frame, same folds -- so the paired difference has sd
at most sqrt(2) x 0.01642 = 0.0232, and in practice less. On that conservative
bound:

    n = 12 resolves a paired difference of 2 * 0.0232 / sqrt(12) = 0.0134

which is 41% of a whole run's gain (+0.03299). **n = 12 seeds.** If the
observed paired sd lands far below the bound, the design was stronger than
planned; that is stated, not spent on a second question.

=============================================================================
THE RULE (pre-registered)
=============================================================================

This is a measurement. **No change to the framework follows from any outcome.**
A loss to OpenFE is not a licence to tune the op set, which would be selection
against an external yardstick.

What is pre-registered is the claim that may be made:

  * **afd > OpenFE** may be claimed only if the paired mean difference in
    holdout AUC favours afd at **t > 2**.
  * **OpenFE > afd** is recorded plainly, in those words, at **t < -2**. This
    is the outcome most likely to get quietly softened later, so it is named
    now.
  * **Otherwise: unresolved at n = 12**, and neither tool beats the other.

Reported alongside, not as the endpoint: features delivered, wall-clock per
arm, and whether either arm beats `base` at all.

**ONE SHOT.** No re-running with a different k rule, more seeds, or IEEE-CIS
instead of the oracle because the oracle result was disliked.

=============================================================================
WHAT THIS CANNOT SHOW
=============================================================================

The oracle's planted signal is expressible in afd's DSL by construction. That
is a real advantage and not a rigged one -- the signal is the kind of thing
fraud features are made of -- but a win here means "afd recovers a
DSL-expressible signal better", not "afd is better". IEEE-CIS is the harder
test and is not run here.

OpenFE also carries no causality constraint and may build whole-frame
statistics a deployed system could not compute. On the oracle both arms are
unconstrained, so the comparison is fair as run. On IEEE it would not be, which
is the second reason IEEE needs its own design.

    python -m experiments.baseline_compare
"""

from __future__ import annotations

import argparse
import json
import time
import warnings

import numpy as np

N_SEEDS = 12
ROWS = 120_000
T_BAR = 2.0
ARMS = ("afd", "base", "openfe")


def discover(frame, spec, y, seed, iterations, evaluations, token):
    """Run the framework, without letting it score the holdout."""
    from afd.agents.critic import RuleCritic
    from afd.agents.planner import TemplatePlanner
    from afd.contracts import Budget
    from afd.dsl import WINDOW_OPS
    from afd.evaluation.harness import EvalHarness, HarnessConfig
    from afd.evaluation.protocol import TemporalProtocol
    from afd.memory.store import MemoryStore
    from afd.orchestrator import LoopConfig, Orchestrator

    harness = EvalHarness(
        frame=frame, y=y, spec=spec,
        protocol=TemporalProtocol(n_folds=3, seed=seed),
        config=HarnessConfig(n_seeds=3, seed_base=seed),
    )
    orch = Orchestrator(
        frame=frame,
        spec=spec,
        harness=harness,
        # Unique per invocation, not per seed. Invariant 7: a memory store
        # reused across runs of the SAME seed makes the second run reject
        # everything the first tried. That is not hypothetical -- a smoke run
        # left `mem_0` behind and the next run of seed 0 accepted nothing.
        store=MemoryStore(f"runs/baseline_compare/{token}/mem_{seed}"),
        planner=TemplatePlanner(seed=seed, exclude_ops=WINDOW_OPS),
        critic=RuleCritic(),
        budget=Budget(max_iterations=iterations, max_evaluations=evaluations),
        config=LoopConfig(score_holdout=False, runs_dir="runs/baseline_compare"),
        seed=seed,
    )
    return [c.expr for c in orch.run().accepted]


def fit_auc(X, y, dev, ho, seed):
    """Mean holdout AUC over three model seeds, same config as the harness."""
    import lightgbm as lgb
    from sklearn.metrics import roc_auc_score

    from afd.evaluation.harness import DEFAULT_LGBM_PARAMS

    out = []
    for s in (seed, seed + 1, seed + 2):
        par = dict(DEFAULT_LGBM_PARAMS)
        par.update({"seed": s, "bagging_seed": s, "feature_fraction_seed": s,
                    "data_random_seed": s, "extra_seed": s, "objective": "binary"})
        d = lgb.Dataset(X[dev], label=y[dev], params=par, free_raw_data=False)
        b = lgb.train(par, d, num_boost_round=200)
        out.append(roc_auc_score(y[ho], b.predict(X[ho])))
    return float(np.mean(out))


def run_seed(seed, args, token):
    import pandas as pd
    import polars as pl

    from afd.data.synthetic import make_synthetic
    from afd.dsl import compile_expr
    from afd.evaluation.protocol import TemporalProtocol
    from openfe import OpenFE, transform

    frame, spec, _ = make_synthetic(n_rows=args.rows, seed=seed)
    y = frame[spec.target].to_numpy().astype(np.int8)

    t0 = time.time()
    exprs = discover(frame, spec, y, seed, args.iterations, args.evaluations, token)
    afd_s = time.time() - t0
    k = len(exprs)
    if k == 0:
        # A zero-acceptance run is a real outcome under the current gate
        # (item 15 saw one on IEEE). afd delivers nothing, so OpenFE gets the
        # same budget of nothing: both arms are base and the difference is 0.
        return {"seed": seed, "k": 0, "afd": 0.0, "openfe": 0.0, "base": None,
                "afd_s": afd_s, "openfe_s": 0.0, "exprs": []}

    proto = TemporalProtocol(n_folds=3, seed=seed)
    t = frame[spec.time_col].to_numpy().astype(np.float64)
    hold = proto.take_holdout_for(ARMS, t, y)
    dev, ho = hold.train_idx, hold.val_idx

    # dev and ho do NOT cover the frame: the purge gap between the two drops
    # rows from both. Everything below is indexed into `used = dev ++ ho`, so
    # OpenFE's output -- which comes back as (dev block, ho block) -- lines up
    # without a reordering step that could silently mis-pair rows.
    used = np.concatenate([dev, ho])
    i_dev = np.arange(dev.size)
    i_ho = np.arange(dev.size, used.size)
    y_used = y[used]

    # The base model must be the harness's base model, not a numeric-only
    # subset of it. `spec.numeric()` drops every categorical, which cost the
    # base arm ~0.26 AUC and made both feature arms look enormous.
    from afd.evaluation.harness import _frame_to_matrix

    usable = set(spec.usable_columns())
    base_cols = [c for c in frame.columns if c in usable]
    X_base = _frame_to_matrix(frame, base_cols).astype(np.float64)[used]
    cols = set(frame.columns)
    X_afd = np.column_stack([X_base] + [
        frame.select(
            compile_expr(e, cols, time_col=spec.time_col).alias("v")
        )["v"].cast(pl.Float64).to_numpy()[used]
        for e in exprs
    ])

    df = frame.drop([spec.target]).to_pandas()
    for c in df.columns:
        if df[c].dtype == object:
            df[c] = df[c].astype("category")
    y_ser = pd.Series(y, name="t")
    t1 = time.time()
    o = OpenFE()
    feats = o.fit(data=df.iloc[dev], label=y_ser.iloc[dev],
                  n_jobs=args.n_jobs, verbose=False)
    of_dev, of_ho = transform(df.iloc[dev], df.iloc[ho], feats[:k],
                              n_jobs=args.n_jobs)
    openfe_s = time.time() - t1
    new = [c for c in of_dev.columns if c.startswith("autoFE_f_")]
    stacked = np.vstack([of_dev[new].to_numpy(dtype=np.float64),
                         of_ho[new].to_numpy(dtype=np.float64)])
    X_of = np.column_stack([X_base, stacked])

    scores = {arm: fit_auc(X, y_used, i_dev, i_ho, seed)
              for arm, X in (("base", X_base), ("afd", X_afd), ("openfe", X_of))}
    proto.confirm_arms(list(scores))
    return {"seed": seed, "k": k, "afd": scores["afd"] - scores["base"],
            "openfe": scores["openfe"] - scores["base"], "base": scores["base"],
            "afd_s": afd_s, "openfe_s": openfe_s, "exprs": exprs}


def score(rows):
    a = np.array([r["afd"] for r in rows])
    o = np.array([r["openfe"] for r in rows])
    d = a - o
    se = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else float("nan")
    t = float(d.mean() / se) if se else float("nan")
    print(f"\n{'=' * 70}\nITEM 11 ({len(rows)} seeds, oracle, equal feature count)"
          f"\n{'=' * 70}")
    print(f"  afd    gain over base   {a.mean():+.5f} +- {a.std(ddof=1):.5f}   "
          f"positive {int((a > 0).sum())}/{len(a)}")
    print(f"  openfe gain over base   {o.mean():+.5f} +- {o.std(ddof=1):.5f}   "
          f"positive {int((o > 0).sum())}/{len(o)}")
    print(f"  paired afd - openfe     {d.mean():+.5f}, sd {d.std(ddof=1):.5f}, "
          f"se {se:.5f}, t = {t:.2f}")
    print(f"  features/run {np.mean([r['k'] for r in rows]):.1f}   wall-clock "
          f"afd {np.mean([r['afd_s'] for r in rows]):.0f}s vs "
          f"openfe {np.mean([r['openfe_s'] for r in rows]):.0f}s")
    verdict = ("afd beats OpenFE" if t > T_BAR
               else "OPENFE BEATS AFD" if t < -T_BAR
               else f"unresolved at n = {len(rows)}")
    print(f"\n  VERDICT: {verdict}")
    return t, verdict


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rows", type=int, default=ROWS)
    p.add_argument("--seeds", type=int, default=N_SEEDS)
    p.add_argument("--iterations", type=int, default=5)
    p.add_argument("--evaluations", type=int, default=40)
    p.add_argument("--n-jobs", type=int, default=4)
    p.add_argument("--out", default="experiments/baseline_compare.json")
    p.add_argument("--score-only", action="store_true")
    args = p.parse_args()
    warnings.filterwarnings("ignore")
    token = f"{int(time.time())}"

    try:
        rows = json.load(open(args.out))["rows"]
    except Exception:
        rows = []
    done = {r["seed"] for r in rows}

    if not args.score_only:
        for seed in range(args.seeds):
            if seed in done:
                continue
            r = run_seed(seed, args, token)
            rows.append(r)
            json.dump({"rows": rows}, open(args.out, "w"), indent=2)
            print(f"seed {seed}: k={r['k']}  afd {r['afd']:+.5f}  "
                  f"openfe {r['openfe']:+.5f}  "
                  f"({r['afd_s']:.0f}s / {r['openfe_s']:.0f}s)", flush=True)

    t, verdict = score(rows)
    json.dump({"rows": rows, "t": t, "verdict": verdict},
              open(args.out, "w"), indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
