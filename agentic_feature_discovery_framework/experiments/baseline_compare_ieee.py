"""Item 11, the honest half: afd against OpenFE on IEEE-CIS, both on one schema.

Pre-registration. The design fork was chosen by the owner on 2026-08-10:
**fixed k at 60k rows.** Written and committed BEFORE any analysis-seed endpoint
was read; wiring was smoke-tested on throwaway seed 99 only.

The two smoke findings that shaped it (seed 0, no endpoint kept, then discarded):
  * 30k rows span 7.8 days and the 1-day purge starves the first fold; **60k**
    spans 14.9 days and the folds are healthy.
  * afd's random template planner accepted zero features on the reduced schema
    at 40 evaluations, which under the old "OpenFE gets k = afd's count" rule
    starved OpenFE. The fix, chosen by the owner: **a fixed budget.**

=============================================================================
WHY THIS IS THE COMPARISON THAT MATTERS
=============================================================================

On the oracle, OpenFE lost because the benchmark's signal is temporal and
entity-sequential and OpenFE has no row ordering -- a benchmark artefact, not a
verdict (DESIGN.md, "Why OpenFE lost"). On IEEE-CIS the signal was not planted
by us and OpenFE proposes genuine UID-style aggregations (card1*addr1,
CombineThenFreq(card6,C10)). Here it is a real competitor, so this is the test
that can actually rank the two.

Feasibility is settled: at the reduced schema OpenFE completes on 30k IEEE rows
in ~215s at 2.56 GB (`ieee_openfe_feasibility.py`). 30k is the working size on
this machine; 60k+ OOMs.

=============================================================================
THE TWO DESIGN CHOICES, MADE IN ADVANCE
=============================================================================

**1. One schema for both arms.** The frame is reduced to the same 40 columns
both arms see: `IEEE_CORE` (32 numeric) + 8 card/addr keys. afd's planner and
base model are built from this reduced frame, exactly the columns OpenFE gets.
Giving afd all 431 columns while OpenFE gets 40 would be the mirror of the
handicap afd criticised OpenFE for on the oracle. Both search identical ground.

**2. afd causal vs OpenFE whole-frame -- an ASYMMETRY that favours OpenFE, on
purpose.** The owner chose this fork on 2026-08-10 after the `--ops all` version
found that afd's random planner clears the weak IEEE gate zero times: at 60k on
the reduced schema it patience-halts with k=0, whatever the evaluation budget.
So afd runs `--ops causal` -- its deployable, working config, the only one that
finds IEEE signal (+0.00537 at 120k). OpenFE stays unconstrained: it builds
whole-frame, non-causal statistics that see the row's own future, which afd is
forbidden. **This handicaps afd**, and that is the point -- if afd's causal,
deployable features still match OpenFE's leak-tolerant ones, that is the
strongest form of the comparison. A reader must NOT read this as "afd's random
planner beats OpenFE at equal footing"; the footing is deliberately tilted
toward OpenFE.

**3. Fixed budget, not matched count.** Each tool delivers UP TO K_FIXED=20
features, independent of the other: OpenFE its top 20, afd its accepted set
capped at 20 (from iterations=12, evaluations=150 -- generous, because at 60
evaluations the random planner cleared the weak IEEE gate zero times). This
replaces
the oracle version's equal-delivered-count rule, which starved OpenFE when afd
found little. **The cost, stated in advance: afd may deliver fewer than 20**, so
the count can now favour OpenFE -- the reverse of the oracle. Both counts are
reported, and a gain difference that tracks the count difference is called as
count, not quality.

OpenFE is fit on the development period only, never on the holdout. Both arms
are scored by the same LightGBM config on the same rows, holdout served once to
a declared arm set.

=============================================================================
POWER AND THE RULE (pre-registered)
=============================================================================

The IEEE deployable gain has sd ~= its mean (DESIGN.md), so IEEE is noisier
than the oracle and n=5 is under-powered for a tight magnitude. As on the
oracle, the informative endpoint is **OpenFE's own sign against base** and the
**paired sign count**, not a precise t. Five seeds (0-4).

  * **afd > OpenFE** claimed only at paired t > 2.
  * **OpenFE > afd** reported in those words at t < -2 -- the outcome most
    likely to be softened, named now.
  * else **unresolved at n=5**, with the sign count reported.

Reported alongside: each arm's gain over base, features delivered, and whether
either beats base at all. **ONE SHOT.**

=============================================================================
WHAT IT STILL CANNOT SHOW
=============================================================================

IEEE-CIS solutions are public and in any LLM's training data -- but neither arm
here is an LLM (afd uses the template planner), so that threat does not apply to
this comparison. It does cap what the 30k row count and n=5 can resolve. And a
benchmark win on non-causal ops says nothing about the deployable causal model.

    python -m experiments.baseline_compare_ieee
"""

from __future__ import annotations

import argparse
import json
import time
import warnings

import numpy as np

# The 8 categorical keys of the symmetric schema. Imported so the keys-out-of-base
# arm cannot drift from the schema the feasibility experiment fixed.
from experiments.ieee_openfe_feasibility import CAT_KEYS

N_SEEDS = 5
# 30k spans only 7.8 days and the 1-day purge then starves the first temporal
# fold (768 train rows). 60k spans 14.9 days and the folds are healthy, at the
# cost of more OpenFE memory. This is the smaller of the two real constraints;
# see the module docstring's feasibility note.
ROWS = 60_000
T_BAR = 2.0
ARMS = ("base", "afd", "openfe")
# Fixed budget, the owner's chosen fork: each tool delivers UP TO this many
# features, independent of the other. OpenFE always gets its top K_FIXED; afd
# delivers its accepted set capped at K_FIXED. This drops the oracle version's
# equal-delivered-count rule -- which starved OpenFE when afd's random planner
# found little -- and both counts are reported so the asymmetry is visible.
K_FIXED = 20
# Generous, because real IEEE signal is weak: at 60 evaluations the random
# planner cleared the gate zero times on the reduced schema (throwaway seed 99).
# More tries = more chances a random feature clears the per-run noise band.
AFD_ITERATIONS = 12
AFD_EVALUATIONS = 150


def reduced_frame(sample_rows):
    """IEEE reduced to the 40-column symmetric schema both arms share."""
    import polars as pl

    from afd.data.ieee import load_ieee
    from afd.data.schema import infer_spec
    from experiments.ieee_openfe_feasibility import symmetric_columns

    frame, spec = load_ieee(sample_rows=sample_rows)
    cols = symmetric_columns(frame, spec)
    keep = [spec.target, spec.time_col, "TransactionID", *cols]
    keep = [c for c in dict.fromkeys(keep) if c in frame.columns]
    sub = frame.select(keep)
    rspec = infer_spec(sub, target=spec.target, time_col=spec.time_col,
                       id_cols=["TransactionID"], name="ieee-reduced")
    return sub, rspec, cols


def afd_report(frame, spec, y, seed, base_columns=None):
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
        # base_columns=None -> harness defaults to all usable (fork B). When the
        # keys-out-of-base arm passes the 32 IEEE_CORE numerics, the categorical
        # keys stay in the frame as group-key material but leave the baseline, so
        # a causal aggregation over a key has lift instead of being redundant.
        base_columns=base_columns,
    )
    orch = Orchestrator(
        frame=frame, spec=spec, harness=harness,
        store=MemoryStore(f"runs/ieee_cmp/{int(time.time())}_{seed}"),
        planner=TemplatePlanner(seed=seed, causal_only=True,
                                exclude_ops=WINDOW_OPS),
        critic=RuleCritic(),
        budget=Budget(max_iterations=AFD_ITERATIONS,
                      max_evaluations=AFD_EVALUATIONS),
        config=LoopConfig(score_holdout=False, runs_dir="runs/ieee_cmp"),
        seed=seed,
    )
    return orch.run()


def afd_exprs_from(report):
    """Accepted expression strings from an afd report (fork-B call site)."""
    return [c.expr for c in report.accepted]


def _base_cols(args, frame, spec, seed):
    """Base columns for every arm. None -> all usable (fork B). Keys-out ->
    the 32 IEEE_CORE numerics, keys kept in the frame. Stage-0 assertion."""
    if not getattr(args, "keys_out_of_base", False):
        return None
    from afd.cli import IEEE_CORE
    base_cols = [c for c in IEEE_CORE if c in frame.columns]
    in_base = [k for k in CAT_KEYS if k in base_cols]
    in_frame = [k for k in CAT_KEYS if k in frame.columns]
    assert len(base_cols) == 32 and not in_base and len(in_frame) == 8, (
        f"keys-out-of-base mis-wired: |base|={len(base_cols)} (want 32), "
        f"keys in base={in_base} (want none), keys in frame={in_frame}")
    if seed == (getattr(args, "seed", None) or getattr(args, "seed_base", 0)):
        print(f"[keys-out-of-base] base has {len(base_cols)} numerics; "
              f"8 keys in frame, 0 in base", flush=True)
    return base_cols


def band_only_seed(seed, args):
    """Stage 1 of item11_keys_out_of_base_prereg.md: read afd's band and accepts
    on the keys-out base at `args.rows`, WITHOUT scoring any holdout. Runs only
    the discovery loop; take_holdout is never called, OpenFE is never fitted."""
    frame, spec, cols40 = reduced_frame(args.rows)
    y = frame[spec.target].to_numpy().astype(np.int8)
    base_cols = _base_cols(args, frame, spec, seed)
    rep = afd_report(frame, spec, y, seed, base_columns=base_cols)
    exprs = [c.expr for c in rep.accepted]
    best = max((c.evaluation.delta_mean for c in rep.accepted if c.evaluation),
               default=0.0)
    # The hypothesis is that removing the keys from the base gives KEY-BASED
    # features lift. A weaker base also lowers the band, so *any* accept is not
    # evidence -- the gate counts accepts that reference one of the 8 keys, since
    # in this schema a key appears in an afd expr only as a group key.
    key_exprs = [e for e in exprs if any(k in e for k in CAT_KEYS)]
    return {"seed": seed, "n_base": len(base_cols) if base_cols else None,
            "noise_band": rep.noise_band, "n_accepted": len(exprs),
            "n_key_accepts": len(key_exprs), "best_delta": best,
            "exprs": exprs, "key_exprs": key_exprs}


def run_seed(seed, args):
    import pandas as pd
    import polars as pl

    from afd.dsl import compile_expr
    from afd.evaluation.harness import _frame_to_matrix
    from afd.evaluation.protocol import TemporalProtocol
    from experiments.baseline_compare import fit_auc
    from openfe import OpenFE, transform

    frame, spec, cols40 = reduced_frame(args.rows)
    y = frame[spec.target].to_numpy().astype(np.int8)

    # Base columns for every arm (fork B: all usable; keys-out: 32 numerics, keys
    # kept in the frame). See _base_cols and item11_keys_out_of_base_prereg.md.
    usable = set(spec.usable_columns())
    base_cols = _base_cols(args, frame, spec, seed)

    t0 = time.time()
    exprs = afd_exprs_from(afd_report(
        frame, spec, y, seed, base_columns=base_cols))[:K_FIXED]
    afd_s = time.time() - t0
    k_afd = len(exprs)

    proto = TemporalProtocol(n_folds=3, seed=seed)
    t = frame[spec.time_col].to_numpy().astype(np.float64)
    hold = proto.take_holdout_for(ARMS, t, y)
    dev, ho = hold.train_idx, hold.val_idx
    used = np.concatenate([dev, ho])
    i_dev, i_ho = np.arange(dev.size), np.arange(dev.size, used.size)
    y_used = y[used]

    # Scoring baseline for ALL arms. Same column set the afd discovery loop used
    # above: keys-out numerics when the flag is set, else all usable (fork B).
    base_for_scoring = base_cols if base_cols is not None else [
        c for c in frame.columns if c in usable]
    X_base = _frame_to_matrix(frame, base_for_scoring).astype(np.float64)[used]
    fcols = set(frame.columns)
    X_afd = np.column_stack([X_base] + [
        frame.select(compile_expr(e, fcols, time_col=spec.time_col).alias("v")
                     )["v"].cast(pl.Float64).to_numpy()[used] for e in exprs])

    # OpenFE on the same reduced frame, dev-fitted, always its fixed top-K.
    df = frame.drop([spec.target]).to_pandas()
    for c in df.columns:
        if str(df[c].dtype) in ("object", "string"):
            df[c] = df[c].astype("category")
    y_ser = pd.Series(y, name="t")
    t1 = time.time()
    feats = OpenFE().fit(data=df.iloc[dev], label=y_ser.iloc[dev],
                         n_jobs=args.n_jobs, verbose=False)
    of_dev, of_ho = transform(df.iloc[dev], df.iloc[ho], feats[:K_FIXED],
                              n_jobs=args.n_jobs)
    openfe_s = time.time() - t1
    new = [c for c in of_dev.columns if c.startswith("autoFE_f_")]
    stacked = np.vstack([of_dev[new].to_numpy(dtype=np.float64),
                         of_ho[new].to_numpy(dtype=np.float64)])
    X_of = np.column_stack([X_base, stacked])

    scores = {arm: fit_auc(X, y_used, i_dev, i_ho, seed)
              for arm, X in (("base", X_base), ("afd", X_afd), ("openfe", X_of))}
    proto.confirm_arms(list(scores))
    return {"seed": seed, "k_afd": k_afd, "k_openfe": len(new),
            "afd": scores["afd"] - scores["base"],
            "openfe": scores["openfe"] - scores["base"], "base": scores["base"],
            "afd_s": afd_s, "openfe_s": openfe_s, "exprs": exprs}


def score(rows):
    a = np.array([r["afd"] for r in rows])
    o = np.array([r["openfe"] for r in rows])
    d = a - o
    se = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else float("nan")
    t = float(d.mean() / se) if se else float("nan")
    print(f"\n{'=' * 70}\nITEM 11 IEEE ({len(rows)} seeds, one schema)\n{'=' * 70}")
    ka = np.mean([r["k_afd"] for r in rows]); ko = np.mean([r["k_openfe"] for r in rows])
    print(f"  afd    gain over base   {a.mean():+.5f} +- {a.std(ddof=1):.5f}   "
          f"positive {int((a > 0).sum())}/{len(a)}   avg k {ka:.1f}")
    print(f"  openfe gain over base   {o.mean():+.5f} +- {o.std(ddof=1):.5f}   "
          f"positive {int((o > 0).sum())}/{len(o)}   avg k {ko:.1f}")
    print(f"  paired afd - openfe     {d.mean():+.5f}, se {se:.5f}, t = {t:.2f}   "
          f"afd ahead {int((d > 0).sum())}/{len(d)}")
    verdict = ("afd beats OpenFE" if t > T_BAR else "OPENFE BEATS AFD"
               if t < -T_BAR else f"unresolved at n={len(rows)}")
    print(f"\n  VERDICT: {verdict}")
    return t, verdict


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rows", type=int, default=ROWS)
    p.add_argument("--seed", type=int)
    p.add_argument("--n-jobs", type=int, default=2)
    p.add_argument("--out", default="experiments/baseline_compare_ieee.json")
    p.add_argument("--score-only", action="store_true")
    p.add_argument("--keys-out-of-base", action="store_true",
                   help="item11_keys_out_of_base_prereg.md: base = 32 IEEE_CORE "
                        "numerics, the 8 keys stay in the frame. OFF = fork B.")
    p.add_argument("--seed-base", type=int, default=0,
                   help="first seed of the batch. Stage 2 of the keys-out pre-reg "
                        "uses 20 (fresh; IEEE seeds 0-4 are spent).")
    p.add_argument("--band-only", action="store_true",
                   help="Stage 1 of the keys-out pre-reg: read afd's band and "
                        "accepts, score NO holdout. Throwaway seeds 90,91,92.")
    args = p.parse_args()
    warnings.filterwarnings("ignore")

    if args.band_only:
        seeds = [args.seed] if args.seed is not None else [90, 91, 92]
        out = [band_only_seed(s, args) for s in seeds]
        for r in out:
            print(f"seed {r['seed']}: band {r['noise_band']:.5f} accepted "
                  f"{r['n_accepted']} (key-based {r['n_key_accepts']}) "
                  f"best_delta {r['best_delta']:+.5f}", flush=True)
            for e in r["key_exprs"]:
                print("    KEY:", e)
        # Gate on KEY-BASED accepts, not any accept (a weaker base lowers the
        # band, so a non-key accept is not evidence for the hypothesis).
        clears = sum(r["n_key_accepts"] > 0 for r in out)
        gate = ("PASS (proceed to stage 2)" if clears >= 2 else
                "FAIL (hypothesis refuted; do not run stage 2)")
        print(f"\nSTAGE 1: afd accepts a KEY-BASED feature on {clears}/{len(out)} "
              f"seeds -> {gate}")
        json.dump({"stage": 1, "rows": out, "clears_key_based": clears},
                  open(args.out, "w"), indent=2)
        return 0

    try:
        rows = json.load(open(args.out))["rows"]
    except Exception:
        rows = []
    done = {r["seed"] for r in rows}
    if not args.score_only:
        seeds = ([args.seed] if args.seed is not None
                 else [args.seed_base + i for i in range(N_SEEDS)])
        for seed in seeds:
            if seed in done:
                continue
            r = run_seed(seed, args)
            rows.append(r)
            json.dump({"rows": rows}, open(args.out, "w"), indent=2)
            print(f"seed {seed}: k_afd={r['k_afd']} k_of={r['k_openfe']}  "
                  f"afd {r['afd']:+.5f}  openfe {r['openfe']:+.5f}  "
                  f"({r['afd_s']:.0f}s/{r['openfe_s']:.0f}s)", flush=True)
    if rows:
        t, verdict = score(rows)
        json.dump({"rows": rows, "t": t, "verdict": verdict}, open(args.out, "w"), indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
