"""Item 11 diagnostic: was OpenFE starved by the top-k budget rule?

**Run after the item 11 result was seen, and that is allowed here for one
specific reason: this check can only weaken my own claim.** It asks whether the
losing arm was handicapped by my harness. A finding of "yes" makes the item 11
comparison less impressive; a finding of "no" leaves it exactly as it was.
Selection is choosing the analysis that helps you. An analysis whose only
possible outcomes are neutral or damaging is not that, and the asymmetry is the
justification -- not a general licence to keep measuring after the endpoint.

**It does not restate the item 11 endpoint and cannot.** Item 11 stands as
pre-registered at t = 6.17.

=============================================================================
FRESH SEEDS, BECAUSE THE OTHERS HAVE SPENT THEIR HOLDOUT
=============================================================================

Seeds 12-14, never used. Seeds 0-11 already had their holdout served in the
comparison, and re-scoring them from a new process would pass every check in
the code while being exactly the second look the protocol exists to stop --
`take_holdout_for` guards one process, not my judgement.

=============================================================================
WHAT IS COMPARED
=============================================================================

Three arms per seed, declared before the fold is served:

    base            no added features
    openfe_k        OpenFE's top-k, k = what afd accepted -- the item 11 rule
    openfe_50       OpenFE's top 50

If `openfe_50` clears base while `openfe_k` does not, the budget rule starved
it and item 11's margin is an artefact of the rule rather than of the tools. If
both sit at zero, the top-k rule is not the explanation and something else in
the wiring is.

No decision follows either way. This is a caveat, and it gets written into
DESIGN.md beside the result whatever it says.

    python -m experiments.openfe_budget_check
"""

from __future__ import annotations

import argparse
import json
import time
import warnings

import numpy as np

ARMS = ("base", "openfe_50", "openfe_k")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rows", type=int, default=120_000)
    p.add_argument("--seeds", type=int, nargs="+", default=[12, 13, 14])
    p.add_argument("--big-k", type=int, default=50)
    p.add_argument("--n-jobs", type=int, default=4)
    p.add_argument("--out", default="experiments/openfe_budget_check.json")
    args = p.parse_args()
    warnings.filterwarnings("ignore")

    import pandas as pd
    from openfe import OpenFE, transform

    from afd.data.synthetic import make_synthetic
    from afd.evaluation.harness import _frame_to_matrix
    from afd.evaluation.protocol import TemporalProtocol
    from experiments.baseline_compare import discover, fit_auc

    token = f"budget_{int(time.time())}"
    rows = []
    for seed in args.seeds:
        frame, spec, _ = make_synthetic(n_rows=args.rows, seed=seed)
        y = frame[spec.target].to_numpy().astype(np.int8)
        # Only to fix k honestly: the same loop, same budget, same settings as
        # item 11. Its holdout is never scored.
        k = len(discover(frame, spec, y, seed, 5, 40, token))
        k = max(k, 1)

        proto = TemporalProtocol(n_folds=3, seed=seed)
        t = frame[spec.time_col].to_numpy().astype(np.float64)
        hold = proto.take_holdout_for(ARMS, t, y)
        dev, ho = hold.train_idx, hold.val_idx
        used = np.concatenate([dev, ho])
        i_dev, i_ho = np.arange(dev.size), np.arange(dev.size, used.size)
        y_used = y[used]

        usable = set(spec.usable_columns())
        X_base = _frame_to_matrix(
            frame, [c for c in frame.columns if c in usable]
        ).astype(np.float64)[used]

        df = frame.drop([spec.target]).to_pandas()
        for c in df.columns:
            if df[c].dtype == object:
                df[c] = df[c].astype("category")
        y_ser = pd.Series(y, name="t")
        feats = OpenFE().fit(data=df.iloc[dev], label=y_ser.iloc[dev],
                             n_jobs=args.n_jobs, verbose=False)

        scores = {"base": fit_auc(X_base, y_used, i_dev, i_ho, seed)}
        for arm, kk in (("openfe_k", k), ("openfe_50", args.big_k)):
            d_, h_ = transform(df.iloc[dev], df.iloc[ho], feats[:kk],
                               n_jobs=args.n_jobs)
            new = [c for c in d_.columns if c.startswith("autoFE_f_")]
            X = np.column_stack([
                X_base,
                np.vstack([d_[new].to_numpy(dtype=np.float64),
                           h_[new].to_numpy(dtype=np.float64)]),
            ])
            scores[arm] = fit_auc(X, y_used, i_dev, i_ho, seed)
        proto.confirm_arms(list(scores))

        row = {"seed": seed, "k": k, "n_candidates": len(feats),
               "openfe_k": scores["openfe_k"] - scores["base"],
               "openfe_50": scores["openfe_50"] - scores["base"],
               "base": scores["base"]}
        rows.append(row)
        json.dump({"rows": rows}, open(args.out, "w"), indent=2)
        print(f"seed {seed}: k={k} of {len(feats)} candidates   "
              f"top-k {row['openfe_k']:+.5f}   top-{args.big_k} "
              f"{row['openfe_50']:+.5f}", flush=True)

    kk = np.array([r["openfe_k"] for r in rows])
    b5 = np.array([r["openfe_50"] for r in rows])
    print(f"\n{'=' * 70}\nOPENFE BUDGET DIAGNOSTIC ({len(rows)} fresh seeds)\n{'=' * 70}")
    print(f"  top-k  (item 11 rule)  {kk.mean():+.5f}   positive {int((kk > 0).sum())}/{len(kk)}")
    print(f"  top-{args.big_k}                 {b5.mean():+.5f}   "
          f"positive {int((b5 > 0).sum())}/{len(b5)}")
    if b5.mean() > 0 > kk.mean():
        note = ("STARVED: more features rescue OpenFE, so item 11's margin owes "
                "something to the budget rule")
    elif b5.mean() <= 0:
        note = ("NOT the budget rule: OpenFE does not clear base at 50 features "
                "either, so something else in the wiring is responsible")
    else:
        note = "both positive; the top-k rule is not what held OpenFE back"
    print(f"\n  {note}")
    json.dump({"rows": rows, "note": note}, open(args.out, "w"), indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
