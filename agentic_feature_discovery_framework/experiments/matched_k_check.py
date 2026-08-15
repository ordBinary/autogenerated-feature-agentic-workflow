"""Item 10 follow-up: does the LLM's advantage survive at matched feature count?

Pre-registration. Written and committed BEFORE any number below was produced.

=============================================================================
THE QUESTION
=============================================================================

Item 10 found the agentic LLM arm beats the random control on the oracle,
paired t=6.29. But the LLM hands the model 18-23 features and the control hands
it 1-10, and more features raise AUC on their own. From the stored data the
LLM's own gain is flat in its feature count (corr -0.07) while the control's is
not (corr 0.89), which already says the LLM is not merely piling on columns --
but it does not answer the direct question: **feature for feature, are the
LLM's features better than the control's, or does the whole gap live in count?**

=============================================================================
WHAT IS MEASURED, AND THE BIAS IT CARRIES
=============================================================================

For each of seeds 100-105, using the accepted expressions ALREADY STORED in
experiments/llm_arm.json (no new proposals, no agent spawns):

    k = k_control for that seed
    control_k = the control's accepted features (all k of them)
    llm_k     = the LLM's FIRST k accepted features (acceptance order)

Both feature sets, plus base, are scored on the **development-period purged
folds** -- the same cross-validation the loop uses -- NOT the holdout, which was
spent in item 10 and cannot be read again.

**This test is biased toward the LLM, on purpose stated up front.** Both arms'
features were selected by their performance on these very folds, and the LLM
accepted many more features, so its set is more overfit to the fold scores.
Scoring on the folds it was selected on therefore flatters the LLM. That makes
the test CONSERVATIVE against the null "the advantage is only feature count":

  * if the LLM does NOT win at matched k even on folds biased toward it, that is
    strong evidence the advantage is count-driven;
  * if the LLM DOES win, it is ambiguous -- could be real per-feature quality,
    could be the selection bias -- and only a fresh-seed holdout run at matched
    k can settle it. That run needs its own pre-registration and fresh seeds.

The "first k" subset is the neutral choice available: acceptance order is what
is stored, and no per-feature snr is. It is not necessarily the LLM's best k.

=============================================================================
THE RULE (pre-registered)
=============================================================================

**PRIMARY: paired dev-fold AUC gain over base, llm_k - control_k, across the 6
seeds.**

  * **Advantage survives** if the paired mean favours the LLM at t > 2. Reported
    as ambiguous per the bias above -- NOT as confirmation of per-feature
    quality.
  * **Advantage is count-driven** if the paired mean is <= 0 or not resolvable
    (|t| < 2). This is the informative outcome the design can deliver cleanly,
    and it would narrow item 10's claim to "the LLM fills the budget with
    gate-passing features", struck through the per-feature reading.
  * Report both arms' full-k dev-fold gains alongside, for context.

**ONE SHOT.** No re-running with a different subset rule or a different fold set.

    python -m experiments.matched_k_check
"""

from __future__ import annotations

import json
import warnings

import numpy as np

T_BAR = 2.0


def main() -> int:
    warnings.filterwarnings("ignore")
    import polars as pl

    from afd.data.synthetic import make_synthetic
    from afd.dsl import compile_expr
    from afd.evaluation.harness import _frame_to_matrix
    from afd.evaluation.protocol import TemporalProtocol
    from experiments.baseline_compare import fit_auc

    rows = json.load(open("experiments/llm_arm.json"))["rows"]
    out = []
    for r in sorted(rows, key=lambda x: x["seed"]):
        seed = r["seed"]
        k = r["k_control"]
        control_k = r["exprs_control"][:k]
        llm_k = r["exprs_llm"][:k]
        llm_full = r["exprs_llm"]

        frame, spec, _ = make_synthetic(n_rows=120_000, seed=seed)
        y = frame[spec.target].to_numpy().astype(np.int8)
        cols = set(frame.columns)
        usable = set(spec.usable_columns())
        X_base = _frame_to_matrix(
            frame, [c for c in frame.columns if c in usable]).astype(np.float64)

        def mat(exprs):
            if not exprs:
                return X_base
            extra = [frame.select(
                compile_expr(e, cols, time_col=spec.time_col).alias("v")
            )["v"].cast(pl.Float64).to_numpy() for e in exprs]
            return np.column_stack([X_base] + extra)

        # Development folds only -- never the holdout.
        folds = TemporalProtocol(n_folds=3, seed=seed).make_folds(
            time=frame[spec.time_col].to_numpy().astype(np.float64), y=y)

        def dev_auc(exprs):
            X = mat(exprs)
            aucs = [fit_auc(X, y, f.train_idx, f.val_idx, seed) for f in folds]
            return float(np.mean(aucs))

        base = dev_auc([])
        rec = {
            "seed": seed, "k": k,
            "control_k": dev_auc(control_k) - base,
            "llm_k": dev_auc(llm_k) - base,
            "llm_full": dev_auc(llm_full) - base,
        }
        out.append(rec)
        print(f"seed {seed} (k={k}): control_k {rec['control_k']:+.5f}  "
              f"llm_k {rec['llm_k']:+.5f}  (llm_full {rec['llm_full']:+.5f})",
              flush=True)

    ck = np.array([r["control_k"] for r in out])
    lk = np.array([r["llm_k"] for r in out])
    d = lk - ck
    se = d.std(ddof=1) / np.sqrt(len(d))
    t = float(d.mean() / se) if se else float("nan")
    print(f"\n{'=' * 70}\nMATCHED-k (dev folds, biased toward LLM)\n{'=' * 70}")
    print(f"  control_k gain  {ck.mean():+.5f} +- {ck.std(ddof=1):.5f}")
    print(f"  llm_k     gain  {lk.mean():+.5f} +- {lk.std(ddof=1):.5f}")
    print(f"  paired llm_k - control_k  {d.mean():+.5f}, se {se:.5f}, t = {t:.2f}")
    if t > T_BAR:
        verdict = ("LLM wins at matched k -- AMBIGUOUS (fold bias favours LLM); "
                   "needs a fresh-seed holdout run to confirm per-feature quality")
    elif abs(t) < T_BAR:
        verdict = ("count-driven: no resolvable per-feature advantage even on "
                   "folds biased toward the LLM")
    else:
        verdict = "control wins at matched k -- advantage is entirely count"
    print(f"\n  VERDICT: {verdict}")
    json.dump({"rows": out, "t": t, "verdict": verdict},
              open("experiments/matched_k_check.json", "w"), indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
