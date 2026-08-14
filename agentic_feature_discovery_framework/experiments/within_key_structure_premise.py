"""Free premise-check for the item-8 successor: does target-free within-key
structure separate the real group key from cardinality-matched decoys?

NOT the experiment -- the cheap check that decides whether the experiment is
worth pre-registering. No model fits, no holdout: pure numpy over the frame.
The pattern DESIGN.md asks for repeatedly -- measure the premise before building
the fix.

=============================================================================
THE PREMISE
=============================================================================

Item 8 (the cardinality prior) found the *class* of useful keys but moved budget
onto decoys of the same cardinality. Its honest successor, named in DESIGN.md:
rank keys by shape PLUS a target-free measure of within-key structure -- how much
of a numeric column's variance is BETWEEN keys rather than within. The claim is
that this distinguishes `card_id` from a same-shape decoy without touching the
target.

The oracle is built to test exactly this. `TransactionAmt = card_baseline[card_id]
* multiplier`, so amount clusters by card: card_id has real between-key structure
in a numeric column. `dkey_i` is a random draw with card_id's cardinality and
Zipf shape but independent of everything, so it is the NULL at matched
cardinality -- the very decoy item 8 could not beat.

=============================================================================
THE STATISTIC, AND WHY THE DECOYS ARE THE RIGHT NULL
=============================================================================

One-way ICC of a numeric column x under grouping g:
    ICC(x|g) = between-group variance / total variance.

A high-cardinality random grouping (3000 groups over 120k rows, ~40 rows each)
carries NON-ZERO ICC by sampling alone -- so an absolute ICC threshold is
meaningless. The decoys fix that: dkey_i has card_id's exact cardinality and is
pure noise, so `ICC(x|dkey)` IS the null ICC at that cardinality. The premise
holds iff `ICC(TransactionAmt|card_id)` sits well ABOVE the dkey band.

A key ranked by its MAX ICC over numeric columns is the target-free score a
successor prior would use. Reported per seed and pooled.
"""

from __future__ import annotations

import argparse
import warnings

import numpy as np


def icc(x: np.ndarray, g: np.ndarray) -> float:
    """One-way between-group variance ratio of x under grouping g."""
    grand = x.mean()
    total_ss = float(((x - grand) ** 2).sum())
    if total_ss == 0.0:
        return 0.0
    # between-group SS = sum_g n_g (mean_g - grand)^2, vectorised
    order = np.argsort(g, kind="stable")
    gs, xs = g[order], x[order]
    _, starts = np.unique(gs, return_index=True)
    sums = np.add.reduceat(xs, starts)
    counts = np.diff(np.append(starts, len(xs)))
    means = sums / counts
    between_ss = float((counts * (means - grand) ** 2).sum())
    return between_ss / total_ss


def run_seed(seed: int, rows: int) -> dict:
    from afd.data.synthetic import make_synthetic

    frame, spec, _ = make_synthetic(n_rows=rows, seed=seed, n_distractor_keys=3)
    keys = ["card_id", "dkey_0", "dkey_1", "dkey_2", "addr_id"]
    # numeric columns a target-free prior may inspect (NOT the target, NOT time,
    # NOT the keys themselves).
    numeric = [c for c in spec.numeric()
               if c not in keys and c not in (spec.time_col, "TransactionID")]
    out = {"seed": seed, "keys": {}}
    for k in keys:
        if k not in frame.columns:
            continue
        g = frame[k].to_numpy()
        per_col = {c: icc(frame[c].to_numpy().astype(np.float64), g) for c in numeric}
        best_col = max(per_col, key=per_col.get)
        out["keys"][k] = {"max_icc": per_col[best_col], "best_col": best_col,
                          "amt_icc": per_col.get("TransactionAmt", float("nan")),
                          "n_levels": int(np.unique(g).size)}
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rows", type=int, default=120_000)
    p.add_argument("--seeds", type=int, default=8)
    p.add_argument("--seed-base", type=int, default=300)
    args = p.parse_args()
    warnings.filterwarnings("ignore")

    rows = [run_seed(args.seed_base + i, args.rows) for i in range(args.seeds)]

    print(f"\n{'=' * 74}\nWITHIN-KEY STRUCTURE PREMISE ({args.seeds} seeds, oracle + 3 decoys)\n{'=' * 74}")
    print("per-key MAX ICC over numeric columns (target-free), mean +- sd across seeds:")
    keys = ["card_id", "dkey_0", "dkey_1", "dkey_2", "addr_id"]
    stats = {}
    for k in keys:
        vals = np.array([r["keys"][k]["max_icc"] for r in rows if k in r["keys"]])
        amt = np.array([r["keys"][k]["amt_icc"] for r in rows if k in r["keys"]])
        lv = int(np.median([r["keys"][k]["n_levels"] for r in rows if k in r["keys"]]))
        cols = [r["keys"][k]["best_col"] for r in rows if k in r["keys"]]
        stats[k] = (vals.mean(), vals.std(ddof=1), amt.mean())
        top = max(set(cols), key=cols.count)
        print(f"  {k:9s} levels~{lv:5d}  max_icc {vals.mean():.4f} +- {vals.std(ddof=1):.4f}"
              f"   amt_icc {amt.mean():.4f}   usual best col: {top}")

    dkey_iccs = np.array([stats[f"dkey_{i}"][0] for i in range(3)])
    null_mean, null_sd = dkey_iccs.mean(), dkey_iccs.std(ddof=1)
    card = stats["card_id"][0]
    sep = (card - null_mean) / null_sd if null_sd > 0 else float("inf")
    print(f"\n  card_id max_icc {card:.4f}  vs decoy null {null_mean:.4f} +- {null_sd:.4f}")
    print(f"  separation: card_id sits {sep:.1f} decoy-sd above the matched-cardinality null")
    holds = card > null_mean + 3 * null_sd
    print(f"\n  PREMISE {'HOLDS' if holds else 'FAILS'}: within-key structure "
          f"{'separates' if holds else 'does NOT separate'} card_id from same-shape decoys")
    print("  (addr_id is a real key whose signal is NOT in a numeric level -- watch "
          "whether it\n   reads as null here; that is a stated limit, not a bug)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
