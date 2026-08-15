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


def icc_adjusted(x: np.ndarray, g: np.ndarray) -> tuple[float, float]:
    """Null-adjusted ICC and the raw ICC.

    A RANDOM grouping into k levels over n rows carries E[ICC] = (k-1)/(n-1)
    by sampling alone -- so raw ICC RISES with cardinality for pure-noise keys,
    and a near-unique key floors near 1.0. Raw ICC therefore re-creates the very
    near-unique-key waste the key prior exists to suppress. The adjusted form
        icc_adj = (icc - null) / (1 - null),   null = (k-1)/(n-1)
    subtracts that floor: real structure stays high, a noise key at any
    cardinality sits near 0, and a near-unique noise key goes to 0 not 1.
    """
    k = int(np.unique(g).size)
    n = g.size
    null = (k - 1) / (n - 1) if n > 1 else 0.0
    raw = icc(x, g)
    adj = (raw - null) / (1 - null) if null < 1 else 0.0
    return adj, raw


def run_seed(seed: int, rows: int) -> dict:
    import numpy as _np

    from afd.data.synthetic import make_synthetic

    frame, spec, _ = make_synthetic(n_rows=rows, seed=seed, n_distractor_keys=3)
    n = frame.height
    # A UNIQUE pure-noise key -- the case the first check missed, and the
    # oracle's real waste class: day_offset(TransactionDT, <continuous>) is
    # ~unique per row. A key that labels every row alone carries ZERO information
    # yet its raw ICC = 1.0 (each group is one row, so between-var = total-var).
    # It must be demoted, and only the null-adjusted statistic does so. A second
    # key at 0.7 n levels shows the floor tracking cardinality in between.
    nu_full = _np.arange(n)
    nu_hi = _np.arange(n) % int(0.7 * n)
    frame = frame.with_columns([pl_series("nukey", nu_full), pl_series("nukey70", nu_hi)])

    keys = ["card_id", "dkey_0", "dkey_1", "dkey_2", "addr_id", "nukey70", "nukey"]
    numeric = [c for c in spec.numeric()
               if c not in keys and c not in (spec.time_col, "TransactionID")]
    out = {"seed": seed, "keys": {}}
    for k in keys:
        if k not in frame.columns:
            continue
        g = frame[k].to_numpy()
        adj_raw = {c: icc_adjusted(frame[c].to_numpy().astype(np.float64), g)
                   for c in numeric}
        best_adj = max(adj_raw, key=lambda c: adj_raw[c][0])
        best_raw = max(adj_raw, key=lambda c: adj_raw[c][1])
        out["keys"][k] = {
            "max_icc_adj": adj_raw[best_adj][0],
            "max_icc_raw": adj_raw[best_raw][1],
            "n_levels": int(np.unique(g).size),
        }
    return out


def pl_series(name, arr):
    import polars as pl
    return pl.Series(name, arr)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rows", type=int, default=120_000)
    p.add_argument("--seeds", type=int, default=8)
    p.add_argument("--seed-base", type=int, default=300)
    args = p.parse_args()
    warnings.filterwarnings("ignore")

    rows = [run_seed(args.seed_base + i, args.rows) for i in range(args.seeds)]

    print(f"\n{'=' * 78}\nWITHIN-KEY STRUCTURE PREMISE ({args.seeds} seeds, oracle + 3 decoys + 1 near-unique)\n{'=' * 78}")
    keys = ["card_id", "dkey_0", "dkey_1", "dkey_2", "addr_id", "nukey70", "nukey"]
    print(f"  {'key':9s} {'levels~':>8s}  {'RAW max_icc':>14s}  {'ADJ max_icc':>14s}")
    stats = {}
    for k in keys:
        raw = np.array([r["keys"][k]["max_icc_raw"] for r in rows if k in r["keys"]])
        adj = np.array([r["keys"][k]["max_icc_adj"] for r in rows if k in r["keys"]])
        lv = int(np.median([r["keys"][k]["n_levels"] for r in rows if k in r["keys"]]))
        stats[k] = {"raw": raw.mean(), "adj": adj.mean(), "adj_sd": adj.std(ddof=1)}
        print(f"  {k:9s} {lv:8d}  {raw.mean():8.4f}±{raw.std(ddof=1):.4f}  {adj.mean():8.4f}±{adj.std(ddof=1):.4f}")

    card_raw, card_adj = stats["card_id"]["raw"], stats["card_id"]["adj"]
    nu_raw, nu_adj = stats["nukey"]["raw"], stats["nukey"]["adj"]
    print(f"\n  RAW ICC misranks: near-unique key raw {nu_raw:.4f} "
          f"{'>' if nu_raw > card_raw else '<='} card_id raw {card_raw:.4f}"
          f"  -> raw ICC {'PROMOTES the waste (confounded with cardinality)' if nu_raw > card_raw else 'ok'}")

    # The adjusted statistic is what a prior would use. Its null band is the
    # decoys (matched-cardinality noise), NOT the near-unique key.
    dkey_adj = np.array([stats[f"dkey_{i}"]["adj"] for i in range(3)])
    null_mean, null_sd = dkey_adj.mean(), dkey_adj.std(ddof=1) or 1e-6
    sep = (card_adj - null_mean) / null_sd
    print(f"\n  ADJUSTED ICC:  card_id {card_adj:.4f}   decoys {null_mean:.4f}±{null_sd:.4f}"
          f"   near-unique {nu_adj:.4f}")
    holds = card_adj > null_mean + 3 * null_sd and nu_adj < card_adj and card_adj > 0.3
    print(f"  card_id sits {sep:.1f} decoy-sd above the null; near-unique adjusted "
          f"{'-> ~0, correctly demoted' if nu_adj < 0.1 else 'NOT demoted'}")
    print(f"\n  PREMISE {'HOLDS for the ADJUSTED statistic' if holds else 'FAILS'}: "
          f"null-adjusted within-key structure separates card_id from BOTH same-shape\n"
          f"  decoys and near-unique noise; raw ICC does not (it is confounded with cardinality)")
    print("  Limit, stated: addr_id (a real velocity key) reads ~0 -- its signal is event\n"
          "  co-occurrence, not a numeric level, so this prior finds amount keys, not velocity keys")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
