"""Item 11, IEEE half: can OpenFE search this schema at all, and at what cost?

Feasibility only. No endpoint, no decision, no holdout consumed.

=============================================================================
WHY THIS EXISTS
=============================================================================

The first attempt handed OpenFE the whole IEEE frame -- 120,000 rows x 433
columns -- and drove the machine's free memory to zero. The cost is quadratic
in column count and I extrapolated it from the oracle without noticing:

    oracle    9 usable columns ->     36 pairs ->  1,257 candidates
    IEEE    431 usable columns -> 92,665 pairs -> order 1e6 candidates

That is 2,574x more pairs, each materialised as a float64 column over ~90,000
rows at 0.72 MB apiece, then copied once per `n_jobs` worker. It was never
going to fit, and a wall-clock timeout does nothing about memory.

**Run this under a hard memory cap**, so a bad estimate kills this process and
nothing else:

    systemd-run --user --scope -p MemoryMax=2500M -p MemorySwapMax=0 \\
        python -m experiments.ieee_openfe_feasibility

=============================================================================
THE SYMMETRIC SCHEMA
=============================================================================

Making OpenFE tractable by giving it fewer columns than afd searches would be
exactly the handicap this project criticised OpenFE for suffering on the
oracle. So **both arms get the same reduced schema**, and afd's planner is
restricted to it too when the comparison runs.

    IEEE_CORE                     32 numeric  (TransactionAmt, dist, C*, D*)
    + a fixed categorical set      8 keys     (ProductCD, card1-3, card5-6,
                                               addr1-2)

Chosen for being the columns the published IEEE-CIS features are built from,
fixed in advance, and not selected on any result. 40 columns -> 780 pairs,
about 22x the oracle rather than 2,574x.

The cost of the restriction is stated rather than hidden: afd's number under
this schema is NOT its headline number, because its planner normally searches
all 431 usable columns. A comparison needs equal ground more than it needs a
familiar figure.

=============================================================================
WHAT IS MEASURED
=============================================================================

One OpenFE fit: candidates produced, wall-clock, peak RSS. That is all. The
numbers decide whether the IEEE comparison is affordable and at what n; they
do not decide anything about either tool.

    python -m experiments.ieee_openfe_feasibility --rows 60000
"""

from __future__ import annotations

import argparse
import json
import resource
import time
import warnings

import numpy as np

# Fixed before any result was seen. IEEE_CORE is imported rather than retyped
# so the two cannot drift.
CAT_KEYS = ("ProductCD", "card1", "card2", "card3", "card5", "card6",
            "addr1", "addr2")


def symmetric_columns(frame, spec) -> list[str]:
    """The column set both arms search. Order is stable for reproducibility."""
    from afd.cli import IEEE_CORE

    present = set(frame.columns)
    return ([c for c in IEEE_CORE if c in present]
            + [c for c in CAT_KEYS if c in present])


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rows", type=int, default=60_000)
    p.add_argument("--n-jobs", type=int, default=2)
    p.add_argument("--out", default="experiments/ieee_openfe_feasibility.json")
    args = p.parse_args()
    warnings.filterwarnings("ignore")

    import pandas as pd
    from openfe import OpenFE

    from afd.data.ieee import load_ieee
    from afd.evaluation.protocol import TemporalProtocol

    frame, spec = load_ieee(sample_rows=args.rows)
    y = frame[spec.target].to_numpy().astype(np.int8)
    cols = symmetric_columns(frame, spec)
    print(f"frame {frame.shape} -> symmetric schema {len(cols)} columns "
          f"({len(cols) * (len(cols) - 1) // 2:,} pairs)", flush=True)

    proto = TemporalProtocol(n_folds=3, seed=0)
    t = frame[spec.time_col].to_numpy().astype(np.float64)
    # peek, not take: feasibility must not consume the single holdout use.
    dev = proto.peek_holdout(t, y).train_idx

    df = frame.select(cols).to_pandas()
    for c in df.columns:
        if str(df[c].dtype) in ("object", "string"):
            df[c] = df[c].astype("category")

    t0 = time.time()
    feats = OpenFE().fit(data=df.iloc[dev], label=pd.Series(y, name="t").iloc[dev],
                         n_jobs=args.n_jobs, verbose=False)
    elapsed = time.time() - t0
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6

    print(f"\nFEASIBLE: {len(feats)} candidates in {elapsed:.0f}s, "
          f"peak RSS {rss:.2f} GB, dev rows {len(dev)}", flush=True)
    try:
        from openfe import tree_to_formula
        top = [tree_to_formula(f) for f in feats[:10]]
    except Exception:
        top = []
    for i, f in enumerate(top):
        print(f"  {i:>2}  {f}")
    json.dump({"rows": args.rows, "columns": cols, "n_candidates": len(feats),
               "seconds": elapsed, "peak_rss_gb": rss, "top": top},
              open(args.out, "w"), indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
