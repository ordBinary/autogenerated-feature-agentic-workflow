"""Score the PaySim discovery study against its pre-registered rule.

Runner: the study is five plain control-planner CLI runs, one per fresh seed,

    python -m afd.cli --dataset paysim --sample-rows 1060000 \
        --base-cols paysim-core-nobalance --ops causal --purge-seconds 3600 \
        --evaluations 40 --patience 6 --seed <s>

(iterations 6, folds 3, proposals 12, n-seeds 3, minutes 45 are CLI defaults and
match the feasibility run; only the base set and holdout scoring differ). Each
run scores its single-use holdout once, so five runs = the pre-reg's n = 5 with
one holdout per seed (invariant 9). This script only READS the resulting
report.json files and applies the rule fixed in
`experiments/paysim_discovery_prereg.md` -- it spends nothing.

Endpoint (pre-registered, not chosen here):
  primary   : mean holdout AUC gain over the weakened base across the 5 seeds,
              and whether a balance-derived feature is accepted.
  H1        : mean gain > 0 AND positive in >= 4/5 AND >= 1 balance-derived
              feature accepted per seed on average.
  LOSING    : mean gain <= 0, OR fewer than half the seeds accept ANY
              balance-derived feature -> signal not discoverable even with a
              weakened base; PaySim discovery recorded negative. One shot.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

# The four columns removed from the base but kept in the frame. A "balance-
# derived feature" is any accepted expression that references one of them.
BALANCE_COLS = ("oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest")


def _accepted_exprs(report: dict) -> list[str]:
    """Prefer the holdout's scored feature list; fall back to `accepted`."""
    hold = report.get("holdout") or {}
    feats = hold.get("features")
    if feats is not None:
        return list(feats)
    return [a["expr"] for a in report.get("accepted", [])]


def _n_balance_features(exprs: list[str]) -> int:
    return sum(any(c in e for c in BALANCE_COLS) for e in exprs)


def load_seed(run_dir: Path) -> dict:
    report = json.load(open(run_dir / "report.json"))
    hold = report.get("holdout") or {}
    if "holdout_delta" not in hold:
        raise SystemExit(
            f"{run_dir}: no scored holdout (holdout={hold!r}). This run was "
            "--no-holdout or unfinished; the study needs a scored holdout per seed."
        )
    exprs = _accepted_exprs(report)
    return {
        "run_dir": str(run_dir),
        "seed": report.get("state", {}).get("seed", json.load(
            open(run_dir / "manifest.json")).get("seed")),
        "gain": float(hold["holdout_delta"]),
        "n_accepted": len(exprs),
        "n_balance": _n_balance_features(exprs),
        "balance_exprs": [e for e in exprs if any(c in e for c in BALANCE_COLS)],
    }


def score(rows: list[dict]) -> dict:
    gains = np.array([r["gain"] for r in rows])
    n = len(rows)
    mean_gain = float(gains.mean())
    n_pos = int((gains > 0).sum())
    mean_balance_per_seed = float(np.mean([r["n_balance"] for r in rows]))
    n_seeds_with_balance = int(sum(r["n_balance"] > 0 for r in rows))

    # H1 and the losing condition, exactly as pre-registered.
    h1 = (mean_gain > 0) and (n_pos >= 4) and (mean_balance_per_seed >= 1.0)
    losing = (mean_gain <= 0) or (n_seeds_with_balance < (n + 1) // 2)
    if h1:
        verdict = "H1 SUPPORTED: the loop discovers the balance-error signal"
    elif losing:
        verdict = "LOSING CONDITION MET: signal not discoverable with a weakened base"
    else:
        verdict = f"UNRESOLVED at n = {n}: neither H1 nor the losing condition met"

    print(f"\n{'=' * 72}\nPaySim discovery study ({n} seeds, weakened base "
          f"[step, type, amount])\n{'=' * 72}")
    for r in sorted(rows, key=lambda x: x["seed"]):
        be = f"  balance-feats: {r['balance_exprs']}" if r["n_balance"] else ""
        print(f"  seed {r['seed']}: gain {r['gain']:+.5f}  accepted {r['n_accepted']}  "
              f"balance-derived {r['n_balance']}{be}")
    print(f"\n  mean holdout gain      {mean_gain:+.5f}  (positive {n_pos}/{n})")
    print(f"  balance-derived / seed {mean_balance_per_seed:.2f}  "
          f"(seeds with >=1: {n_seeds_with_balance}/{n})")
    print(f"\n  VERDICT: {verdict}")
    print("  NOTE: a positive result is a DISCOVERY-capability claim only. A "
          "deployed\n        PaySim model keeps the raw balances in its base; "
          "this base is\n        deliberately weakened to make discovery the "
          "variable under test.")
    return {
        "n": n, "mean_gain": mean_gain, "n_positive": n_pos,
        "mean_balance_per_seed": mean_balance_per_seed,
        "n_seeds_with_balance": n_seeds_with_balance,
        "h1": h1, "losing": losing, "verdict": verdict, "rows": rows,
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run_dirs", nargs="+", help="the 5 runs/<id> dirs, one per seed")
    p.add_argument("--out", default="experiments/paysim_discovery.json")
    args = p.parse_args()
    rows = [load_seed(Path(d)) for d in args.run_dirs]
    result = score(rows)
    json.dump(result, open(args.out, "w"), indent=2)
    print(f"\n  written {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
