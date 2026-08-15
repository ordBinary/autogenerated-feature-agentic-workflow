"""Item 15: re-measure the headline numbers under the gate adopted in item 14.

The accept gate changed on 2026-08-07 from `quantile` to `mean_plus_3sd`. Every
number in DESIGN.md predates that, so none of them describe what the loop now
does. This re-runs the two that matter, on the same seeds as the originals so
the comparison is paired:

  * **IEEE-CIS, `--ops causal`, seeds 0-4.** The deployable number, the one
    that ships. Previously +0.00451, sd 0.00464, 5/5 positive, 0 contaminated.
  * **Synthetic oracle, plain, seeds 0-25.** Previously +0.03622 +- 0.01562.
    This is what item 10's seed count is computed from.

=============================================================================
THIS IS MEASUREMENT. NO DECISION FOLLOWS FROM IT.
=============================================================================

Stated before running, because the obvious temptation needs closing off. If the
new gate produces materially worse holdout gains, that is **recorded as a cost
of item 14**, not acted on. Reverting the gate would be a decision, it would be
a decision made on results seen after the fact, and it would need its own
pre-registration with a losing condition written first.

The reverse temptation is also closed off: if the numbers improve, that is not
evidence the gate change was right either. A stricter bar accepts fewer
features, and fewer-but-better is exactly what it was built to do. The
interesting quantity is what happens to the holdout gain, and it can move in
either direction for reasons that have nothing to do with whether the bar is
correctly placed.

What this run legitimately establishes is narrow: the current numbers, so the
project has a headline that matches its code.

    python -m experiments.regate_headline
    python -m experiments.regate_headline --score-only
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments" / "regate_headline.tsv"
PYTHON = sys.executable

ARMS = {
    "ieee_causal": [
        "--dataset", "ieee", "--sample-rows", "120000",
        "--base-cols", "ieee-core", "--ops", "causal",
        "--iterations", "6", "--evaluations", "40", "--patience", "6",
    ],
    "oracle_plain": [
        "--dataset", "synthetic", "--rows", "120000",
        "--iterations", "5", "--evaluations", "40",
    ],
}

# What the same configuration and seeds gave under noise_estimator="quantile".
# NOTE the IEEE entry originally carried 0.00208, which is the standard ERROR
# quoted in CLAUDE.md, not the sd. That understated the comparison's noise and
# made the change look better determined than it is. The sd from
# experiments/ieee_seed_variance.tsv is 0.00464.
PRIOR = {
    "ieee_causal": {"mean": 0.00451, "sd": 0.00464, "n": 5},
    "oracle_plain": {"mean": 0.03622, "sd": 0.01562, "n": 26},
}


def run_one(arm: str, seed: int) -> dict:
    args = [PYTHON, "-m", "afd.cli", *ARMS[arm], "--seed", str(seed), "--quiet"]
    t0 = time.time()
    proc = subprocess.run(args, cwd=ROOT, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"{arm} seed {seed} failed:\n{proc.stderr[-3000:]}")
    report = json.loads(
        sorted((ROOT / "runs").glob("*/report.json"), key=lambda p: p.stat().st_mtime)[-1]
        .read_text()
    )
    h = report["holdout"]
    # A run that accepts nothing has no holdout to score, so `holdout` carries
    # only a note. Its gain is 0.0 by definition -- the baseline model with no
    # added features. Recording it as 0.0 rather than skipping it matters:
    # under the stricter gate adopted in item 14, zero-acceptance runs are a
    # real outcome, and dropping them would quietly condition the mean on
    # "runs that found something" and overstate the result.
    if "holdout_delta" not in h:
        return {
            "arm": arm,
            "seed": seed,
            "holdout_delta": 0.0,
            "n_accepted": 0,
            "noise_band": report.get("noise_band", float("nan")),
            "contaminated": 0,
            "elapsed_s": round(time.time() - t0, 1),
            "run_id": report["run_id"],
        }
    causality = h.get("causality") or {}
    contaminated = sum(
        1 for v in (causality.get("per_feature") or {}).values()
        if isinstance(v, dict) and v.get("severity") not in (None, "ok")
    )
    return {
        "arm": arm,
        "seed": seed,
        "holdout_delta": h["holdout_delta"],
        "n_accepted": len(report.get("accepted", [])),
        "noise_band": report.get("noise_band", float("nan")),
        "contaminated": contaminated,
        "elapsed_s": round(time.time() - t0, 1),
        "run_id": report["run_id"],
    }


def score(rows: list[dict]) -> None:
    for arm in ARMS:
        vals = np.array([r["holdout_delta"] for r in rows if r["arm"] == arm], float)
        if len(vals) < 3:
            print(f"\n{arm}: only {len(vals)} runs, not scoring")
            continue
        acc = np.array([r["n_accepted"] for r in rows if r["arm"] == arm], float)
        band = np.array([r["noise_band"] for r in rows if r["arm"] == arm], float)
        cont = np.array([r["contaminated"] for r in rows if r["arm"] == arm], float)
        p = PRIOR[arm]
        lo, hi = (
            vals.std(ddof=1) * np.sqrt((len(vals) - 1) / stats.chi2.ppf(q, len(vals) - 1))
            for q in (0.975, 0.025)
        )
        print(f"\n{'=' * 70}\n{arm}  (n={len(vals)}, gate=mean_plus_3sd)\n{'=' * 70}")
        print(f"  holdout delta   {vals.mean():+.5f} +- {vals.std(ddof=1):.5f}"
              f"   (sd 95% CI {lo:.5f}-{hi:.5f})")
        print(f"  positive        {(vals > 0).sum()} / {len(vals)}")
        print(f"  accepted        {acc.mean():.2f} per run")
        print(f"  noise band      {band.mean():.5f}")
        print(f"  contaminated    {cont.sum():.0f} across all runs")
        zero = int((acc == 0).sum())
        if zero:
            print(f"  ZERO-ACCEPTANCE {zero} / {len(acc)} runs found nothing "
                  f"(counted as delta 0.0, not dropped)")
        print(f"\n  under the OLD gate: {p['mean']:+.5f} +- {p['sd']:.5f} (n={p['n']})")
        # Paired where the seed sets match; otherwise report both unpaired.
        if len(vals) == p["n"]:
            se = np.sqrt(vals.var(ddof=1) / len(vals) + p["sd"] ** 2 / p["n"])
            t = (vals.mean() - p["mean"]) / se if se else float("nan")
            print(f"  change {vals.mean() - p['mean']:+.5f}, se {se:.5f}, t = {t:.2f}")
        print("  (recorded as the cost or benefit of item 14; no decision follows)")


def load() -> list[dict]:
    if not OUT.exists():
        return []
    lines = OUT.read_text().strip().splitlines()
    head = lines[0].split("\t")
    floats = {"holdout_delta", "noise_band", "elapsed_s"}
    strs = {"arm", "run_id"}
    return [
        {k: float(v) if k in floats else v if k in strs else int(v)
         for k, v in zip(head, line.split("\t"))}
        for line in lines[1:]
    ]


def save(rows: list[dict]) -> None:
    head = list(rows[0])
    OUT.write_text(
        "\t".join(head) + "\n"
        + "\n".join("\t".join(str(r[k]) for k in head) for r in rows) + "\n"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ieee-seeds", type=int, default=5)
    ap.add_argument("--oracle-seeds", type=int, default=26)
    ap.add_argument("--score-only", action="store_true")
    args = ap.parse_args()

    rows = load()
    if not args.score_only:
        done = {(r["arm"], r["seed"]) for r in rows}
        plan = [("ieee_causal", s) for s in range(args.ieee_seeds)]
        plan += [("oracle_plain", s) for s in range(args.oracle_seeds)]
        for arm, seed in plan:
            if (arm, seed) in done:
                continue
            r = run_one(arm, seed)
            rows.append(r)
            save(rows)
            print(f"{arm:<13} seed {seed:>2}  delta {r['holdout_delta']:+.5f}  "
                  f"accepted {r['n_accepted']:>2}  band {r['noise_band']:.5f}  "
                  f"{r['elapsed_s']:.0f}s", flush=True)
    score(rows)


if __name__ == "__main__":
    main()
