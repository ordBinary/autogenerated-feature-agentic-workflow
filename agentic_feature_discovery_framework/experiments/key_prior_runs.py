"""Run the two arms of the item 8 experiment and score the pre-registered test.

The losing condition is in `key_prior_check.py` and was committed before any
of these runs started. This script does not restate it; it reports against it.

Both arms use `--distractor-keys 3`. Arms differ in `--key-prior` only.

Usage:
    python experiments/key_prior_runs.py --seeds 16
    python experiments/key_prior_runs.py --score-only     # re-score the tsv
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
OUT = ROOT / "experiments" / "key_prior_runs.tsv"
PYTHON = sys.executable

# Matches the config the baseline sd of 0.01819 was measured under
# (DESIGN.md Part 3, current 36-op arm), so the two are comparable.
BASE_ARGS = [
    "--dataset", "synthetic",
    "--rows", "120000",
    "--iterations", "5",
    "--evaluations", "40",
    "--distractor-keys", "3",
    "--quiet",
]


def run_one(seed: int, prior: bool) -> dict:
    args = [PYTHON, "-m", "afd.cli", *BASE_ARGS, "--seed", str(seed)]
    if prior:
        args.append("--key-prior")
    t0 = time.time()
    proc = subprocess.run(args, cwd=ROOT, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"seed {seed} prior={prior} failed:\n{proc.stderr[-3000:]}")
    run_id = sorted(
        (ROOT / "runs").glob("*/report.json"), key=lambda p: p.stat().st_mtime
    )[-1]
    report = json.loads(run_id.read_text())
    holdout = report["holdout"]
    accepted = report.get("accepted", [])
    dkey_feats = sum(1 for f in holdout["features"] if "dkey_" in f)
    card_feats = sum(1 for f in holdout["features"] if "card_id" in f)
    return {
        "seed": seed,
        "prior": int(prior),
        "holdout_delta": holdout["holdout_delta"],
        "n_accepted": len(accepted),
        "card_id_features": card_feats,
        "dkey_features": dkey_feats,
        "elapsed_s": round(time.time() - t0, 1),
        "run_id": report["run_id"],
    }


def score(rows: list[dict]) -> None:
    a = np.array([r["holdout_delta"] for r in rows if not r["prior"]], float)
    b = np.array([r["holdout_delta"] for r in rows if r["prior"]], float)
    if len(a) < 3 or len(b) < 3:
        print(f"\nnot enough runs to score: {len(a)} without, {len(b)} with")
        return

    sd_a, sd_b = a.std(ddof=1), b.std(ddof=1)
    ratio = sd_b / sd_a
    # One-sided F test, lower tail: did the prior arm's variance fall?
    f_stat = (sd_b**2) / (sd_a**2)
    p_var = stats.f.cdf(f_stat, len(b) - 1, len(a) - 1)
    t_stat, p_mean = stats.ttest_ind(b, a, equal_var=False)

    print(f"\n{'=' * 70}\nRESULT vs the pre-registered condition\n{'=' * 70}")
    print(f"  no prior : n={len(a)}  mean {a.mean():+.5f}  sd {sd_a:.5f}")
    print(f"  prior    : n={len(b)}  mean {b.mean():+.5f}  sd {sd_b:.5f}")
    print(f"\n  PRIMARY   sd ratio {ratio:.3f}  (fails unless <= 0.67)")
    print(f"            F = {f_stat:.3f}, one-sided p = {p_var:.4f}")
    print(f"  SECONDARY mean change {b.mean() - a.mean():+.5f}"
          f"  (veto; t = {t_stat:.2f}, p = {p_mean:.3f})")

    # 95% CI on each sd, so "unresolved" is visible rather than inferred.
    for label, s, n in (("no prior", sd_a, len(a)), ("prior", sd_b, len(b))):
        lo = s * np.sqrt((n - 1) / stats.chi2.ppf(0.975, n - 1))
        hi = s * np.sqrt((n - 1) / stats.chi2.ppf(0.025, n - 1))
        print(f"  sd 95% CI {label:>9}: {lo:.5f} - {hi:.5f}")

    passed = ratio <= 0.67 and p_var < 0.05
    veto = p_mean < 0.05 and b.mean() < a.mean()
    print(f"\n  VERDICT: {'PASS' if passed and not veto else 'FAIL / UNRESOLVED'}")
    if veto:
        print("  (secondary veto fired: mean fell)")

    for label, key in (("card_id features", "card_id_features"),
                       ("dkey features", "dkey_features"),
                       ("n_accepted", "n_accepted")):
        x = np.mean([r[key] for r in rows if not r["prior"]])
        y = np.mean([r[key] for r in rows if r["prior"]])
        print(f"  {label:>18}: {x:.2f} without -> {y:.2f} with")


def load() -> list[dict]:
    if not OUT.exists():
        return []
    lines = OUT.read_text().strip().splitlines()
    head = lines[0].split("\t")
    return [
        {k: (float(v) if k == "holdout_delta" else
             float(v) if k == "elapsed_s" else
             v if k == "run_id" else int(v))
         for k, v in zip(head, line.split("\t"))}
        for line in lines[1:]
    ]


def save(rows: list[dict]) -> None:
    head = list(rows[0])
    body = "\n".join("\t".join(str(r[k]) for k in head) for r in rows)
    OUT.write_text("\t".join(head) + "\n" + body + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=16)
    ap.add_argument("--score-only", action="store_true")
    args = ap.parse_args()

    rows = load()
    if not args.score_only:
        done = {(r["seed"], r["prior"]) for r in rows}
        # Interleaved so a partial night still has both arms at equal n.
        for seed in range(args.seeds):
            for prior in (False, True):
                if (seed, int(prior)) in done:
                    continue
                r = run_one(seed, prior)
                rows.append(r)
                save(rows)
                print(
                    f"seed {seed:>2} prior={int(prior)}  "
                    f"delta {r['holdout_delta']:+.5f}  "
                    f"card_id {r['card_id_features']}  dkey {r['dkey_features']}  "
                    f"{r['elapsed_s']:.0f}s",
                    flush=True,
                )
    score(rows)


if __name__ == "__main__":
    main()
