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
    "--quiet",
]

# Three arms. A and B are the pre-registered comparison and differ in the
# prior only. C is not part of that test: it is the plain oracle, no prior and
# no distractors, which is the configuration item 10 will actually run. Its sd
# at n=26 is what the seed count for item 10 has to be computed from -- the
# 0.01819 in DESIGN.md is an n=5 estimate with a 0.60x-2.87x CI, too loose to
# size an experiment with.
ARMS = {
    "A_nodistract_noprior": {"distractors": 0, "prior": False, "in_test": False},
    "B_distract_noprior": {"distractors": 3, "prior": False, "in_test": True},
    "C_distract_prior": {"distractors": 3, "prior": True, "in_test": True},
}


def run_one(seed: int, arm: str) -> dict:
    cfg = ARMS[arm]
    args = [
        PYTHON, "-m", "afd.cli", *BASE_ARGS,
        "--seed", str(seed),
        "--distractor-keys", str(cfg["distractors"]),
    ]
    if cfg["prior"]:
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
        "arm": arm,
        "holdout_delta": holdout["holdout_delta"],
        "n_accepted": len(accepted),
        "card_id_features": card_feats,
        "dkey_features": dkey_feats,
        "elapsed_s": round(time.time() - t0, 1),
        "run_id": report["run_id"],
    }


def _sd_ci(sd: float, n: int) -> tuple[float, float]:
    return (
        sd * np.sqrt((n - 1) / stats.chi2.ppf(0.975, n - 1)),
        sd * np.sqrt((n - 1) / stats.chi2.ppf(0.025, n - 1)),
    )


def seed_count_for_item_10(sd: float) -> None:
    """What item 10 costs, given a measured oracle sd.

    Item 10 compares the LLM arm against the control at equal budget. The
    difference it must resolve is the whole point: DESIGN.md Part 3 puts a
    whole run's gain at 0.0270, so a difference worth acting on is some
    fraction of that.
    """
    print(f"\n{'=' * 70}\nSEED COUNT FOR ITEM 10, from this sd\n{'=' * 70}")
    print(f"  oracle sd (arm A, plain config, n=26) = {sd:.5f}\n")
    print(f"  {'difference to resolve':>22} {'as % of a run':>14} {'n per arm':>10}")
    for frac in (1.0, 0.75, 0.5, 0.33, 0.25):
        diff = 0.0270 * frac
        n = next(
            (
                n
                for n in range(3, 5001)
                if (stats.t.ppf(0.975, 2 * n - 2) + stats.t.ppf(0.80, 2 * n - 2))
                * sd
                * np.sqrt(2 / n)
                <= diff
            ),
            None,
        )
        print(f"  {diff:>22.5f} {frac * 100:>13.0f}% {n if n else '>5000':>10}")
    print("\n  Unpaired. DESIGN.md Part 3 measured the arms correlating at")
    print("  -0.48 across seeds, so pairing made the design worse, not better.")


def score(rows: list[dict]) -> None:
    a = np.array(
        [r["holdout_delta"] for r in rows if r["arm"] == "B_distract_noprior"], float
    )
    b = np.array(
        [r["holdout_delta"] for r in rows if r["arm"] == "C_distract_prior"], float
    )
    plain = np.array(
        [r["holdout_delta"] for r in rows if r["arm"] == "A_nodistract_noprior"], float
    )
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
        lo, hi = _sd_ci(s, n)
        print(f"  sd 95% CI {label:>9}: {lo:.5f} - {hi:.5f}")

    # Three outcomes, not two. The bar is 0.67 and the design resolves 0.60,
    # so a ratio between them is genuinely unresolved and must be said so.
    veto = p_mean < 0.05 and b.mean() < a.mean()
    if ratio <= 0.67 and p_var < 0.05 and not veto:
        verdict = "PASS"
    elif p_var >= 0.05 and ratio < 1.0:
        verdict = "UNRESOLVED (sd fell, not beyond noise at this n)"
    else:
        verdict = "FAIL"
    print(f"\n  VERDICT: {verdict}")
    if veto:
        print("  secondary veto fired: the mean fell significantly")

    print(f"\n  predicted sd ratio was 0.801 (logged pre-run); observed {ratio:.3f}")
    print("  -> the r=0.91 mention model is",
          "consistent" if abs(ratio - 0.801) < 0.15 else "NOT consistent",
          "with the intervention")

    for label, key in (("card_id features", "card_id_features"),
                       ("dkey features", "dkey_features"),
                       ("n_accepted", "n_accepted")):
        x = np.mean([r[key] for r in rows if r["arm"] == "B_distract_noprior"])
        y = np.mean([r[key] for r in rows if r["arm"] == "C_distract_prior"])
        print(f"  {label:>18}: {x:.2f} without -> {y:.2f} with")

    if len(plain) >= 3:
        lo, hi = _sd_ci(plain.std(ddof=1), len(plain))
        print(f"\n  arm A, plain oracle, n={len(plain)}: "
              f"mean {plain.mean():+.5f}  sd {plain.std(ddof=1):.5f} "
              f"(95% CI {lo:.5f}-{hi:.5f})")
        print(f"  DESIGN.md Part 3 had sd 0.01819 from n=5 (CI 0.60x-2.87x).")
        seed_count_for_item_10(plain.std(ddof=1))


def load() -> list[dict]:
    if not OUT.exists():
        return []
    lines = OUT.read_text().strip().splitlines()
    head = lines[0].split("\t")
    floats, strs = {"holdout_delta", "elapsed_s"}, {"run_id", "arm"}
    return [
        {
            k: float(v) if k in floats else v if k in strs else int(v)
            for k, v in zip(head, line.split("\t"))
        }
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
        done = {(r["seed"], r["arm"]) for r in rows}
        # Seed-major so a partial night leaves all three arms at equal n and
        # the comparison stays balanced however far it gets.
        for seed in range(args.seeds):
            for arm in ARMS:
                if (seed, arm) in done:
                    continue
                r = run_one(seed, arm)
                rows.append(r)
                save(rows)
                print(
                    f"seed {seed:>2} {arm:<22} "
                    f"delta {r['holdout_delta']:+.5f}  "
                    f"card_id {r['card_id_features']}  dkey {r['dkey_features']}  "
                    f"{r['elapsed_s']:.0f}s",
                    flush=True,
                )
    score(rows)


if __name__ == "__main__":
    main()
