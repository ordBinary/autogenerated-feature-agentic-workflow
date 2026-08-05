"""Does a precision-at-capacity accept gate still separate signal from junk?

Pre-registered before the numbers were seen:

  Change:   replace AUC with precision@1pct as the accept gate.
  Fails if: on the synthetic oracle the precision noise band does not separate
            the planted features from the null columns -- planted signal
            inside the band, or a null column outside it.
  If it fails: keep AUC as the gate, report precision alongside it, and record
            the failure.

One set of fits answers this for every metric at once, because the harness
scores each fit on all of them. That is also the only fair comparison: two
runs would differ by seed noise as well as by metric.

    python -m experiments.gate_metric_check --rows 120000
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from afd.data.synthetic import make_synthetic
from afd.evaluation.harness import EvalHarness, HarnessConfig
from afd.evaluation.protocol import TemporalProtocol


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rows", type=int, default=120_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-seeds", type=int, default=3)
    p.add_argument("--folds", type=int, default=3)
    p.add_argument("--n-null", type=int, default=8)
    p.add_argument("--out", default="runs/gate_metric_check.json")
    args = p.parse_args()

    frame, spec, ground_truth = make_synthetic(n_rows=args.rows, seed=args.seed)
    y = frame[spec.target].to_numpy().astype(np.int8)
    h = EvalHarness(
        frame=frame,
        y=y,
        spec=spec,
        protocol=TemporalProtocol(n_folds=args.folds, seed=args.seed),
        config=HarnessConfig(n_seeds=args.n_seeds, seed_base=args.seed),
    )
    metrics = h.config.metric_names()
    print(f"rows={h.frame.height} positive_rate={h.y.mean():.5f}")
    print(f"metrics={metrics}\n")

    # Nulls first. Same columns calibrate_noise would use, kept so the band
    # can be computed per metric from one set of fits.
    null_results = []
    for name, col in h._null_columns(args.n_null, seed=7):
        res = h.score_feature(name, values=col)
        null_results.append((name, res))
        print(f"null  {name:<46} auc={res.delta_mean:+.6f}")

    planted = [gt.expr for gt in ground_truth]
    planted_results = []
    for expr in planted:
        res = h.score_feature(expr)
        planted_results.append((expr, res))
        print(f"plant {expr:<46} auc={res.delta_mean:+.6f}")

    q = h.config.noise_quantile
    report: dict = {"rows": args.rows, "quantile": q, "metrics": {}}
    print()
    for m in metrics:
        nulls = [abs(r.summary_for(m)["delta_mean"]) for _, r in null_results]
        band = float(np.quantile(nulls, q))
        rows = []
        for expr, r in planted_results:
            s = r.summary_for(m)
            rows.append(
                {
                    "expr": expr,
                    "delta": s["delta_mean"],
                    "snr": s["snr"],
                    "clears_band": s["delta_mean"] > band,
                    "accepted": s["delta_mean"] > band and s["snr"] > h.config.min_snr,
                }
            )
        n_ok = sum(r["accepted"] for r in rows)
        # A null column outside the band is a false accept the gate would make.
        false_accepts = sum(1 for v in nulls if v > band)
        report["metrics"][m] = {
            "band": band,
            "max_null": max(nulls),
            "false_accepts": false_accepts,
            "planted_accepted": n_ok,
            "planted_total": len(rows),
            "planted": rows,
        }
        print(f"=== {m} ===  band={band:.6f}  nulls>band={false_accepts}")
        for r in rows:
            mark = "ACCEPT" if r["accepted"] else "reject"
            print(
                f"  {mark}  {r['expr']:<46} "
                f"delta={r['delta']:+.6f} snr={r['snr']:.2f}"
            )
        print(f"  planted accepted: {n_ok}/{len(rows)}\n")

    from pathlib import Path

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, default=str))
    print(f"wrote {out}")
    print(f"fits={h.n_fits} seconds={h.total_fit_seconds:.0f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
