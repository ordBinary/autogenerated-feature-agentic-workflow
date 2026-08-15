"""Did the sampler miss a gate-clearing balance-error feature on PaySim?

The feasibility run's best feature was abs(div(newbalanceDest, oldbalanceOrg)) --
destination/origin balance, NOT the balance-error identity the loader names as
PaySim's known signal. The 72 random draws never proposed the identity. This
scores it by hand on the SAME 1.06M frame, same config, no holdout touched.

Bar is the band already measured for this exact config: 0.00385.
"""
from __future__ import annotations
import numpy as np
from afd.data.paysim import load_paysim, PAYSIM_CORE
from afd.evaluation.harness import EvalHarness, HarnessConfig
from afd.evaluation.protocol import TemporalProtocol

BAND = 0.003853  # measured for this config in commit 13f8828, no recalibration

# Pre-specified: the identity is the primary check. The rest are context, and
# are named here before running so this is not a fishing expedition.
EXPRS = [
    ("balance_error_orig  (THE check)", "sub(sub(oldbalanceOrg, amount), newbalanceOrig)"),
    ("abs(balance_error_orig)",         "abs(sub(sub(oldbalanceOrg, amount), newbalanceOrig))"),
    ("balance_error_dest",              "sub(sub(newbalanceDest, oldbalanceDest), amount)"),
    ("feasibility winner (dest/orig)",  "abs(div(newbalanceDest, oldbalanceOrg))"),
]

def main():
    frame, spec = load_paysim(sample_rows=1_060_000)
    y = frame[spec.target].to_numpy().astype(np.int8)
    present = set(frame.columns)
    base_columns = [c for c in PAYSIM_CORE if c in present]
    protocol = TemporalProtocol(n_folds=3, seed=0, purge_seconds=3600.0)
    harness = EvalHarness(
        frame=frame, y=y, spec=spec, protocol=protocol,
        config=HarnessConfig(n_seeds=3, seed_base=0, metric="auc"),
        base_columns=base_columns,
    )
    print(f"rows={frame.height} base={base_columns}")
    print(f"BAND={BAND}  (delta_mean must exceed this to clear the gate)\n")
    for label, expr in EXPRS:
        r = harness.score_feature(expr)
        clears = "CLEARS" if r.delta_mean > BAND else "below"
        print(f"{label:34s} delta={r.delta_mean:+.5f} snr={r.snr:5.2f} "
              f"({100*r.delta_mean/BAND:+.0f}% of band) {clears}")
        print(f"    {expr}")

if __name__ == "__main__":
    main()
