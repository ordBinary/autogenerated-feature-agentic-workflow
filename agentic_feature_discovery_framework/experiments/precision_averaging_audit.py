"""Item 12, the one surviving fix: average precision over a range of capacities.

AUDIT, not a pre-registration -- like `gate_metric_premises.py`, it spends NO
model fits and reads NO endpoint. It reads precision deltas ALREADY RECORDED on
disk (every harness fit stores precision@{0.5,1,2}pct per fold, and
`summary_for` exists to read them back). Where the arithmetic settles it, no run
can overturn it.

=============================================================================
THE CLAIM AND WHY IT IS CHECKABLE FOR FREE
=============================================================================

DESIGN.md item 12, verbatim: "average precision over a range of capacities so
single rows crossing the cut matter less." The mechanism claimed is variance
reduction: averaging m estimators of pairwise correlation rho cuts the variance
by (1 + (m-1)*rho)/m, so the sd of the averaged delta is sqrt((1+2*rho)/3) of a
single one at m=3.

The expectation going in was that the three capacities are NESTED PREFIXES of
one ranking (top 0.5% inside top 1% inside top 2%), so their deltas would be
highly correlated and averaging would buy almost nothing -- the same arithmetic
that killed the other two fixes.

**That expectation was measured FALSE.** The nesting is a fact about the LEVELS;
the gate reads the DELTAS, and a feature reshuffles which rows sit at each cut
differently, so the per-fold delta correlation is only rho ~ 0.20. Averaging
three weakly-correlated estimators cuts the sd by ~32%, not a few percent. So
arithmetic does NOT settle this fix, and the audit's job becomes the narrower
question below.

The sd cut is necessary but not sufficient: a gate improves only if the
signal/noise SEPARATION improves. So the deciding free reading is per-feature
snr on the averaged metric vs precision@1pct, for SIGNAL (accepted) features AND
for NEAR-NULL (rejected) features separately. If averaging lifts both equally it
is inert; if it lifts signal more than noise the separation is real. All off
disk, no fits.

=============================================================================
WHAT IS COMPUTED
=============================================================================

Pooled over recorded ORACLE runs (memory-synthetic-*), per (feature, fold, seed):
    d_c = with_feature[precision@c] - baseline[precision@c],  c in {0.5,1,2}%

  * rho: mean pairwise correlation of (d_0.5, d_1, d_2) across all fold rows.
  * implied sd factor sqrt((1+2*rho)/3) -- the averaged metric's per-fold sd
    relative to precision@1% alone.
  * effect at each capacity and the averaged effect (mean delta of ACCEPTED,
    i.e. signal, features) -- averaging must not gut the effect either.
  * per-feature snr on precision@1% vs on the averaged metric, signal features:
    does the gate statistic actually separate better?
"""

from __future__ import annotations

import glob
import json

import numpy as np

CAPS = ["precision@0.5pct", "precision@1pct", "precision@2pct"]


def fold_deltas(ev: dict) -> np.ndarray | None:
    """(n_folds, 3) matrix of per-fold precision deltas, or None if unavailable."""
    fs = ev.get("fold_scores") or []
    rows = []
    for f in fs:
        b, w = f.get("baseline_metrics") or {}, f.get("with_feature_metrics") or {}
        if all(c in b and c in w for c in CAPS):
            rows.append([w[c] - b[c] for c in CAPS])
    return np.array(rows, float) if rows else None


def collect(paths):
    signal, noise, allf = [], [], []
    for p in paths:
        for line in open(p):
            try:
                rec = json.loads(line)
            except Exception:
                continue
            cand = rec.get("candidate", rec)
            ev = cand.get("evaluation") or {}
            d = fold_deltas(ev)
            if d is None or len(d) < 2:
                continue
            allf.append(d)
            (signal if "accepted" in p else noise).append(d)
    return signal, noise, allf


def per_feature_snr(feats):
    """median snr on precision@1pct and on the averaged metric, over features."""
    snr1, snra = [], []
    for d in feats:
        n = len(d)
        s1 = d[:, 1].std(ddof=1)
        da = d.mean(1); sa = da.std(ddof=1)
        if s1 > 0: snr1.append(abs(d[:, 1].mean()) / (s1 / np.sqrt(n)))
        if sa > 0: snra.append(abs(da.mean()) / (sa / np.sqrt(n)))
    return np.median(snr1), np.median(snra)


def main() -> int:
    paths = sorted(glob.glob("runs/memory-synthetic-*/accepted.jsonl")
                   + glob.glob("runs/memory-synthetic-*/rejected.jsonl"))
    signal, noise, allf = collect(paths)
    print(f"\n{'=' * 74}\nPRECISION-AVERAGING AUDIT (free, {len(allf)} features off disk, oracle)\n{'=' * 74}")
    if not allf:
        print("  no recorded fold precision on disk"); return 0

    pooled = np.vstack(allf)                       # (N_folds_total, 3)
    C = np.corrcoef(pooled.T)
    rho = float((C[0, 1] + C[0, 2] + C[1, 2]) / 3)
    sd_factor = float(np.sqrt((1 + 2 * rho) / 3))
    cut = (1 - sd_factor) * 100
    print(f"\n  rho (mean pairwise corr of capacity DELTAS) = {rho:.3f}"
          f"   [0.5-1 {C[0,1]:.3f}  0.5-2 {C[0,2]:.3f}  1-2 {C[1,2]:.3f}]")
    print(f"  implied averaged-metric sd factor sqrt((1+2rho)/3) = {sd_factor:.3f}"
          f"   ({cut:.0f}% sd reduction) -- NOT the few-percent a high rho would give")

    if signal:
        eff = np.array([d.mean(0) for d in signal])
        print(f"\n  signal effect (mean delta), n={len(signal)} accepted features:")
        for i, c in enumerate(CAPS):
            print(f"    {c:16s} {eff[:,i].mean():+.5f}")
        print(f"    {'averaged':16s} {eff.mean(1).mean():+.5f}")

    # THE DECIDING READING: does averaging improve signal/noise SEPARATION, or
    # lift both equally (inert)? Same snr on accepted (signal) and rejected
    # (near-null) features.
    s1_sig, sa_sig = per_feature_snr(signal)
    s1_noi, sa_noi = per_feature_snr(noise)
    print(f"\n  per-feature snr (median): {'precision@1pct':>16s}  {'averaged':>10s}  ratio")
    print(f"    signal  (n={len(signal):4d})     {s1_sig:14.2f}  {sa_sig:10.2f}  {sa_sig/s1_sig:.3f}")
    print(f"    near-null(n={len(noise):4d})     {s1_noi:14.2f}  {sa_noi:10.2f}  {sa_noi/s1_noi:.3f}")

    sig_gain, noi_gain = sa_sig / s1_sig, sa_noi / s1_noi
    separation = sig_gain / noi_gain
    print(f"\n  VERDICT:")
    print(f"  averaging cuts per-fold sd {cut:.0f}% (rho={rho:.2f}) -- arithmetic does NOT kill it.")
    if separation > 1.05:
        print(f"  Signal snr rises {(sig_gain-1)*100:.0f}%, near-null {(noi_gain-1)*100:.0f}%: the")
        print(f"  SEPARATION improves {(separation-1)*100:.0f}%. The fix is LIVE -- it survives the")
        print(f"  free audit and needs a pre-registered band measurement on null fits. Item 12")
        print(f"  does NOT close: two fixes refuted on arithmetic, the third survives.")
    else:
        print(f"  Signal snr rises {(sig_gain-1)*100:.0f}%, near-null {(noi_gain-1)*100:.0f}%: averaging")
        print(f"  lifts BOTH ~equally, so the gate is no better off. INERT -- item 12 closes")
        print(f"  three-for-three, all named fixes refuted.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
