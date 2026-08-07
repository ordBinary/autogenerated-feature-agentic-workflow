"""Where does the noise floor come from? (DESIGN.md item 16)

Free: reads per-(fold, seed) deltas already recorded in the run memory stores.
No model fits, no runs.

Item 16 said "raise `n_null`, or otherwise lower the noise floor". The first
half is wrong, and the decomposition below says why. `delta_mean` is the mean
over folds x seeds, so for a null feature it is pure noise whose spread sets
the bar, while a real feature converges on its true effect. **More nulls pin
the bar down more precisely; they do not move it.** Only more FITS lower it.

Which knob buys those fits is not the obvious one:

    Var(delta_mean) = between_fold / n_folds
                    + within_fold / (n_folds * n_seeds)

Both terms carry 1/n_folds; only the second carries 1/n_seeds. Measured over
2384 near-null candidates, the fold-systematic component is **53%** of the
total, so more seeds can never touch half the variance — the asymptote as
n_seeds goes to infinity is 0.88x the current bar, for unbounded compute. More
folds attack both terms, and at equal cost win easily: 6 folds x 3 seeds gives
0.71x for 2x the fits, where 3 folds x 6 seeds gives 0.94x for the same 2x.

CAVEAT, and it is why this is a prediction rather than a result. Changing
`n_folds` changes the folds themselves. These are purged forward-chaining time
folds, so more of them means shorter training windows over different periods —
not simply more draws from one distribution of fold effects. The model assumes
exchangeable fold effects and that assumption gets weaker the further the
extrapolation runs. It is good enough to decide what to try next. It is not
evidence that trying it works.
"""

import glob, json
import numpy as np

per = []
for f in glob.glob("runs/memory-synthetic-*/rejected.jsonl"):
    for line in open(f):
        try: c = json.loads(line)["candidate"]
        except Exception: continue
        ev = c.get("evaluation") or {}
        fs = ev.get("fold_scores")
        if not fs or len(fs) != 9 or c.get("reject_reason") != "no_lift": continue
        per.append({(s["fold"], s["seed"]): s["with_feature"] - s["baseline"] for s in fs})

bf, wi = [], []
for d in per:
    folds = sorted({k[0] for k in d}); seeds = sorted({k[1] for k in d})
    M = np.array([[d[(f, s)] for s in seeds] for f in folds])
    bf.append(M.mean(axis=1).var(ddof=1))
    wi.append(np.mean([M[i].var(ddof=1) for i in range(len(folds))]))
bf, wi = np.mean(bf), np.mean(wi)
obs = np.array([abs(np.mean(list(d.values()))) for d in per])
bar_now = obs.mean() + 3 * obs.std(ddof=1)

def var(nf, ns): return bf / nf + wi / (nf * ns)
v0 = var(3, 3)

print(f"between-fold {bf:.3e}   within-fold(seed) {wi:.3e}   "
      f"fold share {bf/(bf+wi):.1%}")
print(f"current bar (3 folds x 3 seeds, 9 fits): {bar_now:.6f}\n")
print(f"{'folds':>6} {'seeds':>6} {'fits':>6} {'cost':>6} {'bar':>10} {'vs now':>8}")
for nf, ns in [(3,3),(3,6),(3,9),(3,27),(4,3),(5,3),(6,3),(9,3),(6,6),(12,3)]:
    b = bar_now * np.sqrt(var(nf, ns) / v0)
    print(f"{nf:>6} {ns:>6} {nf*ns:>6} {nf*ns/9:>5.1f}x {b:>10.6f} {b/bar_now:>7.2f}x")
print("\nper unit of extra compute, folds beat seeds because both variance")
print("components carry 1/n_folds while only one carries 1/n_seeds.")
