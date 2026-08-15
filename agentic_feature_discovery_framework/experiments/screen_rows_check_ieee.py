"""Same test on IEEE-CIS, from freshly sampled proposals. No model fits."""
import sys, collections
sys.path.insert(0, ".")
from afd.agents.planner import TemplatePlanner
from afd.contracts import RunState
from afd.data.ieee import load_ieee
from afd.dsl import compile_expr

NEAR_CONSTANT_SHARE = 0.999
SCREEN, FULL = 50_000, 120_000

frame, spec = load_ieee(sample_rows=FULL)
cols = set(frame.columns)
sub50 = frame.head(SCREEN)

exprs = set()
for seed in range(40):
    p = TemplatePlanner(seed=seed, causal_only=True)
    exprs.update(c.expr for c in p.propose(spec, RunState(), n=25))
exprs = sorted(exprs)
print(f"distinct proposals: {len(exprs)}")

def verdict(f, expr):
    try:
        s = f.select(compile_expr(expr, cols, spec.time_col).alias("f"))["f"]
    except Exception:
        return "compile_error"
    nn = s.drop_nulls()
    if len(nn) == 0: return "all_null"
    if nn.n_unique() <= 1: return "constant"
    top = nn.value_counts().sort("count", descending=True)["count"][0] / len(nn)
    return "constant" if top >= NEAR_CONSTANT_SHARE else "ok"

tally = collections.Counter(); flips = []
for e in exprs:
    a, b = verdict(sub50, e), verdict(frame, e)
    tally[(a, b)] += 1
    if a in ("constant", "all_null") and b == "ok":
        flips.append(e)

print(f"\n{'at 50k':>15} -> {'at 120k':<15} count")
for (a, b), n in sorted(tally.items(), key=lambda kv: -kv[1]):
    print(f"{a:>15} -> {b:<15} {n}")
cut50 = sum(n for (a, _), n in tally.items() if a in ("constant", "all_null"))
print(f"\ncut at 50k: {cut50}   of those, usable at 120k: {len(flips)} "
      f"({100*len(flips)/max(cut50,1):.2f}%)")
print(f"passed 50k but degenerate at 120k (wasted fit): "
      f"{sum(n for (a,b),n in tally.items() if a=='ok' and b!='ok')}")
for e in flips[:8]: print("   ", e)
