"""Item 5's premise, per-seed so each expression is tested on its own frame."""
import glob, json, re, sys, collections
sys.path.insert(0, ".")
from afd.data.synthetic import make_synthetic
from afd.dsl import compile_expr

NEAR_CONSTANT_SHARE = 0.999
SCREEN, FULL = 50_000, 120_000

by_seed = collections.defaultdict(set)
for f in glob.glob("runs/memory-synthetic-*/rejected.jsonl"):
    seed = int(re.search(r"-s(\d+)-", f).group(1))
    for line in open(f):
        try: c = json.loads(line)["candidate"]
        except Exception: continue
        if c.get("reject_reason") == "constant":
            by_seed[seed].add(c["expr"])

def verdict(frame, cols, tcol, expr, n):
    sub = frame.head(n)
    try:
        s = sub.select(compile_expr(expr, cols, tcol).alias("f"))["f"]
    except Exception:
        return "compile_error"
    nn = s.drop_nulls()
    if len(nn) == 0: return "all_null"
    if nn.n_unique() <= 1: return "constant"
    top = nn.value_counts().sort("count", descending=True)["count"][0] / len(nn)
    return "constant" if top >= NEAR_CONSTANT_SHARE else "ok"

tally = collections.Counter(); flips = []; total = 0
for seed in sorted(by_seed):
    # distractors=3 is a superset frame: the extra columns come from a
    # separate rng stream, so every other column is bit-identical either way.
    frame, spec, _ = make_synthetic(n_rows=FULL, seed=seed, n_distractor_keys=3)
    cols = set(frame.columns)
    for e in by_seed[seed]:
        total += 1
        a = verdict(frame, cols, spec.time_col, e, SCREEN)
        b = verdict(frame, cols, spec.time_col, e, FULL)
        tally[(a, b)] += 1
        if a == "constant" and b == "ok":
            flips.append((seed, e))

print(f"seeds: {len(by_seed)}   distinct CONSTANT-rejected expressions: {total}\n")
print(f"{'at 50k':>15} -> {'at 120k':<15} count")
for (a, b), n in sorted(tally.items(), key=lambda kv: -kv[1]):
    print(f"{a:>15} -> {b:<15} {n}")
n_flip = len(flips)
print(f"\nrejected at 50k but usable at 120k: {n_flip} of {total} "
      f"({100*n_flip/max(total,1):.2f}%)")
for s, e in flips[:10]: print(f"    seed {s}: {e}")
