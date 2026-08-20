# Item 11 open half: is there a row count where OpenFE and afd both work? — probe plan

**Status: design note. The admissibility rule below is written BEFORE the 120k
OpenFE number exists.** This is deliberate: "find a config where both tools work"
is a search over configs, the exact shape PROTOCOL.md warns about. The rule and
the probe points are fixed here so the result cannot be the config that happened
to pass. No holdout is consumed anywhere in this note; every measurement is
OpenFE cost (candidates, wall-clock, peak RSS) or an afd `--no-holdout` band read.

## The open half, and the one binding constraint

DESIGN.md item 11 / Part 3 "Fork B": afd's discovery loop clears its per-run
noise band only near **120k** IEEE rows (the deployable +0.00537 needed it), and
at 60k it accepts ~0.25 features and halts. OpenFE, given the **whole 394-column
frame**, OOMs well below 120k. Fork B (60k) found afd and OpenFE have *no
overlapping working row count*, and recorded the open half: a venue where both
are healthy at one row count, which needs a bigger box or a lighter OpenFE.

**The lever that does not need a bigger box:** the feasibility experiment
(`ieee_openfe_feasibility.py`) already runs OpenFE on a **fixed symmetric
40-column schema** (IEEE_CORE's 32 numeric + 8 categorical keys ProductCD /
card1-3 / card5-6 / addr1-2), not the whole frame — 780 pairs instead of ~1e6.
Both arms would search that same schema, so it is not a handicap, it is equal
ground. At 30k it costs **2.56 GB / 1998 candidates / 215 s**. Whether it still
fits at 120k is the unmeasured, binding question. If OpenFE-symmetric OOMs at
120k on this machine, the open half is hardware-blocked even with the lever, and
that is a final answer worth recording. If it fits, the comparison is live.

## Admissibility rule (fixed before probing)

A `(schema, rows)` config is **admissible** for the item-11 scored comparison iff
ALL hold:

1. **OpenFE completes** on the fixed symmetric 40-column schema at that row count
   with **peak RSS ≤ 10 GB** — the practical single-job ceiling on this 15 GB
   box (leaves ~5 GB for the OS). The live free figure at probe time is recorded
   too; a config that needs more than is free is infeasible *now* even if ≤ 10 GB
   in principle.
2. **afd clears its per-run noise band** at that row count on the *same* symmetric
   schema — best accepted feature above the measured band, read with
   `--no-holdout` on ≥ 2 fresh seeds. (Measured only if condition 1 passes at that
   row count; if OpenFE OOMs, afd's half is moot.)
3. The schema is the **pre-fixed** symmetric set, imported from
   `ieee_openfe_feasibility.symmetric_columns`, NOT selected by dropping columns
   until OpenFE fits. No per-column search.

The **target row count is 120k** (where afd is known to work). The comparison is
run at the *smallest* admissible row count ≥ the row count at which afd clears
the band on this schema — chosen by the rule, not by which number looked best.

## Probe points (fixed in advance, all recorded incl. OOMs)

OpenFE-symmetric peak RSS and completion at **rows ∈ {60k, 90k, 120k}**, each
under `systemd-run --user --scope -p MemoryMax=6G -p MemorySwapMax=0` (6 GB is
below the 10 GB ceiling but above 30k's 2.56 GB, and is what is free tonight; a
point that OOMs at 6 G is re-read against the 60k/90k curve to estimate its true
peak rather than guessed). 60k and 90k are expected to fit and anchor the curve;
120k is the question.

## Seed hygiene for the eventual scored run (NOT chosen tonight)

IEEE holdout draws already spent: **fork B used seeds 1,2,3,4 and dropped seed 0**
(`baseline_compare_ieee.json`) — and fork B dropped seed 0 precisely because
re-reading one seed's holdout under two configs is a double look, so a 120k
comparison must use seeds *outside* {0,1,2,3,4}. `take_holdout_for` guards only
*within* one process (each PaySim run got `holdout_uses=1` in its own process),
so nothing in the code stops a cross-run second look — the seed choice is the
only protection and it is mine to enforce. Other IEEE runs (item 15 n=5, the
deployable n=5) also spent seeds; the full used-set must be enumerated before a
seed range is chosen. Deferred to the pre-reg, with owner review.

## Bound

**No scored run tonight.** If the probe shows an admissible config, the artifact
is a pre-registration draft (symmetric schema, chosen row count, fresh seed range
justified) for the owner to start. If OpenFE OOMs at every row count where afd
works, the artifact is the recorded finding that item 11's open half is
hardware-blocked on this machine even under the symmetric-schema lever — which
closes the open half as answered, not open.

## Results (2026-08-21) — NO admissible config: condition 1 passes, condition 2 fails

**Condition 1 — OpenFE memory — PASSES at 120k (narrowly, and only as measured).**
OpenFE-symmetric peak RSS, n_jobs=2, MEASURED: 30k **2.56 GB**, 60k **3.83 GB**,
90k **5.26 GB** (1998–2000 candidates each). At 120k n_jobs=2 it OOM'd at the 6 GB
cap — that only bounds its peak *below* 6 GB, it is not a measurement. Re-run at
**n_jobs=1** under a 7.3 GB cap, 120k **completes: 2000 candidates, 6.85 GB,
993 s**. So OpenFE clears the pre-stated 10 GB ceiling at 120k on this schema.

Two caveats the numbers force, neither resolved (nor needing to be):
- **This refutes "OpenFE OOMs at 120k" only for the symmetric 40-column schema at
  n_jobs=1.** Whole-frame OpenFE (394 cols, ~1e6 pairs) at 120k is untested here
  and still presumed to OOM — fork B's whole-frame OOM stands.
- **n_jobs is not clean.** The j2 curve (30/60/90k) extrapolates to ~6.6 GB at
  120k, yet measured j1 came in *higher* at 6.85 GB — fewer workers, more memory,
  the wrong ordering. So peak RSS is either not linear in rows or not monotone in
  n_jobs here. Measured points are 30/60/90k@j2 and 120k@j1; 120k@j2 is unmeasured.

**Condition 2 — afd clears its band on the symmetric schema — FAILS.** Two
throwaway seeds (90, 91), 120k, 40 columns, `--ops causal`, `exclude_ops=
WITHHELD_OPS`, holdout-free (discovery loop only, `take_holdout` never called):

| seed | band | accepted | best delta |
|---:|---:|---:|---:|
| 90 | 0.00188 | **0** | +0.00000 |
| 91 | 0.00243 | **0** | +0.00000 |

afd accepts **nothing** on the 40-column schema at 120k — matching fork B's 60k
result (`k_afd` 0,0,1,0). So the row count was never afd's constraint on this
schema; the 40-column restriction is. afd's headline signal lives in its full
431-column frame, which OpenFE cannot hold in memory.

## Verdict: item 11's open half is answered — no venue on this machine, and the reduced-schema lever fails on afd's side

There is no `(schema, rows)` admissible under the rule. The symmetric schema —
the one lever fork B named for making OpenFE tractable without a bigger box — was
**deliberate equal ground**, not a handicap on afd (the feasibility note argues
for it explicitly). What the data shows is that **equal ground is a venue where
*neither* tool performs**: OpenFE holds 40 columns but afd finds no signal in
them, and afd finds signal in 431 columns but OpenFE cannot hold them. Fork B's
"no overlapping working regime" is confirmed, and strengthened — the overlap is
missing in **column space**, not only row space, so **"a bigger box" no longer
obviously fixes item 11.** More memory buys whole-frame OpenFE at 120k; nothing
in this data says afd's signal survives any schema OpenFE can hold.

**Hypothesis for the owner, NOT tested here (testing it is the trap).** afd may
find nothing on the symmetric schema because its 8 categorical keys (card1-3,
card5-6, addr1-2) sit in the *base* model, so the base already splits on them and
a causal aggregation over the same key adds no lift — the exact redundancy
mechanism that suppressed PaySim under `paysim-core`. If so, a symmetric schema
with the keys available to the DSL but held out of the base might let afd clear
the band while OpenFE still fits. But "move the keys out of the base and see if
afd passes" is one config change chosen after seeing which config failed — the
outer-loop search PROTOCOL forbids. It needs its own pre-registration with the
admissibility rule fixed first, and it is the owner's call whether item 11's open
half is worth that. Recorded as a hypothesis; not run.
