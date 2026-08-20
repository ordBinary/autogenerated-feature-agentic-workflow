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
