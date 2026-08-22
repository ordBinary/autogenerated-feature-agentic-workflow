# Pre-registration: window-ops proposal check, powered — the "more seeds" successor

**Status: RUN 2026-08-22 — UNRESOLVED at n=218; window ops stay withheld.** Five-
signal hit rate A 0.357 / B 0.368, paired **+0.011, t = 0.84** (bar t > 2) → FAIL
primary; VETO passes (four-signal ratio 0.943). The gap *shrank* from the n=60
pilot's +0.026 — the pilot was optimistic, and the proposal-level effect is small
and unresolved at proper power. Read once, as pre-registered; not re-run. Full
numbers in `window_ops_check_n218.json` and DESIGN.md item 9. The
pre-registration below is kept verbatim as the rule the run was judged against.

**Written and committed BEFORE the n=218 numbers existed.**

Item 9's window-ops check (`window_ops_check.py`) ran at n=60 and came back
**unresolved**: arm B's five-signal hit rate beat arm A's by +0.026 (0.357 →
0.383) at **t = 1.05**, against a pre-registered bar of t > 2. DESIGN.md records
why n=60 could not resolve it — "n = 60 was chosen because proposals are free
rather than from a power calculation; +0.027 needs 218" — and flags the required
successor explicitly: *"A successor must state its change before running, since
both obvious ones — fewer window sizes, more seeds — were visible only after the
result. Not re-run."*

**This is that successor for the "more seeds" branch, stated before running.** It
is not a naive re-run: n is fixed at 218 here, in advance, from the n=60 effect
size treated as a pilot; the run reads **once** at n=218; nothing else changes.

## The one change, and everything held fixed

- **Change:** n = 60 → **n = 218 seeds per arm** (seeds 0–217). 218 is the item's
  own number — the n at which a +0.027 paired hit-rate gap reaches t = 2 — not a
  value chosen to cross the bar. Optional stopping is excluded: the run goes to
  218 and is read once, not peeked-and-stopped.
- **Held identical to `window_ops_check.py`:** the five window ops and their
  k-values {3, 5, 10, 25}; the window signal `wspan_by(TransactionDT, card_id, 5)`
  at `window_weight = 0.7`; 20k rows, 5 iterations, 40 evaluations; proposal-level
  endpoint (whether the planner writes each planted expression within budget), **no
  model fits**; paired by seed.

## Decision rule (unchanged from the incumbent pre-registration)

- **PRIMARY:** arm B's hit rate over all five planted signals beats arm A's,
  paired by seed, at **t > 2** → the proposal-level effect is real.
- **VETO:** reject regardless if the four-original-signal hit rate falls > 20%
  relative (ratio < 0.80).
- **IF NEITHER:** unresolved, ops stay withheld.

## What a pass does and does NOT do

A pass resolves **only** the proposal-level input, and matters because the r = 0.91
proposal→end-to-end link has one validated advance prediction behind it. **It does
not adopt the ops.** Adoption still obliges an end-to-end headline re-measurement
(more ops at a fixed evaluation budget can move the accepted set), which spends a
holdout and is a separate, owner-gated decision. This run cannot trigger that; it
only tells us whether the proposal-level effect the n=60 pilot hinted at is real.

## One shot

n = 218, read once. No further extension, no change to k-values, op count, or the
window signal — the incumbent's one-shot clause carries over. If it is still
unresolved at 218, that is the answer, and the "fewer window sizes" branch is a
different successor needing its own pre-registration.
