# Pre-registration: PaySim discovery study — can the loop rediscover the balance-error signal?

**Status: RUN 2026-08-21 — H1 SUPPORTED. Result in DESIGN.md "PaySim discovery
study".** Owner directed the run. Five fresh seeds (0–4), one holdout each: mean
holdout gain +0.10188, positive 5/5, a balance-derived feature accepted every
seed, zero contamination. The +0.10 magnitude is a saturation artifact (AUC hits
a ~1.0 ceiling) and is not a precision estimate; the yes/no discovery question is
what it answers. One shot; not re-run. The pre-registration below is kept
verbatim as the rule the run was judged against.

**[Original status, before the run:]** pre-registration, READY TO RUN, not
executed. Owner decision 2026-08-16 ranked this optional/lower-priority (the
framework's *runs-on-a-second-dataset* validity goal is already met). This fixes
the design so that if it is run, it is run against a rule chosen in advance and
spends its single-use holdout once. Do not run it without deciding it is worth
the fits.

## Why the feasibility check said "premature", and what this changes

The PaySim feasibility run (DESIGN.md "PaySim feasibility check", no holdout
spent) found 0 of 72 causal proposals cleared the gate. The measured reason: the
balance-error signal is **redundant with the raw balances already in
`paysim-core`** — the base tree splits on `oldbalanceOrg`, `newbalanceOrig`, etc.
directly, so even the hand-built identity `sub(sub(oldbalanceOrg, amount),
newbalanceOrig)` adds only +0.00235 (61% of the 0.00385 band).

That is a fact about the *base set*, not the dataset. This study changes exactly
one thing, with its mechanism stated so it is not base-tuning-to-pass:

**The four raw balance columns are removed from the BASE MODEL but kept
AVAILABLE to the DSL.** `base_columns = [step, type, amount]` (no balances), while
the frame still contains `oldbalanceOrg / newbalanceOrig / oldbalanceDest /
newbalanceDest` for the planner to build features from. Now the balance-error
relationship is *not* already encoded in the baseline, so a feature that
reconstructs it has real lift to add.

## What this study does and does NOT claim

- **DOES test:** can the loop *discover* the balance-error relationship — the
  known PaySim signal — when it is not handed to the model pre-encoded. A
  discovery-capability question.
- **Does NOT claim** deployment value. A real PaySim model keeps the raw
  balances in the base; this base is deliberately weakened to make discovery the
  variable under test. A positive result is "the loop can find the signal," not
  "removing balances helps a deployed model." State this beside any number.

## Design, fixed here

- Dataset `paysim`, 1.06M rows (feasibility showed the band is fine there:
  0.00385, folds carry 63/157/111 frauds), `--ops causal --purge-seconds 3600`.
- `base_columns = [step, type, amount]`; balance columns present in the frame.
- Budget as feasibility: 6 iterations × 40 evaluations. Control planner
  (`TemplatePlanner`, `exclude_ops=WITHHELD_OPS`), so this is not entangled with
  the LLM-arm work.
- **Fresh seeds; PaySim has never had a holdout scored, so any seeds are clean.**
  n = 5 seeds, holdout scored once each (invariant 9 replication).

## Endpoint and losing condition (pre-registered)

- **Primary:** mean holdout AUC gain over the weakened base across the 5 seeds,
  and whether a balance-derived feature (any expression over the balance columns)
  is among the accepted set.
- **H1:** mean holdout gain > 0 and positive in ≥ 4/5, with ≥ 1 balance-derived
  feature accepted per seed on average — the loop discovers the signal.
- **LOSING CONDITION, fixed now:** mean holdout gain ≤ 0, OR fewer than half the
  seeds accept any balance-derived feature → **the signal is not discoverable
  even with a weakened base**, and PaySim's discovery story is recorded as
  negative. One shot; no re-run with a different base or seed range.

## What would still be open after a positive result

That the *sampler* can reach the balance-error family under a weak base. It would
not show the LLM arm helps on PaySim, nor that discovery beats keeping the raw
balances in a deployed base. Those are separate items.
