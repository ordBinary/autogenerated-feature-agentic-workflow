# Pre-registration: item 11's base-redundancy hypothesis — do afd's keys, held out of the base, unblock the IEEE comparison?

**Status: STAGE 1 RUN 2026-08-21 — FAILED at the pre-registered bar. Stage 2 NOT
run (forbidden by the FAIL branch). Hypothesis refuted.** Owner directed stage 1
(free, no holdout). Result: afd accepts a key-based feature on **1 of 3** throwaway
seeds (90: yes / 91: 0 accepts / 92: 0 accepts), against the pre-registered bar of
≥ 2 of 3 → **FAIL**. And the pass was softer than the count implies: 6 of seed 90's
8 "key-based" accepts are `sub(C_i, card2)` — `card2` used as a raw *numeric* in a
subtraction, not as a group key — so the counter's stated premise ("a key appears
in an afd expr only as a group key in this schema") is wrong, and the gate was
*generous* yet still failed. Two of three seeds accepted nothing at all on a
32-column base (band ~0.003), consistent with the r = 0.91 planner-variance result
and fork B's 60k `k_afd`≈0: the reduced schema starves afd regardless of what is in
the base. **The PaySim contrast is the finding:** removing the raw balances from
PaySim's base flipped 0 → 22–29 accepts on 5/5 seeds; removing the keys from IEEE's
base gave 1/3 seeds anything, mostly not via aggregation. Same intervention, same
mechanism hypothesis, opposite outcome — so base-redundancy was PaySim-specific,
not a general explanation for afd finding nothing on a reduced schema. Item 11's
open half stays closed. One shot; no re-run at more seeds or a looser gate
(§ "One shot"). Full numbers: `item11_keys_out_stage1_seed{90,91,92}.json`.

**[Original status, before the run:]** pre-registration, NOT run. Owner-directed
(2026-08-21). Written before any number exists for the keys-out-of-base
configuration. Owner reviews this before any fits, as the domain-arm pre-reg was
reviewed and item 10's was not.

## Provenance disclosure (this design was chosen after seeing a failing config)

The item-11 probe (`item11_openfe_120k_probe.md`, 2026-08-21) established two facts
with no holdout spent: OpenFE fits 120k on the symmetric 40-column schema (6.85 GB,
n_jobs=1), and **afd accepts 0 features on that schema at 120k** (throwaway seeds
90/91, band ~0.002). So I have seen the *failing* configuration — afd with the 8
categorical keys IN the base. Designing "take the keys OUT of the base and re-check
afd" is therefore a config change chosen after seeing which config failed, the
outer-loop shape PROTOCOL.md exists to prevent. Two things keep it honest, and they
are the reason this is a written pre-registration rather than a probe I ran:

1. **The mechanism is independently established, not fitted to IEEE.** The PaySim
   discovery study (DESIGN.md "PaySim discovery study", 2026-08-21) measured the
   same redundancy directly: with the raw balances IN `paysim-core`, the loop
   accepted 0; with them removed from the base but kept in the frame, it accepted
   22–29. The hypothesis here is that IEEE's categorical keys play the balances'
   role — the base tree splits on `card1` directly, so a causal aggregation over
   `card1` adds no lift. This is a prediction from a prior measurement, not a
   knob turned until afd passes.
2. **No IEEE holdout has ever been scored on this schema.** The failing config was
   read on dev folds only (`--no-holdout`). This design has not seen a single
   IEEE holdout number, so it cannot be fitted to one.

## The hypothesis, and what would refute it

**H:** afd finds nothing on the symmetric schema because its 8 categorical keys
(`ProductCD, card1-3, card5-6, addr1-2`) sit in the *base* model, which absorbs the
signal a causal aggregation over the same key would otherwise add. Remove the keys
from the base (keep them in the frame as group-key material) and afd's aggregations
gain lift, clearing the band — restoring a venue where afd works AND OpenFE fits.

**Refuted if:** with the keys out of the base, afd *still* accepts ~nothing at 120k.
That would mean afd needs more than these 40 columns regardless of the base, the
redundancy was not the cause, and item 11's open half is closed harder — the two
tools do not overlap in column space and no base change fixes it.

## Design, fixed here

**The base change, stated so it cannot drift.** BASE model = the 32 `IEEE_CORE`
numerics (`TransactionAmt, dist1-2, C1-14, D1-15`), imported from `afd.cli.IEEE_CORE`.
The 8 categorical keys stay in the FRAME (`reduced_frame`'s 40-column schema is
unchanged) but are removed from the base matrix for **all three arms** (base, afd,
openfe), so no arm gets them pre-encoded and every arm may build features from them.
This is the exact IEEE parallel of `paysim-core-nobalance`. Plumbing:
`experiments/baseline_compare_ieee.py` gets a `--keys-out-of-base` flag that (a)
passes `base_columns=[IEEE_CORE ∩ frame]` to the afd discovery harness in
`afd_exprs`, and (b) builds `X_base` from the same 32 columns in `run_seed`. The
flag OFF reproduces fork B byte-for-byte. A stage-0 assertion prints the base column
count (must be 32) and confirms the 8 keys are in the frame and absent from the base,
so a mis-wire is caught before any fit.

**Rows / ops / budget:** 120k rows, `--ops causal` (afd), OpenFE **n_jobs=1**
(the config that fits 120k in 6.85 GB), OpenFE and afd both fixed k=20, afd budget
12 iterations × 150 evaluations — all as fork B, only the base changes.

### Stage 1 — free precondition (`--no-holdout`, spends nothing)

afd band read on the keys-out base at 120k, **three throwaway seeds (90, 91, 92)** —
90 and 91 are reused from the probe deliberately, so the keys-in vs keys-out contrast
is on the same seeds; 92 is added for a third point. Discovery loop only; `take_holdout`
never called.

The gate is on **key-based accepts, not any accept** — a 32-column base is weaker
than the 40-column one, which lowers the band on its own, so afd accepting *some*
feature is not evidence the keys-out change did anything. What the hypothesis
predicts is that features *built over the 8 keys* gain lift. In this schema a key
appears in an afd expression only as a group key, so "the accepted expr references
one of the 8 keys" is the test (`cmean_by(TransactionAmt, card1)` counts;
`div(C6, D4)` does not).

- **PASS (proceed to stage 2):** afd accepts ≥ 1 **key-based** feature on **≥ 2 of
  the 3** seeds.
- **FAIL (stop; hypothesis refuted):** fewer than 2 of 3 seeds accept any
  key-based feature. Record the refutation — a weaker base alone did not surface
  key aggregations, so the redundancy was not what suppressed afd — do not run
  stage 2, item 11's open half is closed. One shot.

Stage 1 is free, so the owner can run it, read the result, and only then decide
whether stage 2's holdout is worth spending.

### Stage 2 — the scored comparison (spends one IEEE holdout per seed)

Runs **only if stage 1 passes.** afd vs OpenFE, keys-out base, 120k, **n = 5 fresh
seeds**, one holdout each via `take_holdout_for(("base", "afd", "openfe"))`.

- **Seed hygiene (the only real protection — `take_holdout_for` guards only within a
  process).** The real IEEE dataset is named **`ieee-cis`** in the manifests (the
  oracle is `synthetic-ieee-like`, a different holdout, and PaySim is `paysim`). A
  scan of all 131 run manifests on 2026-08-21 found `ieee-cis` holdout seeds spent =
  **{0, 1, 2, 3, 4}** (fork B used 1–4 and dropped 0; the deployable n=5 used 0–4).
  Stage 2 uses **seeds 20–24**, confirmed unused by that scan. `runs/` is gitignored
  and can be pruned, so the runner MUST re-scan `runs/*/manifest.json` for any
  `dataset` starting `ieee` with a seed in 20–24 and abort if one exists; if `runs/`
  has been emptied since this pre-reg, absence of a manifest is not proof and the
  fallback is a higher range no plausible prior run touched.
- **Primary endpoint:** paired `afd − openfe` holdout gain over the keys-out base
  across the 5 seeds; report mean, se, paired t, sign count. **Direction-neutral:**
  `afd` wins at t > 2, `OpenFE` wins at t < −2, else **UNRESOLVED at n = 5** — the
  honest and likely outcome, since fork B showed both arms collapse toward base on
  reduced IEEE, and not a failure.
- **Secondary, reported not decisive:** does afd beat base (the discovery-capability
  half the keys-out change is meant to restore), and does OpenFE beat base.

## Exact commands (plumbing built and tested; the run is NOT done)

The `--keys-out-of-base`, `--band-only` and `--seed-base` flags are in
`baseline_compare_ieee.py`; with all flags off it reproduces fork B byte-for-byte
(the refactor is behavior-preserving). `tests/test_item11_keys_out_of_base.py`
pins the base/key partition; the runner asserts it again at stage 0 on the real
frame. Run each under a memory cap (OpenFE at 120k needs ~6.85 GB at n_jobs=1):

```
# Stage 1 — free, spends no holdout. Throwaway seeds 90,91,92.
python -m experiments.baseline_compare_ieee --keys-out-of-base --band-only \
    --rows 120000 --out experiments/item11_keys_out_stage1.json

# Stage 2 — ONLY if stage 1 PASSES. Spends IEEE holdout seeds 20-24 (confirm
# no runs/*/manifest.json with dataset=ieee used them first).
python -m experiments.baseline_compare_ieee --keys-out-of-base \
    --rows 120000 --n-jobs 1 --seed-base 20 \
    --out experiments/item11_keys_out_stage2.json
```

## One shot

No second base variant, seed range, or budget if stage 1 fails or stage 2 is
unresolved. If afd clears the band with keys-out but the comparison is unresolved,
that is the answer and it is recorded as such — the temptation to try k=50 or a
third schema is the exact selection this framework exists to prevent.

## What a result does and does not claim

- **DOES test:** whether the base-redundancy mechanism (measured on PaySim) explains
  afd's zero on the symmetric IEEE schema, and — if it does — whether afd and OpenFE
  can be compared on one fair venue at a row count where both work.
- **Does NOT claim** a deployable IEEE number: the keys-out base is weakened on
  purpose to make discovery the variable, exactly as PaySim's was. A positive afd-vs-
  base result is "the loop discovers key aggregations when they are not pre-encoded,"
  not "remove the keys in a deployed model." The 40-column restriction also still
  binds — this says nothing about afd on its full 431-column frame.
