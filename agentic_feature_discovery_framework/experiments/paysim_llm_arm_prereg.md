# Pre-registration (DRAFT): PaySim LLM arm — does agentic LLM planning beat random on a second fraud dataset?

**Status: STAGE 1 RUN 2026-08-22 — FAILED. Stage 2 NOT run (forbidden by the FAIL
branch). The PaySim LLM arm is closed; no holdout spent.** Owner directed the run
after reviewing this design. Result (`experiments/paysim_llm_arm_stage1.py`,
`paysim_llm_arm_stage1.json`): the best of 8 pre-specified well-specified mule
features clears the per-seed band on **0 of 3** throwaway seeds (93/94/95), against
the bar of ≥ 2 of 3 → **FAIL**.

| seed | band | best mule feature | best delta | % of band |
|---:|---:|---|---:|---:|
| 93 | 0.00607 | `cmax_by(newbalanceOrig, nameDest)` | +0.00049 | 8 % |
| 94 | 0.00629 | `cmax_by(newbalanceOrig, nameDest)` | +0.00074 | 12 % |
| 95 | 0.00564 | `cmax_by(newbalanceOrig, nameDest)` | +0.00159 | 28 % |

Four things the run establishes, beyond the bare FAIL:

1. **The screen was never the binding constraint — intrinsic strength is.** Stage 1
   hand-builds the features and scores them with `harness.score_feature`, which
   compiles and evaluates on the *full* 1.06M frame; `execute_sample_rows` gates
   only the orchestrator's cheap pre-filter (`afd/orchestrator.py:180`), which a
   direct score never touches. So this is the family's **unscreened ceiling** — the
   best a perfectly-specified mule feature could do — and it is far sub-band. No
   screen fix could rescue it, which is a *stronger* FAIL than the pre-reg's
   screen-focused framing anticipated.
2. **Most of the family is negative, not merely weak.** `cmean_by(amount,
   nameDest)` −0.00286, `cum_count_by(nameDest)` −0.00248; five of eight forms are
   negative on two of three seeds. Destination aggregation *hurts* on top of
   `paysim-core` — the same redundancy as the balance columns: the base already
   carries what these add, and they contribute variance. This kills the mule route
   more thoroughly than a near-miss would.
3. **The one non-negative member aggregates a balance, not a velocity.**
   `cmax_by(newbalanceOrig, nameDest)` is best on all three seeds — a *balance*
   column over the destination key — while every pure-velocity form
   (`cum_count_by`, `time_since_prev_by`, `cmean_by(amount,…)`) is negative. So
   PaySim's destination-entity signal, such as it is, is still the balance signal
   wearing a group key; there was no separate mule/velocity story to find.
4. **The band is seed-variable, and feasibility's 0.00385 was one low seed.** Same
   config exactly (n_folds 3, purge 3600, n_seeds 3, n_null 8, `paysim-core`);
   only the seed differs, and the band spans 0.00564–0.00629 here vs feasibility's
   single-seed 0.00385 (band CV ≈ 0.21, DESIGN item 7). The "56 % of band" in the
   record was therefore optimistic; against a representative band the mule ceiling
   is ~8–28 %, and even against 0.00385 it is only ~41 %.

**So both PaySim venues fail, in opposite directions:** `paysim-core` makes
balance-error redundant *and* the mule family sub-band-or-negative;
`paysim-core-nobalance` makes balance-error so easy random saturates AUC 5/5. There
is no PaySim configuration that hosts an LLM-vs-control contrast, and that is
recorded at **zero holdout cost** — which is exactly what the two-stage gate was
for. **No third venue is proposed:** a base tuned between the two until the
contrast appears is the search this design exists to avoid. The item-10 oracle
result stands alone; its transfer to a second fraud dataset is unmeasurable with
the venues available.

**[Original DRAFT status, before the run:]** DRAFT, NOT run. Written before any
PaySim LLM-vs-control number exists. The runner does not exist yet; this fixes the
design, the venue, the endpoint and the losing condition first, so the owner
reviews them before any fits (as the domain-arm pre-reg was reviewed, and item
10's was not).

## Provenance disclosure (what this session has already seen)

This session has read `synthetic.py` (the oracle answer key), the PaySim
feasibility finding, and the PaySim discovery result (+0.10188, saturated). So it
is contaminated for authoring PaySim *content*. It does **not** author any
proposal here: the design below routes proposals to a **cold sub-agent** exactly
as item 10 does, and the venue is chosen so that the one thing this session knows
about PaySim (its balance-error signal) cannot decide the result — see
"Contamination" below. The orchestrating session routes prompts and proposals
between files without reading them, the blinding item 10 established.

## The claim

Item 10 established, on the synthetic oracle at equal evaluation budget: the
**agentic LLM planner beats the random control** (paired +0.03962, t = 6.29, 6/6;
matched-k confirmed the edge is per-feature quality, not count). The oracle is an
abstract schema its author never saw. **This asks whether that edge transfers to
PaySim** — a real, *interpretable* fraud dataset, where "domain reasoning" means
something the oracle's abstraction cannot stand in for.

## Why PaySim is a hard venue — and why that is the whole design problem

PaySim has exactly two known signals, and neither base makes a clean
LLM-vs-control contrast on its own:

| signal | strength | why a naive venue fails |
|---|---|---|
| **balance-error** (`oldbalanceOrg − amount − newbalanceOrig`) | strong, near-deterministic | Redundant with the raw balances in `paysim-core` (feasibility: even the exact identity adds only 61 % of the band). Removing them (`paysim-core-nobalance`) makes it so easy that **random already recovers it 5/5 and AUC saturates at ~1.0** (the discovery study) — no room for the LLM to show an edge. |
| **mule / velocity aggregation** over `nameDest` (the destination account) | real but weak, and **already measured sub-band** | Feasibility *did* reach and evaluate this family — `cmax_by(newbalanceOrig, nameDest)`, `delta_prev_by(oldbalanceOrg, nameDest)` scored "positive but weak," and the best *any* reachable feature reached was **+0.00216 against a 0.00385 band (56 %)**. So random reaches the family; it just does not clear the gate with it, partly because `nameDest` is **starved at the 50k screen** (sparse repetition on the screening slice) and partly because the members random proposes are poorly specified (14 % of proposals reach the family, scattered over many forms). |

So `paysim-core` gives both arms ~0 (nothing reachable), and
`paysim-core-nobalance` saturates the control arm. A holdout-AUC contrast on
either is doomed to "unresolved." **The venue must leave exactly one signal that
is reachable-but-hard: the mule aggregation.**

## The venue: `paysim-core` base + a fixed screen, so the only winning move is the mule aggregation

- **Base = `paysim-core`** (the four balances stay in the base). This is
  deliberate: it makes the balance-error signal **redundant**, so a proposal that
  reconstructs it adds no lift. The strong, memorizable signal is neutralised as a
  route to winning.
- **Fix the documented screen starvation.** Raise `execute_sample_rows` from 50k
  (so the `nameDest` aggregations survive screening and reach full evaluation on
  the 1.06M-row dev folds). This addresses a *named measurement artefact* from the
  feasibility run, with its mechanism stated — not a knob turned until PaySim
  passes. Whether the fix is enough is Stage 1's job, below.

On this venue, the **only** reachable signal is the mule/velocity aggregation over
the destination entity. The contrast is **not** "random never gets there" —
feasibility shows random reaches the family. It is **specification quality**:
random scatters over many poorly-chosen members and clears the gate with none of
them (best 56 % of band); an LLM that reasons "aggregate over the destination
account to catch money mules" proposes a *well-specified* member — the right
numeric under the right causal op — and the question is whether that better
specification, plus the screen fix, is what carries it over the band where random's
scattered attempts do not. If the screen fix alone lifts the whole family over the
band, it lifts it for both arms and there is no edge; the LLM's advantage, if any,
is in reaching a *sharper* member at equal budget.

## Contamination: neutralised by the venue, not assumed away

PaySim is a public dataset; a cold sub-agent shown the columns
(`oldbalanceOrg … nameDest`) will recognise it and may recall its balance-error
signal. The design makes that recall **worthless**:

1. On `paysim-core`, reconstructing the balance-error adds no lift (redundant), so
   reciting PaySim's famous signal cannot win the contrast.
2. The one winning route — aggregate over `nameDest` — is **general fraud domain
   knowledge**: "aggregate over the destination/beneficiary entity to detect
   mules and velocity" applies to any transaction dataset with a destination
   column, and follows from the visible column semantics. It is not a
   PaySim-specific memorised feature.

Contrast IEEE, which is excluded precisely because its winning features
(`card1 + addr1 + D1n`) are arbitrary combinations of anonymised columns that can
only be **recited**, never derived. PaySim's interpretable schema is what makes a
clean LLM-vs-control test possible here: a win measures *domain reasoning beats
random*, which is the claim. (If the owner judges even the mule route too close to
recitation, the honest fallback is that no clean LLM venue exists on either fraud
dataset available, and the oracle result stands alone.)

## Stage 1 — free precondition (no holdout, spends nothing)

This is a **re-measurement of an already-measured family under one changed
condition** — the raised screen. Feasibility measured the best reachable mule
feature at **+0.00216 = 56 % of the band** with the 50k screen; Stage 1 asks
whether the fixed screen moves the family *over* the band. That 56 % is the number
to beat; if the screen fix does not lift it above 100 %, the contrast has no room.
Hand-build the canonical destination aggregations — e.g. `cmax_by(newbalanceOrig,
nameDest)`, `delta_prev_by(oldbalanceOrg, nameDest)`, `cum_count_by(nameDest)` —
score them `--no-holdout` on `paysim-core` with the raised screen, on **≥ 2
throwaway seeds** (e.g. 93, 94 — not 90/91, which the item-11 band probe used).

- **PASS (proceed to Stage 2):** the best mule feature clears the per-run band on
  ≥ 2 of the throwaway seeds — i.e. the screen fix lifted the family from 56 % to
  over 100 % of band. The signal is now reachable-and-real, so a
  specification-quality contrast is meaningful.
- **FAIL (stop; do not run Stage 2):** it stays sub-band even with the fixed
  screen. Then PaySim has no venue where the LLM's edge could show — its strong
  signal is too easy once reachable, its hard signal too weak even re-screened —
  and that is the recorded answer, at no holdout cost. (Same free-gate structure
  as the keys-out-of-base test, which failed its Stage 1.)

## Stage 2 — the contrast (holdout, ONLY if Stage 1 passes)

- **Arms:** `control` (random `TemplatePlanner`, `exclude_ops=WITHHELD_OPS`,
  `causal_only=True`) vs `llm` (agentic `LLMPlanner` via `AgentBridgeClient`, cold
  sub-agent fulfilment, orchestrator blinded) — the exact item-10 wiring, reused
  from `experiments/llm_arm.py` so the arm cannot drift. **Per-arm memory stores**
  (`_accepted_exprs(..., arm=…)`, the arm-isolation fix) — the confound that
  retracted the v1 domain arm must not recur.
- **Config:** `paysim`, 1.06M rows, `--ops causal --purge-seconds 3600`, raised
  screen (Stage 1's value), item-10 budget (**iterations 2, proposals 20,
  evaluations 40**). Control-first writes the store but ignores it (its documented
  asymmetry), so the LLM arm's handicap is at most conservative.
- **Seeds:** PaySim holdout seeds **0–4 are spent** (discovery study), so fresh
  **500–509** (n = 10). The runner must confirm no PaySim run used 500+ before
  scoring. One holdout per seed via `take_holdout_for(("base","control","llm"))`;
  `take_holdout` guards only within a process, so the fresh-seed choice is the
  real protection.
- **Primary endpoint:** paired holdout AUC gain `llm − control` across the 10
  seeds — mean, se, paired t, sign count.
- **Secondary (reported, not decisive):** for each arm that accepts a `nameDest`
  aggregation, **which form** (the exact op and numeric argument) and **its
  holdout delta** — not merely whether an arm reached the family (both may), but
  whether the LLM reached a *sharper* member than random's best. This is the
  direct check of the specification-quality claim: the edge, if any, is a
  better-specified mule feature at equal budget, not exclusive access to the
  family.
- **Verdict / losing condition, fixed now:** `llm` WINS at paired **t > 2, mean >
  0**; `control` WINS at **t < −2**; otherwise **UNRESOLVED at n = 10** — an
  honest outcome given PaySim's weak reachable signal, not a failure. n = 10 is
  chosen because the mule effect is weak and its size is unknown; power is not
  guaranteed and the UNRESOLVED branch is expected to be live.

## One shot

No re-run at more seeds, a different base, a different screen, or a different
budget if a stage disappoints. Stage 1 gates Stage 2; the two stages are one
pre-registration. A crash is *resumed* on the same seeds (cached agent responses,
completed seeds skipped), which changes no seed's result.

## What a result does and does not claim

- **DOES test:** whether agentic LLM planning beats random type-correct sampling
  at equal budget on a second, interpretable fraud dataset, by proposing a
  *better-specified* member of a real-but-hard signal family via general domain
  reasoning — the first transfer test of the item-10 edge beyond the oracle.
- **Does NOT claim:** deployment value (this venue is chosen to isolate the
  contrast, not to describe a shipped model); generalisation beyond the oracle and
  PaySim; or anything at all if Stage 1 fails. A positive result is "domain-aware
  proposal reaches a sharper mule feature than random at equal budget" — both arms
  reach the family; the edge, if any, is specification quality — nothing wider.

## To build before running (owner approves first)

A `experiments/paysim_llm_arm.py` runner mirroring `domain_arm.py`: the PaySim
loader, `paysim-core` base, the raised screen, `control` and `llm` arms through
`_accepted_exprs(..., arm=…)`, Stage-1 `--band-only` and Stage-2 scored modes, and
a regression test that the two arms get isolated stores. No new op or DSL change
is needed — the mule aggregation is expressible in the causal op set today.
