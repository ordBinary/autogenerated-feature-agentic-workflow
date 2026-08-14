# Pre-registration: item 10 follow-up — LLM per-feature quality at matched k, on the holdout

**Status: pre-registration only. No fit has been run. Written before any number
below exists.** The runner does not exist yet either; this document fixes the
design so the runner cannot be shaped to a result, and so the single-use holdout
is spent against a rule chosen in advance.

## The question, and why the existing answer is not enough

Item 10 found the agentic LLM arm beats the random control on the oracle:
paired +0.03962, t = 6.29, 6/6 (seeds 100–105). But CLAUDE.md and DESIGN.md
Part 3 both carry a caveat that **weakens the interpretation**: most of that
+0.040 is *feature count*, not per-feature quality. The LLM fills the budget
with gate-passing features while random sampling emits junk, and
`corr(k_control, ctrl_gain) = +0.89` versus `corr(k_llm, llm_gain) = −0.07`.

That caveat rests on a **matched-k analysis run on the validation folds and
truncated after the fact** — I flagged it myself as biased toward the LLM arm.
So the honest state is: the *total* LLM advantage is established; the
*per-feature* claim is not, and the evidence that exists is contaminated by
post-hoc truncation.

This experiment tests the per-feature claim cleanly.

**H1:** at equal accepted-feature count, the LLM arm's holdout gain still
exceeds the control's — per-feature quality, not just quantity.
**H0 (the losing condition, see below):** at equal k the two arms do not differ
resolvably; the item-10 advantage is quantity alone.

## Design, fixed here

- **Fresh seeds.** `SEED_BASE = 200`, `N_SEEDS = 12` → seeds 200–211. Seeds
  100–105's holdout is spent; reusing them with a new protocol object is the
  exact failure `take_holdout_for` was built to stop, and it is forbidden here.
- **Budget identical to item 10**, so this is comparable: `ITERATIONS = 2`,
  `PROPOSALS = 20`, `EVALUATIONS = 40`, oracle dataset, default gate.
- **Both arms run first with `score_holdout=False`**, exactly as item 10, so the
  discovery loop never touches the holdout. Accepted expressions are collected
  per arm in **acceptance order** (`orch.run().accepted` is append-ordered).
- **The matching rule, by construction, not post-hoc.** For each seed let
  `k = len(accepted_control)`. The LLM arm's matched set is
  **`accepted_llm[:k]` — the first k the LLM accepted, in acceptance order.**
  Not top-k by validation delta: ranking by validation delta is selection on the
  statistic the loop already optimised, and would re-introduce the bias this
  experiment exists to remove. If `k == 0` for a seed (control accepted
  nothing), that seed contributes control 0.0 and `llm_matched` = 0.0 by the
  same rule (empty set → no features → delta 0.0); it is kept, not dropped.
- **One holdout per seed, four arms declared up front:**
  `take_holdout_for(("base", "control", "llm_matched", "llm_full"))`.
  `llm_full` is the LLM's whole accepted set — carried so this run also re-reads
  the item-10-style total gain on fresh seeds, at no extra holdout cost, as a
  sanity anchor. `confirm_arms` refuses to report if the set changed.
- **Blinding is inherited verbatim from item 10's `llm_arm.py`** — the framework
  writes each prompt mechanically, `AgentBridgeClient` blocks, a cold subagent
  fulfils from the file alone, the orchestrator routes without reading prompts
  or responses. The fulfilment subagent gets Read+Write only and short
  `/tmp/llmio` paths (PROTOCOL Rules 8–9). The `.prompt`/`.response` files are
  the audit trail.

## Endpoint and losing condition

- **Primary endpoint:** the paired holdout delta `llm_matched − control` across
  the 12 seeds; report mean, se, paired t, and the sign count.
- **Losing condition, fixed now:** **paired |t| < 2.0** on `llm_matched −
  control` → the per-feature claim is *not established*; the recorded conclusion
  becomes "the item-10 advantage is quantity, per-feature quality unresolved at
  n = 12", and CLAUDE.md's caveat is upgraded from "flagged, biased evidence" to
  "measured, holdout-clean".
- **A positive result** (t ≥ 2, mean > 0) means per-feature quality is real and
  the caveat is *removed*, not just softened.
- Either way this is **one shot**. The holdout is read once. No re-run with a
  different seed range or rule; a different question needs a new
  pre-registration.

## Power basis, disclosed

n = 12 was **not** chosen blind. The dev-fold matched-k analysis I already saw
gave paired +0.02081 at t = 2.06 on n = 6, implying sd ≈ 0.0247. The holdout is
noisier than dev folds and matched-k is expected to *shrink* the effect (that is
the whole hypothesis), so n = 6 is too few; doubling to 12 resolves roughly a
half-size effect (~0.010) at t = 2, and is affordable (~2.5 min/run/arm ×
2 arms × 12 ≈ 1 hour of fits plus agent-bridge round-trips). Disclosing that the
+0.02081 informed this is required by the honesty norm; hiding it would be the
violation, not using it.

## What this does NOT claim

Oracle only. It says nothing about IEEE (training-data contamination) or a
deployment budget, exactly as item 10. And a null here does not retract item
10's *total* advantage — it localises that advantage to quantity.
