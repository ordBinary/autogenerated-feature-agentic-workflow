# Pre-registration: does fraud domain knowledge in the prompt beat a generic prompt?

**Status: pre-registration + runner READY, NOT executed.** Owner directed this
(2026-08-16) as the highest-value open thread. Built and committed before any
number so the design is fixed and, unlike item 10's own pre-reg, gets owner eyes
BEFORE the fits. Owner starts the run.

## The question

Item 10 established that the agentic LLM planner beats random sampling. It did so
with a DOMAIN-GENERIC prompt (`_PROMPT` named "fraud detection" but carried no
guidance on what features matter). The owner's standing direction is domain
knowledge in the prompt. So: **at equal budget, does an LLM planner given general
fraud domain guidance beat the same planner without it?**

- **arm `generic`**: `LLMPlanner(domain_guidance="")` — item 10's exact planner,
  byte-identical prompt (gated by `tests/test_domain_prompt.py`).
- **arm `domain`**: `LLMPlanner(domain_guidance=<domain_guidance_v1.txt>)` — the
  same planner with the domain block spliced in.

One change between arms (protocol rule 3): the domain block.

## Validity — and a reversal stated plainly

The prompt text is NOT written by this (contaminated) session. It is authored by
a cold sub-agent that made 0 tool uses and never saw `synthetic.py`
(`experiments/domain_guidance_v1.txt`, provenance header). So a principle that
aligns with the oracle's planted signals is **domain knowledge working, not
recitation** — the author could not have recited an answer it never saw. This is
the same blinding logic that made `AgentBridgeClient` valid.

**This reverses what was told to the owner an hour earlier** ("measure on real
data, not the oracle"). The reversal is deliberate and here is why: on review,
two bullets of the domain text name mechanisms specific to PaySim ("expected
versus observed balances" = its balance-error signal; fan-in/fan-out = its mule
signal). This session has now read both the text and the PaySim feasibility
finding, so it can no longer certify a PaySim study using this text is blind to
PaySim's answer. **PaySim is therefore disqualified as the referee; the oracle,
which no one authoring the text ever saw, is the valid venue.** IEEE is also out
— its solutions are public and in model training data, a separate contamination.

## Design, fixed here

- Oracle dataset, `make_synthetic`, **fresh seeds 300–311** (100–105 and 200–211
  already spent their holdout).
- Budget identical to item 10: iterations = 2, proposals = 20, evaluations = 40.
- Both arms run headless (`score_holdout=False`), accepted expressions collected,
  then base + both arms scored on ONE holdout per seed via
  `take_holdout_for(("base", "generic", "domain"))` / `confirm_arms`.
- Blinding inherited verbatim from `llm_arm.py`: prompts written mechanically,
  `AgentBridgeClient` blocks, a cold sub-agent fulfils each from the file alone,
  the orchestrator routes without reading prompts or responses.

## Endpoint and losing condition (pre-registered)

- **Primary:** paired holdout AUC gain `domain − generic` across the 12 seeds;
  report mean, se, paired t, sign count.
- **H1:** domain beats generic — paired t > 2, mean > 0.
- **LOSING CONDITION, fixed now:** paired |t| < 2 at n = 12 → **domain knowledge
  does not help at this budget**, recorded as such; the generic prompt stays. t <
  −2 → it actively hurts, reported in those words.
- **Secondary, reported not decisive:** planted-signal recovery per arm, and
  features accepted per arm.

## Power basis, disclosed

n = 12 mirrors the matched-k follow-up, which resolved a ~0.026 paired effect at
t = 3.88. The domain-vs-generic effect is expected smaller (both arms are already
the strong LLM planner), so n = 12 may return UNRESOLVED — that is an honest
outcome, not a failure, and is the reason the losing condition is |t| < 2 rather
than a claim of no effect. ONE SHOT: no re-run with more seeds or a different
prompt because this one disappointed.

## What a positive result does and does not claim

DOES: general fraud domain knowledge in the prompt lifts the LLM planner on a
fraud-shaped oracle the guidance author never saw. Does NOT: transfer to IEEE or
PaySim (both disqualified above for different reasons), nor name which bullet did
the work — that is a later ablation, itself needing fresh seeds.
