# Pre-registration v2: domain vs generic prompt, with INDEPENDENT arms

**Status: pre-registration, committed before any v2 number exists.** This
supersedes `domain_arm_prereg.md` for the corrected run. The v1 run was retracted
(DESIGN.md item 9 "RESULT … RETRACTED", DECISIONS.md 2026-08-17): the two arms
shared one `MemoryStore`, so the arm that ran second was forbidden from
re-proposing the first arm's accepts. `_accepted_exprs` is now fixed to give each
arm its own store (`mem_{seed}_{arm}`, `tests/test_arm_isolation.py`). This
re-runs the same comparison with that fix.

## What changed from v1, and nothing else

- **Store isolation** (the fix). Each arm now gets an independent memory store, so
  neither arm's "do NOT propose again" list contains the other's accepts.
- **Fresh seeds 312–323** (n = 12). Seeds 300–311 spent their holdout on the
  retracted run; reusing them is the exact failure `take_holdout` stops. Run with
  `--seed-base 312 --out experiments/domain_arm_v2.json`.

Everything else is identical to v1: oracle, item-10 budget (iterations 2,
proposals 20, evaluations 40), generic (`domain_guidance=""`, byte-identical to
item 10's arm) vs domain (`domain_guidance_v1.txt`, the cold-authored text), one
holdout per seed via `take_holdout_for(("base", "generic", "domain"))`, same
agent-bridge blinding.

## The endpoint stays TWO-SIDED, and here is the honesty note

I have now seen the v1 (confounded) numbers: domain scored lower there. But the
confound explains that direction, so the **true unconfounded direction is
unknown** — the corrected run could land either way, including the "domain helps"
H1 the v1 pre-reg predicted or a null. The endpoint and losing condition are
therefore deliberately **direction-neutral**, chosen so that having seen v1
cannot bias the call:

- **Primary:** paired holdout AUC gain `domain − generic` across the 12 seeds;
  report mean, se, paired t, sign count.
- **`domain` WINS** only at paired **t > 2, mean > 0**; **`generic` WINS** only at
  **t < −2**; otherwise **UNRESOLVED at n = 12** — the honest and, given both arms
  are now the strong LLM planner, the *expected* outcome, and not a failure.
- **Secondary, reported not decisive:** planted-signal recovery per arm (the axis
  the v1 confound distorted most — watch whether the two recoveries are now close,
  which is the direct check that the fix worked).

## One shot

No re-run with more seeds, a different budget, or a different prompt because this
one disappointed. If the run crashes mid-way it is *resumed* on the same seeds
(the runner skips completed seeds and reuses cached agent responses) — that is
resumption, not a re-run, and it changes no seed's result.

## What a result does and does not claim

Oracle only, exactly as v1: the guidance text names PaySim mechanisms so PaySim is
disqualified, and IEEE is training-contaminated. A v2 result speaks only to
whether general fraud guidance helps or hurts the planner on a fraud-shaped oracle
its author never saw — now measured on genuinely independent arms.
