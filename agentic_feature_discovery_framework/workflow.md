# Workflow

One vocabulary, used everywhere.

The previous version of this repository described the loop twice and
inconsistently: `workflow.md` said *Observe → Hypothesize → Generate → Validate
→ Evaluate → Reflect → Learn*, while `architecture.md` said *Schema → Planner →
Generator → Validator → Evaluator → Critic → Memory*. Those are two names for
each step and they do not map one-to-one, so neither could be used to reason
about the code. The list below is now the only description; component names are
the module paths that implement each stage.

| # | Stage | Implemented by | Produces | Fails how |
|---|-------|----------------|----------|-----------|
| 1 | **Observe** | `afd/data/schema.py` | `DatasetSpec` | — |
| 2 | **Propose** | `afd/agents/planner.py` | `FeatureCandidate[]` | — |
| 3 | **Screen** | `afd/validate/static.py` | AST-checked candidates | `PARSE_ERROR`, `DISALLOWED_SYNTAX`, `UNKNOWN_COLUMN`, `TARGET_REFERENCE` |
| 4 | **Execute** | `afd/validate/dynamic.py` | a materialised column | `RUNTIME_ERROR`, `TIMEOUT`, `CONSTANT`, `ALL_NULL`, `DUPLICATE_*` |
| 5 | **Guard** | `afd/validate/leakage.py` | leakage verdict | `TARGET_LEAKAGE`, `TEMPORAL_LEAKAGE` |
| 6 | **Measure** | `afd/evaluation/harness.py` | `EvalResult` + `Verdict` | `NO_LIFT` |
| 7 | **Reflect** | `afd/agents/critic.py` | `Critique` (bias, not features) | — |
| 8 | **Remember** | `afd/memory/` | dedup index + planner digest | — |

Stages 2–8 repeat until a budget axis in `Budget` is exhausted. Stage 1 runs
once. The held-out period is scored exactly once, after the loop ends.

```
                  ┌──────────────────────────────────────────┐
                  │                                          │
   Observe ──▶ Propose ──▶ Screen ──▶ Execute ──▶ Guard ──▶ Measure
                  ▲                                          │
                  │                                          ▼
               Remember ◀────────── Reflect ◀────────────────┘
                                                             │
                                        (loop ends) ─────────┴──▶ Holdout ×1
```

## Why the stages are split this way

**Screen before Execute, Execute before Measure.** The three stages cost
roughly microseconds, milliseconds, and tens of seconds respectively. Ordering
them by cost means the expensive stage only ever sees candidates that have
already survived the cheap ones. A loop that sends everything straight to the
model fit spends its whole budget discovering syntax errors.

**Guard is separate from Screen.** Static checks catch a candidate that
*mentions* the target. Only execution and measurement catch a candidate that
*reconstructs* it. Both failures are called leakage but they are found at
different stages, so they are detected in different places.

**Reflect emits bias, not features.** The critic is not allowed to propose
candidates. If it could, two components would spend the same budget and
neither would own it. It returns `Critique` — which operations to favour, which
accepted features look worth refining, and whether the loop has stalled — and
the orchestrator decides what to do with that.

**Remember is what makes it a loop rather than a batch.** Without
canonicalised dedup, stage 2 re-proposes what stage 6 already rejected, and the
evaluation budget drains into rediscovery. Dedup is keyed on the canonical form
(`afd/dsl.py:canonicalize`), so `a+b`, `b + a` and `add(a,b)` are one record.

## The measurement rule

A feature is accepted only if its mean delta exceeds the **measured noise
band** and its signal-to-noise ratio exceeds 2. The noise band is not a
constant: it is obtained by scoring deliberately worthless features
(`EvalHarness.calibrate_noise`) on the same folds and seeds, and taking a high
quantile of the absolute deltas observed.

This matters more than any other decision in the loop. On IEEE-CIS with a 3.5%
positive rate, reseeding LightGBM moves validation AUC by roughly the same
amount as a mediocre feature does. A loop that compares a single delta against
a fixed threshold like `+0.001` will accept noise, then refine that noise into
a family of correlated noise, and report a result that does not survive
contact with the held-out period.

## The honesty constraint

The loop optimises against validation folds and therefore overfits them by
construction — that is what a search loop does. The only number that means
anything is measured on the holdout period, which `TemporalProtocol` refuses to
serve more than once per run. Any figure quoted from the loop's own validation
scores is an upper bound on performance, not an estimate of it.
