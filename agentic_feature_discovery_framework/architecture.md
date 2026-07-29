# Architecture

See `workflow.md` for the stage vocabulary; this document covers how the code
is arranged and why the boundaries fall where they do.

```
afd/
  contracts.py        shared dataclasses -- the only vocabulary agents exchange
  dsl.py              the feature expression language, compiler, canonicaliser
  data/
    schema.py         DatasetSpec inference (target-blind by construction)
    ieee.py           real IEEE-CIS loader, time-sorted, time-contiguous sampling
    synthetic.py      planted-signal oracle: a dataset whose answer is known
  validate/
    static.py         AST allowlist, type check, target-reference check
    dynamic.py        sandboxed execution with timeout; stats; duplicate check
    leakage.py        target-leakage and temporal-leakage detection
  evaluation/
    protocol.py       purged forward-chaining folds; single-use holdout
    harness.py        paired scoring, multi-seed, noise calibration
  memory/
    store.py          append-only JSONL, canonical dedup index
    summarize.py      bounded planner digest, diversity/collapse metrics
  agents/
    planner.py        TemplatePlanner (control arm) and LLMPlanner
    critic.py         rule-based critic; emits bias, never candidates
  orchestrator.py     the loop; the only component that spends budget
```

## Three decisions that shape everything else

### 1. A feature is a restricted expression, not code

The alternative — an LLM emits pandas code and the framework `exec`s it — is
more expressive and worse in three specific ways. It cannot be statically
checked, so a bad feature costs a model fit to discover. It cannot be
canonicalised, so memory cannot tell that two spellings are one feature and the
loop rediscovers its own work. And it has no safety boundary beyond a blocklist.

The language lives in `dsl.py` as a registry of ~30 typed operations. Three
consumers read that one registry: the validator checks against it, the compiler
executes from it, the planner samples from it. Adding an operation is a
one-entry change, and the three components cannot drift apart because there is
only one place to change.

A deliberate consequence: **the language cannot express target encoding.** No
operation takes the target as an argument. The single most common way an
automated feature loop fools itself is therefore unavailable by construction
rather than forbidden by a rule someone has to remember to enforce.

### 2. The evaluator owns the notion of "real"

`EvalHarness` does not report a number, it reports a number with its
uncertainty and a verdict that accounts for measured noise. Pairing is strict:
for a given (fold, seed) the baseline and the with-feature model use identical
seeds, identical row order and identical fold indices, so the delta measures
the feature rather than the reseeding.

The baseline is fitted once and cached. Beyond the compute saving, this removes
a subtle failure: a baseline refitted per candidate drifts, and the drift is
indistinguishable from feature effect.

### 3. Memory is a dedup index first, an inspiration source second

Three properties, each fixing a specific defect in the previous design:

- **Canonical dedup**, so the loop does not re-evaluate what it has tried.
- **Failures stored with tracebacks and reasons**, not names. A rejection log
  of bare identifiers teaches the planner nothing; the reason a candidate died
  is the highest-density signal the loop produces.
- **Summarisation that resists mode collapse.** Feeding accepted features
  straight back to the planner produces variants of the same winning family,
  which looks like progress and is not. `summarize.py` reports concentration
  metrics and surfaces under-explored operations, and the critic converts
  that into explicit exploration bias.

## The control arm

`TemplatePlanner` samples type-correct expressions from the registry with no
language model and no domain knowledge. It exists so the framework can support
its only defensible research claim: *LLM planning beats random type-correct
sampling under an equal evaluation budget.*

This comparison is easy to omit and usually is. It matters because IEEE-CIS is
generous — evaluate two hundred random group-aggregations and some will clear
the noise band. Without the control arm, a loop's apparent success cannot be
distinguished from the dataset's tolerance for arbitrary features.

The control arm is also tuned to be a *fair* opponent: operation sampling is
weighted by `1/sqrt(cost)` rather than `1/cost`, because the stronger weighting
starved the grouped-aggregation family that the best hand-built IEEE-CIS
features belong to. Crippling the baseline is the quietest way to manufacture a
positive result.

## Where the budget is spent

`RunState.budget_exhausted()` checks seven axes: iterations, candidates,
evaluations, wall-clock seconds, LLM calls, accepted features, and patience
(consecutive iterations without an acceptance). The orchestrator is the only
writer of these counters, so there is exactly one place where "how much have we
spent" can be answered.

Model fits are the scarce resource, not tokens. `estimate_cost()` lets the
orchestrator skip expensive candidates when the evaluation budget is nearly
gone.

## Extension points

- **LLM critic** — same `review()` signature as `RuleCritic`. It should judge
  mechanistic plausibility, receive hypotheses and deltas only, and never touch
  the data, so that it cannot become a second, unpaired evaluator.
- **Additional datasets** — implement a loader returning
  `(frame, DatasetSpec)`. Nothing downstream is IEEE-CIS specific.
- **Additional operations** — one entry in `dsl.OPS`.
