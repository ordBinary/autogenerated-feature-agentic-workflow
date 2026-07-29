# Design, Results and Open Problems

One document. It replaces `workflow.md`, `architecture.md`, `RESULTS.md` and
`REVIEW.md`, which said overlapping things at four times this length.

---

# Part 1 — The workflow

Eight stages. Stages 2–8 repeat until a budget axis runs out. Stage 1 runs once.

| # | Stage | Code | Fails with |
|---|-------|------|-----------|
| 1 | Observe | `data/schema.py` | — |
| 2 | Propose | `agents/planner.py` | — |
| 3 | Screen | `validate/static.py` | `PARSE_ERROR`, `DISALLOWED_SYNTAX`, `UNKNOWN_COLUMN`, `TARGET_REFERENCE` |
| 4 | Execute | `validate/dynamic.py` | `RUNTIME_ERROR`, `TIMEOUT`, `CONSTANT`, `ALL_NULL`, `DUPLICATE_*` |
| 5 | Guard | `validate/leakage.py` | `TARGET_LEAKAGE`, `TEMPORAL_LEAKAGE` |
| 6 | Measure | `evaluation/harness.py` | `NO_LIFT` |
| 7 | Reflect | `agents/critic.py` | — |
| 8 | Remember | `memory/` | — |

```
   Observe ──▶ Propose ──▶ Screen ──▶ Execute ──▶ Guard ──▶ Measure
                  ▲                                          │
               Remember ◀────────── Reflect ◀────────────────┘
                                                             │
                                        (budget spent) ──────┴──▶ Holdout ×1
```

Stages 3, 4 and 6 cost microseconds, milliseconds and tens of seconds. The
order is by cost, so the expensive stage only sees candidates that survived the
cheap ones.

Three boundaries that are not obvious:

- **Guard is separate from Screen.** Static checks catch a candidate that
  *mentions* the target. Only execution catches one that *reconstructs* it.
- **Reflect emits bias, not features.** The critic cannot propose. If it could,
  two components would spend the same budget and neither would own it.
- **Remember is what makes it a loop.** Without canonical dedup, stage 2
  re-proposes what stage 6 already rejected.

---

# Part 2 — The four decisions

**1. Features are restricted expressions, not code.** `dsl.py` holds 30 typed
ops. The validator checks against that registry, the compiler executes from it,
the planner samples from it — one source of truth. This buys static rejection,
canonical dedup (`a+b`, `b + a`, `add(a,b)` are one record), and a safety
boundary by construction.

No op takes the target, so **target encoding cannot be expressed**. The most
common way these loops fool themselves is unavailable, not merely discouraged.

**2. Acceptance is measured against noise.** Before proposing anything, the
harness scores deliberately worthless features — shuffled columns, Gaussian
columns, group means over shuffled keys — on the same folds and seeds, and
takes a high quantile of |delta| as the `noise_band`. A candidate must clear
that band *and* reach snr > 2.

On IEEE-CIS at 3.5% positive rate, reseeding LightGBM moves AUC about as much
as a mediocre feature does. A fixed `+0.001` bar accepts noise, refines it into
correlated noise, and reports a number the holdout will not support.

**3. The holdout is enforced in code.** `TemporalProtocol` counts uses and
raises on the second. Validation scores are selection statistics, not results.

**4. There is a control arm.** `TemplatePlanner` samples type-correct
expressions with no LLM. The only claim this framework can support is *"LLM
planning beats random sampling at equal evaluation budget"*, and that is
unfalsifiable without a baseline. Op sampling uses `1/sqrt(cost)`, not
`1/cost`, because the stronger weighting starved the grouped-aggregation family
the best hand-built IEEE features belong to.

**Budget** has four axes: iterations, evaluations, seconds, patience. Model
fits are the scarce resource, not tokens.

---

# Part 3 — Results

Runs of 2026-07-29. Configuration is in `runs/<run_id>/manifest.json`.

## Is the scorer trustworthy? Yes.

Scoring features already known to work on IEEE-CIS, bypassing the planner.
120k rows, 3 folds × 3 seeds, after the seed fix below. `noise_band` 0.00122,
baseline AUC 0.869.

| delta | std | snr | verdict | expression |
|---:|---:|---:|:---|---|
| +0.00755 | 0.00334 | 6.8 | **STRONG** | `nunique_by(TransactionAmt, card1)` |
| +0.00561 | 0.00327 | 5.2 | **STRONG** | `mean_by(TransactionAmt, card1)` |
| +0.00388 | 0.00319 | 3.6 | **STRONG** | `count_by(card1)` |
| −0.00113 | | | neutral | `ratio_to_mean_by(TransactionAmt, card1)` |
| −0.00402 | | | **harmful** | `time_since_prev_by(TransactionDT, card1)` |

It finds the card-aggregate family, rates nulls NEUTRAL, and is willing to call
a plausible feature HARMFUL.

## Does the loop discover features? Not yet demonstrated.

**Synthetic oracle** (120k rows, 4 planted features): `noise_band` 0.00130, 7
accepted. Automated recovery said precision 0.29 / recall 0.50, but that metric
under-credits: the loop accepted `abs(ratio_to_mean_by(TransactionAmt, card_id))`,
which *is* the planted `ratio_to_mean_by(...)` since the ratio is non-negative.
Counting signal families, it recovered roughly **3 of 4**.

**Real IEEE-CIS**: run 1 (24 evaluations) accepted nothing. Run 2 (48
evaluations) accepted one feature, `sub(log1p(V140), V83)`, validation +0.00371,
holdout +0.00277.

> That acceptance does not survive scrutiny. With the corrected variance
> estimator its true snr is **1.94 — below the 2.0 bar it was accepted under**.
> It is a probable false accept. The holdout delta was measured under the same
> broken configuration and carries no valid error bar.

So: the apparatus works, the control arm has not yet made a defensible
discovery on real data, and Part 3 must be re-run before anything is claimed.

## The bug that mattered

`feature_fraction=1.0` + `bagging_fraction=1.0` + `deterministic=True` made
LightGBM a pure function of its input. Every seed returned a **bit-identical**
fit. `n_seeds=3` produced three copies of each measurement; duplicates add zero
variance while counting toward *n*, inflating snr by **2×**.

The fix needed care. Disabling both fractions was deliberate and is **correct
for `feature_fraction`**: appending an inert column perturbs which columns each
tree draws, so a worthless feature moves the metric. It is **not** correct for
`bagging_fraction` — which rows are drawn does not depend on column count, so
row subsampling restores seed variation with pairing intact.

After the fix: 9 distinct baseline AUCs, seed spread up to 0.0079 — larger than
most real feature effects.

Seven defects total were found by *running* the system, not reading it: budget
off-by-one, planner dedup comparing strings to hashes, memory persisting across
runs, a 50k column checked against a 120k frame, duplicate check never seeing
accepted columns, the recovery metric, and the seed collapse.

---

# Part 4 — Open problems

Ordered by what should be fixed first. Items marked **[review]** come from an
independent review agent.

## Blocking

1. **Re-run Parts 3 under the corrected seed config.** Everything is
   downstream of trustworthy uncertainty.
2. **[review] The holdout inherits full-data aggregation leakage.**
   `score_holdout` materialises grouped features over the entire frame,
   holdout rows included. The framework has a detector for this
   (`leakage.py`) and never applies it to the holdout — the one number that
   is supposed to be honest.

## High

3. **[review] The report drops the leakage warning.** `RunReport.to_dict()`
   discards `future_information`, which the docs say must travel with any
   quoted number.
4. **[review] Screening runs on 50k rows, evaluation on 150k.** A group key
   that looks near-unique in a 50k slice is not near-unique in 150k. This is a
   testable cause of the 13 `CONSTANT` rejections and the zero-acceptance run.
5. **Fix the recovery metric.** Compare materialised columns by rank
   correlation, not canonical strings. **[review]** warns this needs bipartite
   matching, since planted features correlate with each other.

## Medium

6. **[review] The noise band is a quantile of 8 points with no uncertainty of
   its own.** The accept/reject bar is itself noisy.
7. **Control-arm coverage.** The sampler wastes budget on near-unique group
   keys. A cardinality-aware prior over group keys is domain-free and
   available to both arms, so it is a fair improvement.
8. **[review] DSL gaps** beyond the one Part 2 names: no rolling windows, no
   string operations, no quantile binning.

## The actual experiment

9. **Run the LLM arm** against the control arm at equal evaluation budget, 5
   seeds each. Everything so far is apparatus, not experiment.
10. **Integrate external baselines** — OpenFE, AutoFeat, featuretools/DFS,
    CAAFE, LLM-FE. Without them this is internally valid but not comparable to
    published work.

## Known threats to validity

- Grouped aggregations use the full frame, including future rows. Conventional
  on IEEE-CIS, optimistic versus deployment. `cum_count_by` is the causal
  alternative.
- IEEE-CIS is a famous public competition, so an LLM planner may recite
  published solutions rather than reason from the schema. The synthetic oracle
  is uncontaminated and is the cleaner comparison.
- One dataset. The framework is dataset-agnostic; the result is not.
