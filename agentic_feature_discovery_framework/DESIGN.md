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

**1. Features are restricted expressions, not code.** `dsl.py` holds 36 typed
ops. The validator checks against that registry, the compiler executes from it,
the planner samples from it — one source of truth. This buys static rejection,
canonical dedup (`a+b`, `b + a`, `add(a,b)` are one record), and a safety
boundary by construction.

No op takes the target, so **target encoding cannot be expressed**. The most
common way these loops fool themselves is unavailable, not merely discouraged.

Each op carries a `causal` flag. 26 of the 36 are causal: their value for a row
depends only on rows at or before it. The other 10 are the whole-frame grouped
aggregates (`mean_by`, `count_by`, `std_by`, …), which cannot be computed at
prediction time because a live system does not know a card's future.

Every whole-frame aggregate has a causal twin — `cmean_by`, `cstd_by`,
`cmax_by`, `cmin_by`, `cratio_to_mean_by`, `czscore_by` — computed as an
expanding statistic over the key's *earlier* rows. `--ops causal` restricts the
planner to the deployable subset. The first row of each key is null by
construction; filling it with a group statistic would put the leak straight
back.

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

## Does the loop discover features? Yes.

Both runs below use the corrected seed configuration. Per-seed baselines are
distinct, so the uncertainty estimates are valid.

| | Synthetic oracle | Real IEEE-CIS |
|---|---:|---:|
| Rows | 120,000 | 120,000 |
| Evaluations | 40 | 40 |
| `noise_band` | 0.00097 | 0.00122 |
| Features accepted | 8 | 8 |
| Validation delta (sum) | +0.06511 | +0.01659 |
| **Holdout delta** | **+0.04486** | **+0.00794** |
| Holdout AUC | 0.83677 → 0.88163 | 0.86855 → 0.87648 |

**The IEEE-CIS holdout gain is +0.0079 AUC on a time-disjoint period the loop
never touched**, from 8 features with snr between 2.1 and 4.2. Accepted:

```
+0.00297 snr 4.0  sub(log1p(V140), V83)
+0.00253 snr 4.2  mean_by(V140, id_38)
+0.00210 snr 2.1  mul(count_by(combine(R_emaildomain, id_38)), V51)
+0.00196 snr 2.5  mul(count_by(combine(card3, id_38)), V51)
+0.00186 snr 3.0  mul(V162, V316)
+0.00184 snr 2.1  add(std_by(V83, id_38), round_to(time_since_prev_by(TransactionDT, M4), 50))
+0.00168 snr 2.7  mul(V140, V316)
+0.00164 snr 2.5  add(V226, V274)
```

Validation overstates the holdout by roughly 2× in both runs (+0.0166 → +0.0079;
+0.0651 → +0.0449). That gap is the selection effect, and it is the reason
validation numbers are never quoted as results.

**Causality of the IEEE holdout**: 4 of the 8 features are causal
(`max_frac_changed` 0.0); 4 carry a warning, from 9.5% up to 100% of rows
changing under time truncation. So part of +0.0079 comes from features that saw
the holdout period.

## What a deployable model actually gets

The run above uses whole-frame aggregation, the convention in published
IEEE-CIS work. No live system can do that: it does not know a card's future.
Repeating the run with `--ops causal`, which restricts the planner to
operations computable at prediction time, isolates how much of the gain ships.

| | `--ops all` | `--ops causal` |
|---|---:|---:|
| Features accepted | 8 | 6 |
| Validation delta | +0.01659 | +0.01416 |
| **Holdout delta** | **+0.00794** | **+0.00568** |
| Contaminated features | 4 of 8 | **0 of 6** |
| Wall clock | 546 s | 876 s |

**+0.00568 AUC is the deployable number.** It is 72% of the conventional
figure, and every feature behind it passes the causality audit. The missing
28% is not a modelling gain; it is the estimator being better than any
production system could have been, because it saw the future.

The causal features the loop found:

```
+0.00275 snr 8.2  mul(V83, round_to(cratio_to_mean_by(V140, M7), 50))
+0.00268 snr 3.1  mul(V83, round_to(cratio_to_mean_by(V140, id_03), 50))
+0.00264 snr 3.4  add(log1p(V140), V83)
+0.00230 snr 4.8  mul(V83, round_to(cratio_to_mean_by(V140, id_18), 50))
+0.00201 snr 2.6  mul(V281, round_to(cratio_to_mean_by(V140, M7), 50))
+0.00178 snr 2.0  add(log1p(V140), V296)
```

Four of six use `cratio_to_mean_by` — the deployable form of "this transaction
is unusual for this entity". That is the mechanism fraud teams actually build
by hand, found here without being told about it.

Causal runs are slower (876 s vs 546 s): expanding window statistics cost more
than a single grouped aggregate.

**Recovery on the oracle** reported precision 0.12 / recall 0.25, which
under-credits again: the loop accepted `mean_by(TransactionAmt, card_id)`
(+0.0349), the same card-aggregate mechanism as the planted
`ratio_to_mean_by(...)`. The string-matching metric remains broken — see Part 4
item 6. The +0.0449 holdout gain is the better evidence that real signal was
found.

## Can precision at review capacity drive the accept gate? No.

Negative result. The change was pre-registered in
`experiments/gate_metric_check.py` before the numbers were seen: replace AUC
with precision@1pct as the gate; **fails if the precision noise band does not
separate the planted features from the null columns**.

Synthetic oracle, 120k rows, 3 folds × 3 seeds, one set of 117 fits read on
every metric. Planted features accepted, out of four:

| Gate metric | Noise band | Planted accepted | snr of `ratio_to_mean_by` |
|---|---:|---:|---:|
| auc | 0.00097 | **4 / 4** | 15.65 |
| precision@0.5pct | 0.02144 | 0 / 4 | 1.55 |
| precision@1pct | 0.01264 | 3 / 4 | 3.12 |
| precision@2pct | 0.00689 | 2 / 4 | 3.48 |

The last column follows one feature across metrics rather than the strongest in
each, so the comparison is paired.

Two things are going on, and only one of them is a defect.

**The noise floor rises far faster than the signal.** Precision at a fixed k is
step-valued: at 120k rows and k=1%, one row moving across the cut changes it by
1/1200. Null columns move precision@1pct by up to 0.021 — more than any planted
feature moves it. The same fits give `ratio_to_mean_by(TransactionAmt,
card_id)` an snr of 15.65 on AUC and 3.12 on precision@1pct. At equal
evaluation budget the precision gate has far less power to tell signal from
reseeding, and model fits are the scarce resource. That is the defect.

**`count_by(combine(card_id, addr_id))` is unresolvable, not disproved.** It
gains +0.00278 AUC at snr 4.64, and on precision it is +0.00046 at snr 0.09
(1pct), +0.00185 at snr 0.58 (2pct), −0.01204 at snr 1.34 (0.5pct). Against a
band of 0.0126 the 1pct effect is 27× smaller than the bar. It is tempting to
read this as "helps the ranking, not the queue" — the effect the metric change
was meant to expose — but nothing here supports that reading. The measurement
cannot resolve the feature at any capacity, and a measurement that cannot
resolve an effect is not evidence about where the effect lives. The band being
wider than the effects it judges disqualifies this inference exactly as it
disqualifies the gate.

So the question the metric change was built to answer — *does AUC give credit
for ranking no one acts on?* — is still open. The apparatus to ask it now
exists; the apparatus is not yet precise enough to answer it.

**Decision: the gate stays on AUC.** Precision at 0.5/1/2% is measured on every
fit and reported next to it, so a run can be read either way without being run
again. `--metric precision` exists and works; it is not the default, and no
result should be quoted from it until item 12 below is done.

One artefact worth naming so it is not mistaken for a finding: one null column
sits above the band in *every* metric, AUC included. With 8 null points the
0.95 quantile interpolates just below the maximum by construction. It does not
discriminate between metrics and is the subject of item 7.

### Earlier result, now superseded

An earlier IEEE run accepted one feature at a reported snr of 3.89. Under the
corrected estimator its true snr was 1.94, below the 2.0 bar. It was a false
accept caused by the bug below. The run above replaces it.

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

## Done

1. ~~Re-run Part 3 under the corrected seed config.~~ Done; Part 3 above.
2. ~~The holdout inherits full-data aggregation leakage silently.~~ Partly
   done. `score_holdout` now runs `future_information_test` per feature and
   reports severity with the number, so contamination is visible and
   quantified. It is **not** removed: the features are still materialised over
   the full frame. Removing it needs causal forms of the grouped operations,
   which is item 6 below — the same work.
3. ~~The report drops the leakage warning.~~ Done; it travels inside
   `holdout.causality`.
4. ~~Causal forms of the grouped operations.~~ Done. Six new ops (`cmean_by`,
   `cstd_by`, `cmax_by`, `cmin_by`, `cratio_to_mean_by`, `czscore_by`) compute
   expanding statistics over a key's earlier rows. `--ops causal` restricts the
   planner to the deployable subset, and under it contamination is zero rather
   than merely visible. This also closes "past-only aggregation by default" for
   fraud — one change, both problems.

## High

5. **[review] Screening runs on 50k rows, evaluation on 150k.** A group key
   that looks near-unique in a 50k slice is not near-unique in 150k. This is a
   testable cause of the 13 `CONSTANT` rejections and the zero-acceptance run.
6. **Fix the recovery metric.** Compare materialised columns by rank
   correlation, not canonical strings. **[review]** warns this needs bipartite
   matching, since planted features correlate with each other.

## Medium

7. **[review] The noise band is a quantile of 8 points with no uncertainty of
   its own.** The accept/reject bar is itself noisy. The precision result above
   makes this concrete: with 8 points the 0.95 quantile always lands just below
   the largest null, so exactly one null column is above the band by
   construction, whatever the metric.
12. **Make precision at capacity usable as a gate.** It is measured but cannot
    decide, because its noise band is wider than the effects it judges (see
    Part 3). Three candidate fixes, none tried: average precision over a range
    of capacities so single rows crossing the cut matter less; raise n_seeds
    for the precision reading only, since scoring is free once the fit exists;
    or score the queue with an expected-cost function rather than a hard cut.
    Do not tune the capacity until one of these passes the oracle — picking the
    k that makes the gate look good is the outer-loop version of the selection
    effect this framework exists to prevent.
8. **Control-arm coverage.** The sampler wastes budget on near-unique group
   keys. A cardinality-aware prior over group keys is domain-free and
   available to both arms, so it is a fair improvement.
9. **[review] DSL gaps** beyond the one Part 2 names: no rolling windows, no
   string operations, no quantile binning.

## The actual experiment

10. **Run the LLM arm** against the control arm at equal evaluation budget, 5
    seeds each. The apparatus is now trustworthy enough for this to mean
    something.
11. **Integrate external baselines** — OpenFE, AutoFeat, featuretools/DFS,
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
