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

**+0.00568 AUC was the deployable number, quoted from one run.** Five seeds of
the same configuration (2026-08-06) put it in context:

| Metric | Mean | sd | min | max | Positive |
|---|---:|---:|---:|---:|:---:|
| holdout AUC delta | **+0.00451** | 0.00464 | +0.00058 | +0.01251 | **5 / 5** |
| precision@0.5pct | +0.01111 | 0.02088 | −0.01667 | +0.03056 | 3 / 5 |
| precision@1pct | +0.01361 | 0.02285 | −0.00694 | +0.04583 | 3 / 5 |
| precision@2pct | +0.00292 | 0.00523 | −0.00278 | +0.00764 | 3 / 5 |

Contaminated features: **0 of 30 accepted, in all five runs.**

Three separable claims, with different amounts of support.

**The deployable gain is real in direction.** Every one of five independent
runs improved the holdout, which is a sign test at p = 0.031 without assuming
anything about the distribution. The loop does find features that help a model
that cannot see the future.

**Its magnitude is not determined.** The sd equals the mean and the spread is
21×. `+0.00451 ± 0.00208` is the honest form. The previously quoted +0.00568
sits near the 80th percentile of this sample — inside the range, on the lucky
side of it, and never marked as a single draw.

**Zero contamination reproduces.** Five runs, thirty accepted features, no
feature failing the causality audit. `--ops causal` does what it claims, and
this is the strongest claim in the file because it is the one that replicated.

**Precision at capacity is unresolved on real data too.** It changes sign
across seeds at every capacity. That is the oracle result of Part 3 appearing
again on IEEE-CIS, and it is why the gate stays on AUC. The original question —
does AUC credit ranking no one acts on? — remains unanswered, and now it is
unanswered with real data as well as synthetic.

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

**Recovery on the oracle** reported precision 0.12 / recall 0.25. This was
written up as the metric under-crediting, on the grounds that the loop had
accepted `mean_by(TransactionAmt, card_id)` (+0.0349), "the same card-aggregate
mechanism" as the planted `ratio_to_mean_by(...)`.

**That was wrong, and it is corrected below.** Measured on the frame, those two
expressions rank the rows at **|rho| = 0.001**. They share a group key and
nothing else: `mean_by` is the card's typical spend level and is constant
within a card, `ratio_to_mean_by` is this charge's deviation from that level.
The 0.12 / 0.25 was about right. See "Was the recovery metric under-crediting?"
below. The +0.0449 holdout gain remains the better evidence that real signal
was found.

## Was the recovery metric under-crediting? No. It was fragile, not wrong.

Item 6 said the recovery metric was broken because it compared canonical
strings, so a planted mechanism found under a different expression scored as a
miss. The fix is built: `recovery_report` now materialises both sides and pairs
them by absolute Spearman rank correlation, one-to-one via
`scipy.optimize.linear_sum_assignment`. The assignment matters because three of
the four planted features are functions of `card_id` aggregates and correlate
with each other, so greedy matching would let one discovery claim two planted
features.

**The premise was half right.** The string metric is genuinely fragile:
`zscore_by(TransactionAmt, card_id)` ranks the rows at |rho| = 0.994 against
the planted `ratio_to_mean_by(TransactionAmt, card_id)` — the same discovery,
scored as a miss by string matching.

**But it was not costing anything on the actual runs.** Both modes were run
over four recorded oracle runs:

| Run | accepted | string P/R | value P/R |
|---|---:|---:|---:|
| `f00cd4a4` | 9 | 0.22 / 0.50 | 0.22 / 0.50 |
| `9c771b6b` | 9 | 0.11 / 0.25 | 0.11 / 0.25 |
| `bb01cce1` | 4 | 0.00 / 0.00 | 0.00 / 0.00 |
| `82bd85e5` | 7 | 0.29 / 0.50 | 0.29 / 0.50 |

Identical, on every run. Five planted features found either way. **No number
in this file changes.** The near-miss the fix is built for did not occur in any
recorded run.

**And the reason given for the item was itself false.** The claim was that
`mean_by(TransactionAmt, card_id)` is "the same card-aggregate mechanism" as
`ratio_to_mean_by(TransactionAmt, card_id)`. Measured: **|rho| = 0.001**. They
share a group key and nothing else. One is constant within a card; the other
varies within it, and that variation is the entire signal. The mechanism was
inferred from a shared substring and never checked.

That makes four wrong explanations in this file's history, not three, and this
one is the same failure as the other three: **a mechanism asserted from
something that looked like evidence, published before the measurement that
discriminates it.** Here the tell was easy to miss because the two expressions
really do share a group key, and the group key really is what drives run
outcomes (r = 0.91). The claim was adjacent to a true thing.

The fix is kept. It is correct, it is tested against both failure modes, and
it costs nothing at run time. But it fixed a metric that was reporting
accurately, so **item 6 is closed as a correctness improvement with no measured
effect** — not as the recovery of lost credit that it was written up to be.

The match threshold is a declared constant, `_MATCH_RHO = 0.9`.
`tests/test_recovery.py` pins the two anchors — an exact expression and a pure
noise column — across 0.8/0.9/0.95, so if the threshold ever starts deciding
those, it has become a tuned parameter and must be defended as one.

## Does screening on 50k rows throw away good features? Barely, and not usefully.

Item 5 said screening on 50k while evaluating on 120k should reject features
that a full-size screen would keep, because a group key that looks near-unique
in a slice is not near-unique in the whole frame. It called this "a testable
cause of the 13 `CONSTANT` rejections and the zero-acceptance run".

Tested directly, with no model fits: every expression rejected as `CONSTANT`
across 27 recorded oracle seeds, recomputed at 50k and at 120k on that seed's
own frame.

| Verdict at 50k | at 120k | count |
|---|---|---:|
| constant | constant | 401 |
| ok | ok | 45 |
| **constant** | **ok** | **7** |
| all_null | all_null | 2 |
| all_null | constant | 1 |
| ok | constant | 1 |

**7 of 457, or 1.53%.** The premise is true and the magnitude is negligible.
It cannot be the cause of a zero-acceptance run.

Two things make it less attractive still.

**What gets rescued is waste.** Six of the seven are near-unique composite
keys — `combine(combine3(card_id, dkey_0, dkey_0), dkey_1)` and relatives.
These are exactly the keys item 8 measured as budget waste: they group so
finely that at 50k almost every row is alone, and at 120k there are barely
enough repeats to clear a degeneracy check. Rescuing them puts model fits into
the worst-ranked part of the search space.

**Screening at 50k is not purely conservative.** One expression passes the 50k
screen and is degenerate at 120k, and one goes from all-null to constant. The
error runs both ways, so a full-size screen is not strictly a safety
improvement — it trades one small error for another.

**On IEEE-CIS the effect is bigger, the net is zero, and the mechanism is not
the one the item named.** 881 proposals sampled from the planner over 40 seeds,
same test, no fits:

| Verdict at 50k | at 120k | count |
|---|---|---:|
| ok | ok | 721 |
| constant | constant | 137 |
| all_null | all_null | 14 |
| **constant** | **ok** | **5** |
| **ok** | **constant** | **4** |

5 of 156 cut features (3.21%) would survive a full screen — and 4 features pass
the 50k screen and are degenerate at 120k, each one a wasted model fit. **Net
gain from a full-size screen: one candidate in 881.**

The rescued five are `round_to(V55, 10)`, `round_to(V64, 5)`,
`round_to(day_of(TransactionDT), 50)` and relatives. Not one is a group key.
They are constant in the leading 50k rows because IEEE's V-columns are
non-stationary and the screen slice is time-contiguous by construction — the
temporal ops require it. So on the dataset that matters, the item's stated
mechanism (near-unique group keys) is not what produces the discrepancy at all.
That mechanism is real only on the oracle, where the planner builds deep
composite keys the IEEE schema does not invite.

**Priced:** screening costs 10.7 s per run at 50k, measured over 4029 recorded
executions. At 120k it is about 2.4× the rows, so roughly +15 s on a 163 s run,
**+9%** wall-clock. Nine percent of every run, forever, to recover 1.5% of one
rejection category on the oracle (mostly keys the loop should not spend fits
on) and a net one candidate in 881 on IEEE.

**Decision: leave `execute_sample_rows` at 50k.** Item 5 is closed as measured
and not worth fixing, rather than as done. If the screen size is ever raised it
should be for a different reason, and this measurement should be redone,
because the numbers above are for the oracle and the ratio 50k/120k.

## How precise is the accept bar? Not very, and it admits 1 null in 7.

Item 7 said the noise band is a quantile of 8 points with no uncertainty of its
own. Measured against a 48-null pool on the oracle, bootstrapping groups of 8
from it (`experiments/noise_band_check.py`, 48 scorings, no run needed):

| Estimator | Band mean | sd | 95% interval | CV | Held-out nulls above it |
|---|---:|---:|---:|---:|---:|
| **quantile 0.95** (current) | 0.001199 | 0.000248 | 0.00065 – 0.00161 | 0.21 | **14.6%** |
| max | 0.001296 | 0.000267 | 0.00074 – 0.00164 | 0.21 | 11.8% |
| mean + 2 sd | 0.001507 | 0.000325 | 0.00080 – 0.00208 | 0.22 | 7.2% |
| mean + 3 sd | 0.001983 | 0.000419 | 0.00107 – 0.00272 | 0.21 | 2.0% |

Three findings.

**The bar moves by a factor of 2.5 depending on which 8 nulls it drew.**
CV = 0.21. Every accept decision this project has made was against a bar that
was itself a draw from that distribution.

**"0.95 quantile" is the estimator's name, not its false-accept rate.** With
8 draws the sample 0.95 quantile lands near the 88th percentile of the
population, so **roughly one worthless feature in seven clears the bar.** That
is much weaker than the docstring implied, and it is the substantive result
here.

**One null is above the band in every run ever made, by construction.** numpy
puts q=0.95 at position 0.95×(8−1) = 6.65, between the 7th and 8th largest, so
the maximum null always exceeds it. This file previously recorded that as an
observation about the precision experiment; it is a property of the estimator
and is true of every run, on every dataset, under every metric.
`tests/test_harness.py` now pins it so it cannot be re-discovered as data.

**What this does not change: any result in this file.** All four planted
features on the oracle sit above the *upper* end of the band's 95% interval —
the weakest, `count_by(combine(card_id, addr_id))`, is at 0.00278 against an
upper bound of 0.00161. The bar's imprecision has not flipped an oracle accept.

### What was changed, and what was deliberately not

**Changed:** the band now reports a bootstrap interval beside it
(`noise_band_ci` in the report and in the run log), so the bar stops being
presented as a constant. It understates the spread — resampling 8 deltas cannot
recover a tail those 8 never contained — and says so in the docstring; the 0.21
CV above is the better estimate.

**Not changed: the estimator, and therefore the gate.** `mean + 3 sd` cuts the
false-accept rate from 14.6% to 2.0% at identical cost and identical CV, and it
is *not* being adopted here. The numbers above were measured on the oracle and
have already been seen; choosing the rule that looks best on them is exactly
the outer-loop selection effect this framework exists to prevent, and PROTOCOL
rule 1 says the losing condition comes first. There is also a real cost that
this table understates: at `mean + 3 sd` the weakest planted feature (0.00278)
sits barely above the interval's upper end (0.00272), so the change would buy a
cleaner gate by making genuine weak discoveries marginal.

That trade-off is item 7's successor and needs its own pre-registration on a
configuration whose numbers have not been read — IEEE, or an oracle seed held
back for the purpose.

## Which noise-band estimator? The gate stays, and the rule that decided it was broken.

Item 13, pre-registered in `experiments/band_estimator_check.py` and committed
at `e7a8092` before any number existed. Constraint first: every planted feature
must survive a bar at the 97.5th percentile of its own bootstrap distribution,
on every held-out oracle seed. Then, among survivors, the lowest IEEE
false-accept rate wins. Ties to the incumbent.

**Verdict: KEEP `quantile_0.95`. No candidate satisfied the constraint —
including the incumbent.**

### The false-accept ranking replicated cleanly

This part worked. IEEE-CIS had never been measured for this question, and it
reproduces the oracle almost exactly:

| Estimator | IEEE false-accept | Oracle (item 7) |
|---|---:|---:|
| quantile 0.95 (current) | 0.146 | 0.146 |
| max | 0.122 | 0.118 |
| mean + 2 sd | 0.082 | 0.072 |
| mean + 3 sd | **0.031** | 0.020 |

So "the current bar admits about one worthless feature in seven" now holds on
two datasets, and `mean + 3 sd` really would cut it to about one in thirty. The
estimator comparison is solid. What failed was the rule for choosing between
them.

### The constraint was unsatisfiable, and that is the finding

| Oracle seed | Weakest planted delta | Current bar @p97.5 | Planted lost |
|---|---:|---:|---:|
| 1 | 0.003104 | 0.002492 | 0 |
| **2** | **0.000938** | **0.002750** | **1** |
| 3 | 0.001643 | 0.001582 | 0 |

On seed 2 the weakest planted feature — `count_by(combine(card_id, addr_id))`,
the same one every time — sits at 0.000938, *below the current bar's average*,
never mind its 97.5th percentile. **The gate as it stands rejects a genuine
planted feature on that seed.** A constraint requiring all four planted
features to survive therefore cannot be met by anything, and it eliminated the
status quo along with every alternative.

**The rule was badly specified, and I specified it.** The error is simple and
worth naming: an *absolute* constraint, written without first checking whether
the incumbent satisfies it. A constraint the status quo fails cannot select
among alternatives — it returns "none of the above" and looks like a decision.
The pre-registration said a badly specified rule stands as a finding about the
rule, so it stands, and nothing was re-run with a looser constraint.

### What this exposes, which is worth more than the estimator question

**The gate's recall is limited, and had never been measured.**
`count_by(combine(card_id, addr_id))` is planted with a real effect, and its
delta swings 0.000938 / 0.001643 / 0.003104 across three seeds against a bar
averaging 0.0012–0.0025. Whether the loop can find it is close to a coin flip
decided by the calibration draw. Every recall figure in this file is
conditional on that, and none of them said so.

That reframes the estimator question rather than answering it. Moving to
`mean + 3 sd` would cut false accepts from 15% to 3% *and* make this feature
unfindable on all three seeds. The trade is not "cleaner gate, small cost" — at
this effect size the gate is already the binding constraint on discovery, and
tightening it swaps a real feature for a lower junk rate.

**Item 13 closed as a negative result.** Successor is item 14, which must fix
the rule rather than the estimator: constrain *relative to the incumbent* — no
candidate may lose more planted features than `quantile_0.95` does — and report
the recall cost beside the false-accept gain instead of treating recall as a
pass/fail gate. Its own pre-registration required.

## The accept gate changed on 2026-08-07. Read this before comparing any two runs.

Item 14, pre-registered at `37de0c1` and run once. **The rule said adopt, and
`mean_plus_3sd` is now the default estimator.**

| Estimator | Expected recall (10 fresh seeds) | vs incumbent | IEEE false-accept |
|---|---:|---:|---:|
| quantile 0.95 (old) | 0.829 ± 0.096 | 1.000 | 0.146 |
| max | 0.815 ± 0.087 | 0.983 | 0.122 |
| mean + 2 sd | 0.806 ± 0.089 | 0.972 | 0.082 |
| **mean + 3 sd (new)** | **0.790 ± 0.087** | **0.954** | **0.031** |

The bar now admits **1 worthless feature in 32 instead of 1 in 7**, and costs
**4.6% of expected recall** against a pre-registered allowance of 10%.

### What this invalidates

**Every number measured before 2026-08-07 used the old bar.** The 5-seed IEEE
deployable result (+0.00451 ± 0.00208), the 26-seed oracle variance
(+0.03622 ± 0.01562), the item 8 arms, every accepted-feature list in this
file — all of them were produced under `quantile`. Accept decisions moved, so
results either side of the change **are not comparable**. Set
`noise_estimator="quantile"` to reproduce an old run; never mix the two in one
comparison.

### My prediction was wrong, and the reason is the interesting part

The pre-registration recorded: *"I expect `mean_plus_3sd` to fail the
constraint. `count_by(combine(...))` is one of four planted features, so losing
it outright costs 0.25 of recall and the 0.90 bar allows 0.10."*

It cost 0.046, not 0.25. The arithmetic was right and the premise was wrong:
**the incumbent was not finding that feature either.** Its expected recall is
0.829, not 1.0 — on four of the ten seeds every estimator including the old one
floors at 0.750, which is exactly 3 of 4 planted features. The delta for
`count_by(combine(card_id, addr_id))` runs 0.000291 to 0.002921 across seeds
against null medians of 0.000307 to 0.000938. It is at the noise floor, and it
was already mostly lost.

So the trade was never "precision against that feature". It was "precision
against a feature nobody was reliably finding anyway", which is a much better
trade and is not what I predicted. This is the second time in two days that a
mechanism which sounded obvious — the substring argument in item 6, the 0.25
arithmetic here — turned out to rest on an unchecked premise.

### What this does not fix

The gate is still the binding constraint on discovery at these effect sizes,
and tightening it made that slightly worse, not better. Expected recall is
**0.79**: roughly one planted feature in five is invisible to this loop on the
oracle, and the framework has never reported that. It is not a property of the
estimator — the old bar scored 0.83 — but of a noise floor comparable to the
weakest planted effect. Raising `n_null` attacks it directly and is priced
(item 7): CV 0.15 needs n_null = 15, CV 0.10 needs 41.

## What sets the noise floor? Folds, not seeds — and not `n_null` at all.

Item 16 said "raise `n_null`, or otherwise lower the noise floor". Checked for
free against per-(fold, seed) deltas already sitting in the run memory stores —
2384 near-null candidates, no new fits
(`experiments/noise_floor_decomposition.py`).

**The first half is wrong.** `delta_mean` is the mean over folds × seeds. For a
null feature it is pure noise, and its spread is what the bar measures; for a
real feature it converges on the true effect. More nulls estimate that spread
more precisely — they do not shrink it. `n_null` buys a steadier bar, never a
lower one. Item 7 already priced that (CV 0.15 at n_null = 15) and it was
mislabelled as attacking the floor.

**Only more fits lower the bar, and which knob buys them is not obvious.**

    Var(delta_mean) = between_fold / n_folds
                    + within_fold / (n_folds × n_seeds)

Both terms carry 1/n_folds. Only the second carries 1/n_seeds. Measured:

| Component | Variance | Share |
|---|---:|---:|
| between-fold (systematic) | 2.608e−06 | **53.1%** |
| within-fold (seed) | 2.302e−06 | 46.9% |

**More seeds cannot touch half the variance.** Averaging over seeds removes
seed noise; it cannot remove a fold's systematic difference from another fold.
The asymptote as n_seeds → ∞ is 0.88× the current bar, for unbounded compute.

At equal cost, folds win outright:

| folds | seeds | fits | cost | predicted bar |
|---:|---:|---:|---:|---:|
| 3 | 3 | 9 | 1.0× | 1.00× |
| 3 | 6 | 18 | 2.0× | 0.94× |
| **6** | **3** | **18** | **2.0×** | **0.71×** |
| 3 | 9 | 27 | 3.0× | 0.92× |
| **9** | **3** | **27** | **3.0×** | **0.58×** |
| 12 | 3 | 36 | 4.0× | 0.50× |

Two things this is not. **The absolute bar value is not quoted** — the
decomposition uses `no_lift` candidates, which carry more real signal than
calibration nulls, so it overstates the level. Only the *ratios* are claimed,
and those depend on the variance split alone. And **changing `n_folds` changes
the folds themselves**: these are purged forward-chaining time folds, so more
of them means shorter training windows over different periods, not more draws
from one distribution of fold effects. The model assumes exchangeable fold
effects and weakens as the extrapolation runs. It is enough to decide what to
try; it is not evidence that trying it works.

That makes three items in a row — 5, 6, 16 — whose stated remedy was aimed at
the wrong quantity, all three checkable from data already on disk.

**Item 16 closed as analysis; item 17 carries the test.** Run 6 folds × 3 seeds
against 3 × 3 at equal seeds and measure the bar and expected recall. It needs
a pre-registration, and it is a bigger change than it looks: `n_folds` is part
of `TemporalProtocol`, so it moves the holdout boundary as well as the bar.

## The current headline numbers, under the gate adopted in item 14

Item 15. Same configurations and the same seeds as the originals, re-run under
`noise_estimator="mean_plus_3sd"`. **These are the numbers that describe the
loop as it now stands. Everything above this section predates the gate change.**

| | IEEE causal, n=5 | Oracle plain, n=26 |
|---|---:|---:|
| **Holdout delta** | **+0.00537 ± 0.00549** | **+0.03299 ± 0.01642** |
| Positive | 4 / 5 | 26 / 26 |
| Accepted per run | 3.40 (was 6.00) | 5.96 (was 6.81) |
| Zero-acceptance runs | **1 / 5** | 0 / 26 |
| Contaminated features | 0 | 0 |
| Mean noise band | 0.00210 (was ~0.00122) | 0.00243 |

Paired against the old gate:

| | Old | New | Change | se | t |
|---|---:|---:|---:|---:|---:|
| IEEE causal | +0.00451 | +0.00537 | +0.00086 | 0.00321 | 0.27 |
| Oracle plain | +0.03622 | +0.03299 | −0.00323 | 0.00444 | −0.73 |

**Neither change is resolvable at these n.** The gate moved the holdout gain up
on IEEE and down on the oracle, both well inside noise. The honest statement is
that **the gate change did not measurably move the end-to-end result in either
direction**, while roughly halving the number of accepted features on IEEE.

This is stated carefully on purpose. `t = 0.27` and `t = −0.73` are exactly the
situation that produced this project's third refuted explanation — a null read
as a finding at a fraction of the resolvable effect. Neither arm here supports
"the gate change helped" or "the gate change hurt".

### What did change, and is not in doubt

**IEEE seed 2 now accepts nothing.** Under the old gate it accepted 8 features
and gained +0.00058 on the holdout — eight features for essentially zero. Under
the new gate it accepts 0 and gains 0. That single seed accounted for a quarter
of every feature the old gate ever accepted on IEEE.

Across the IEEE arm the old gate accepted 30 features for +0.00451 mean; the new
one accepts 17 for +0.00537. The per-feature yield roughly doubled. That is what
a stricter bar is supposed to do, and it is the one thing these five runs show
clearly — but it is a statement about the accepted set, not about the holdout
gain, which remains unresolved.

**Zero-acceptance is now a real outcome and is counted.** A run that accepts
nothing has no holdout to score. The re-measurement records it as delta 0.0
rather than dropping it; dropping it would condition the mean on "runs that
found something" and overstate the deployable number by about 25% on this
sample.

### Item 10 re-costed

The oracle sd is essentially unchanged (0.01642 against 0.01562), so the LLM-arm
seed count barely moves. Recomputed against the new mean:

| Difference to resolve | Share of a run | n per arm |
|---:|---:|---:|
| 0.03299 | 100% | 6 |
| 0.02474 | 75% | 8 |
| **0.01649** | **50%** | **17** |
| 0.01089 | 33% | 37 |

**Item 10 now costs 17 seeds per arm** to resolve half a run's gain, down from
23, because the target moved with the mean rather than because anything got
more precise.

## Does raising `n_folds` lower the bar? Yes, and it buys more than the gate change did.

Item 17, pre-registered at `27db14f` with two competing predictions on record.
Six oracle seeds (14–19), 3 folds against 6, seeds held at 3 in both.

| | 3 folds | 6 folds | ratio |
|---|---:|---:|---:|
| Noise band | 0.002413 | 0.001887 | **0.782** |
| **Expected recall** | **0.792** | **0.890** | — |
| Median planted delta | 0.012412 | 0.012268 | 0.99 |
| Signal-to-bar margin | 5.14 | 6.50 | — |

Predicted A (exchangeable fold effects) 0.707; predicted B (validation blocks
shrink, within-fold variance rises) 0.765. **Observed 0.782 — B is closer**, and
its central assumption was nearly exact: within-fold variance rose **1.71×**
against B's assumed 1.75×.

**Item 16's decomposition survives its losing condition** (a ratio above 0.95
would have refuted it) and the direction is confirmed: more folds lower the bar,
and per unit of compute they beat more seeds, which item 16 measured as
asymptoting at 0.88× for unbounded cost.

### But the mechanism is only partly right, and the agreement is partly luck

Between-fold variance also rose, **1.80×**, which neither model predicted —
both treated it as fixed and merely divided by `n_folds`. Feeding the *observed*
components back through the model gives a predicted ratio of **0.944**, not the
observed 0.782.

So the decomposition predicted the answer to within 2% while failing to
reproduce that answer from its own measured inputs. Two errors partly cancelled.
**Treat it as a useful heuristic for ranking options, not as a validated
mechanism**, and do not extrapolate it to 9 or 12 folds on the strength of this
agreement.

### The practical size of the prize

Recall goes **0.792 → 0.890** for 2× the fits, with planted deltas unchanged —
the bar falls, the signal does not. That is a larger effect than anything the
estimator work bought: items 13 and 14 spent two pre-registrations arguing over
a 4.6% recall cost, and doubling the folds returns 12% in the other direction.

The gate estimator was the wrong knob to spend effort on. It was the visible one.

### What was not measured, and it matters

**The false-accept rate at 6 folds.** Recall rose because the bar fell, and a
lower bar could simply be admitting more junk. There is a reason to think not:
`mean + 3 sd` is scale-equivariant, so if the null distribution merely shrinks,
the share of nulls above the bar is unchanged and the recall gain is free. That
holds only if the *shape* of the null distribution is unchanged, which was not
checked — `fold_count_check.py` did not keep the null pools it scored.

That is a defect in the experiment, not a caveat about it. Item 18 must measure
the false-accept rate before any fold count is adopted, and the script should
store its pools so this is answerable without re-running.

## Is the fold recall gain free? No — and my rule could not tell.

Item 18, pre-registered at `94aabcc`. Six oracle seeds, null pools stored this
time.

| | 3 folds | 6 folds |
|---|---:|---:|
| False-accept rate | 0.0448 (sd 0.0196) | **0.0580** (sd 0.0135) |
| Null distribution skew | +0.882 | **+1.060** |

**Verdict under the pre-registered rule: KEEP `n_folds=3`.** Constraint 1
(≤ 0.05 absolute) failed at 0.0580; constraint 2 (≤ 1.5× the 3-fold rate)
passed. Not re-run.

### The mechanism question is answered, and the answer is no

The reason to expect the recall gain would be free was scale-equivariance: if
the 6-fold null distribution were the 3-fold one times a constant,
`mean + 3 sd` would scale with it and admit the same share. **The shape
changed** — skew rose from +0.882 to +1.060, so the null distribution is
heavier-tailed at 6 folds and a mean-plus-sd bar sits relatively lower in it.

So item 17's recall gain of 0.792 → 0.890 is **not free**. Part of it is the
bar failing to keep up with a heavier tail. How much is unresolved, below.

### The rule failed on a threshold its own design cannot resolve

| | Estimate | 95% CI |
|---|---:|---|
| 3 folds | 0.0448 | 0.0242 – 0.0653 |
| 6 folds | 0.0580 | 0.0439 – 0.0722 |

**The 0.05 threshold sits inside the 6-fold interval.** The measurement cannot
tell whether the true rate is above or below the bar it was judged against. The
6-vs-3 difference is +0.0133 with se 0.0097, t = 1.37 — also unresolved.

**I set an absolute threshold without checking the design could resolve it.**
That is the same class of error as item 13, where the constraint was
unsatisfiable, and it is now the second rule-design failure in this area out of
three attempts. The pre-registration binds — the verdict is KEEP and it stands
— but the honest reading is *unresolved*, decided by which side of a threshold
a point estimate happened to land on.

A successor would need **23 seeds** to resolve 0.058 against the 0.05 threshold
and **13** to resolve the 3-vs-6 difference. Both are affordable; neither was
computed in advance, which is the whole problem. **But affordable is not the
same as permitted — see the note under item 19 before running it.**

### What stands regardless

- **More folds lower the bar** (item 17, ratio 0.782) and **raise recall**
  (0.792 → 0.890). Both replicate.
- **The gain is not free**: the null distribution is heavier-tailed, and the
  false-accept rate moves in the wrong direction by an amount this design
  cannot pin down.
- **`n_folds` stays at 3.** Nothing changed.

The lesson is narrower than "check your power": both item 13 and item 18 wrote
a *threshold* where the decision needed a *comparison*. A relative constraint —
item 14's form — cannot be unsatisfiable and cannot straddle its own noise.

**One qualification on that lesson, because it is itself a selection effect.**
Item 18 carried both forms, and the relative one passed. Saying "the relative
rule worked" partly means "the relative rule is the one that let the answer
through", which is not evidence about its design. **Item 14 is the only clean
support for the claim.** The argument for relative constraints stands on what
they cannot do — be unsatisfiable, or straddle their own noise — not on their
record here, which is one clean case and one contaminated one.

## Do rolling-window ops earn their place? Unresolved — and the sampler never finds them.

Item 9, pre-registered at `974b076`. Five bounded-lookback ops (`wmean_by`,
`wstd_by`, `wmax_by`, `wratio_to_mean_by`, `wspan_by`), all shifted by one row
within the key so the current row never enters its own window. Measured at
proposal level over 60 oracle seeds — **no model fits**, which is why the whole
experiment costs seconds.

The oracle gained an optional fifth planted term, `wspan_by(TransactionDT,
card_id, 5)`, that no existing op can express. It defaults to off, so every
oracle number above is unchanged.

| | Arm A (36 ops) | Arm B (41 ops) | |
|---|---:|---:|---|
| Hit rate, all five signals | 0.357 | 0.383 | +0.027, **t = 1.05** |
| Hit rate, four originals | 0.446 | 0.433 | ratio **0.972**, t = −0.45 |
| Window signal found | **0** / 60 | **11** / 60 | |

**VERDICT: UNRESOLVED. The window ops stay out of the default op set.** They are
registered in `afd/dsl.py` and withheld by `exclude_ops=WINDOW_OPS` in the CLI;
adopting them is deleting one line.

### The dilution I predicted is not the problem

Prediction on record was a hit-rate ratio of 0.92 on the four original signals,
from one NUM op-choice node losing weight share (22.789/24.799). Observed 0.972,
inside the 0.85–1.00 band, so **the model survives its losing condition** — but
it survives without support. The dilution is not resolvable at all: t = −0.45,
and 0.972 is consistent with 0.92 and with 1.00 alike. The dedup-relief effect
noted in the pre-registration pushes the other way and cannot be separated here.

**The binding constraint is the other side.** Arm B proposes the window signal
in 11 runs of 60, and the reason is measurable from the same proposal stream:
**14.0% of arm B's proposals are window-op expressions, spread over 27.9
distinct forms per run.** The budget reaches the family perfectly well and then
scatters inside it. Each op carries a four-value window size, so the `CONST`
argument multiplies the family's neighbourhood fourfold — a cost I did not count
when I costed the change, and the dominant one.

Adding ops to a random sampler does not mainly hurt by crowding out what was
there. It hurts by making the new ops themselves hard to reach.

### The fourth rule-design failure, and it is a new kind

The pre-registration said: *"n = 60 seeds. Proposals cost milliseconds, so there
is no reason to skimp and no power calculation to get wrong."*

Resolving +0.027 at t = 2 needs **218 seeds**. I did not get the power
calculation wrong — I did not do one, on the grounds that the resource was free.
**Cheap does not mean sufficient.** Items 13 and 18 failed on bad thresholds;
this one had a defensible rule and a design too small to exercise it, for a
reason that sounded like diligence.

Not re-run at 218. One shot per pre-registration.

Two observations that a successor would have to argue for *before* running, not
after, because both were chosen with the result already visible: shrinking the
window-size choices would raise the hit rate by shrinking the space, and a
larger n would resolve the primary endpoint. Neither is a plan. See item 9.

## How stable is a single run? It is not.

Runs of 2026-08-06. This is the most consequential measurement in this file and
it invalidates the way every other number here is reported.

The synthetic oracle was re-run at 5 seeds on the current code (36 ops) and at
5 seeds on `0701827`, the commit before the six causal grouped operations were
added (30 ops). Same rows, same budget, same protocol.

| Arm | Mean holdout delta | sd | min | max | spread |
|---|---:|---:|---:|---:|---:|
| current, 36 ops | +0.02695 | 0.01819 | +0.00832 | +0.04601 | 5.5× |
| pre-causal-ops, 30 ops | +0.01685 | 0.02538 | +0.00254 | +0.06203 | 24.4× |

Difference between arms: **+0.01010, se 0.01396, t = 0.72.** This design
resolves about 0.0405, and the observed difference is a quarter of that, so the
op-set effect is **unmeasured, not absent**. Saying the arms "do not differ"
would be the same error this section is about. What *is* established is
narrower and still useful: the seed-0 gap that started this investigation
(+0.01081 against +0.06203) was not evidence of an op-set effect, because the
within-arm spread covers it several times over.

**What decides a run is whether it finds the right group key.** Across all ten
runs, the number of candidates mentioning `card_id` — the only key the oracle's
signal lives in — correlates with the holdout delta at **r = 0.91**. A run that
proposes 22 `card_id` candidates gains ~0.046; one that proposes 5 gains
~0.010. The planner samples keys without knowing which one matters, and the
critic's refine bias compounds an early hit, so the outcome is close to
decided by the first few draws.

### This breaks the experiment the framework was built for

Part 4 item 10 proposes LLM arm versus control arm at **5 seeds each**. With a
pooled sd of 0.0221, that design detects a difference of about **0.0405**. The
entire mean effect of a whole run is **0.0270**. The planned experiment cannot
detect the effect it is looking for even if the LLM arm were perfect and the
control arm found nothing. Running it as specified would produce a null result
that means nothing, and a null result that means nothing is worse than no
result, because it reads like evidence.

Pairing does not rescue it. `make_synthetic(n_rows, seed)` gives both arms the
same data, folds and baseline at the same seed, so "5 seeds each" is a paired
design and should be costed as one. The two arms above estimate that pairing
directly: across seeds they correlate at **−0.48**, so the paired sd of the
difference (0.0376) is *larger* than the unpaired (0.0312), and the paired
design resolves **0.0488** rather than 0.0405. Pairing is worse than useless
here. With n = 5 that correlation is itself barely determined, so treat it as a
bound on how much pairing could help — which is: not enough to matter — and not
as a mechanism.

Item 10 is blocked until either the variance comes down or the seed count goes
up. Reducing the variance is the better path and item 8 is the lever: a
cardinality-aware prior over group keys attacks the exact term that r = 0.91
identifies, and it is domain-free, so both arms get it and the comparison stays
fair.

### What this costs the numbers already in this file

Every result above is a single run. They are draws from a distribution this
wide, quoted as point estimates. The synthetic `+0.04486` in the table below
sits inside the measured range and is not reproducible as a specific value; the
IEEE `+0.00794` and `+0.00568` were measured the same way and carry the same
exposure, though the IEEE variance has not been measured yet. Treat every
single-run figure in Part 3 as one sample, not as the system's performance.

**Three wrong explanations were published on the way to this one**, and they
are recorded because the failure mode is the point.

1. Seed 0 alone gave +0.01081 on current code against +0.06203 pre-ops, and
   that was written up as the causal-ops commit costing discovery.
2. The candidate composition then showed group keys, not op families, had
   shifted, and that was written up as key-sampling dilution.
3. Replication then showed no difference between the arms, and *that* was
   written up as "the arms do not differ".

The first two were mechanisms inferred from one seed, and replication refuted
them. The third needed no new data to refute: at +0.01010 against a design that
resolves 0.0405, the observed difference is a quarter of the smallest one this
design could see, so the arms are **unmeasured, not equal** — see the paragraph
above, which states this correctly. The third error is the subtler one, and the
easier one to repeat, because it looks like the cautious reading rather than
the incautious one.

The rule this earns: **do not write the explanation before running the
measurement that discriminates it** — and a null is an explanation like any
other, so it needs a design that could have seen the effect before its absence
means anything.

## What the sampler actually does with group keys

Measured 2026-08-06, before the cardinality prior was written. 200 planner
seeds × 30 candidates per seed on each dataset, `--ops causal`, every group-key
sub-expression materialised and counted exactly on the 120k frame. No model
fits, so this cost seconds.

**Item 8's premise — "the sampler wastes budget on near-unique group keys" —
is false as stated.** No bare categorical column is near-unique on either
dataset. The highest is `card1` at c/n = 0.069; the oracle's `card_id` is
0.025. A prior that only penalised near-unique keys would have been inert on
the leaves, which is most of the sample.

The two datasets fail in opposite directions:

| | oracle | IEEE-CIS |
|---|---:|---:|
| share of proposed keys with c/n > 0.10 | 0.150 | 0.014 |
| same, bare columns only | 0.000 | 0.000 |
| same, keys the sampler built | 0.480 | 0.044 |
| mentions of the signal-bearing key, per 30 candidates | 8.36 | 0.55 |

**On the oracle the waste is near-unique keys, and all of it comes from built
keys** — `day_offset(TransactionDT, <continuous>)`, which subtracts a
continuous column from a day index and lands one row per level. The premise
holds here, but only for expressions the sampler assembles, never for the
columns it starts from.

**On IEEE the waste is the opposite: keys that are too coarse.** Only 1.4% of
proposed keys are near-unique. The sampler picks uniformly over 46
categoricals, most of them 3-level `M*`/`id_*` flags, so `card1` — 8290 levels,
the key every published solution builds on — appears 0.55 times per 30
candidates. Most of the budget goes to keys that cannot carry more than a
couple of bits, whatever aggregate is computed over them.

So the prior has to be two-sided, and each side is here because of a defect
measured on a different dataset: `log2(c)` for the coarse-key waste on IEEE,
`(1 - c/n)` for the near-unique waste on the oracle. That is the argument that
it was not reverse-engineered from `card1`.

It is still only a hypothesis that cardinality proxies usefulness, and the
plain oracle cannot test it: `card_id` is both the signal-bearing key and the
highest-cardinality key, so a prior that merely chases cardinality wins there
for the wrong reason. `make_synthetic(n_distractor_keys=...)` adds decoy keys
with `card_id`'s shape and no relation to the target, which is what makes the
claim falsifiable. The losing condition is pre-registered at the top of
`experiments/key_prior_check.py`.

### The first version of the prior was wrong, and a diagnostic caught it

Worth recording because the error was cheap to catch and was nearly not caught
at all.

v1 was `log2(c) * (1 - c/n)`. Both terms are the right *quantities*:
`(1 - c/n)` is exactly the non-null fraction of a causal expanding statistic
(invariant 8). But it decays linearly while `log2(c)` grows, and the product
peaks at **c/n = 0.098** — the function rated a key grouping ten rows *above*
`card_id`, and rated a key at c/n = 0.5 above `addr_id`. It promoted the waste
it was written to suppress.

| | oracle | IEEE |
|---|---:|---:|
| near-unique share, no prior | 0.150 | 0.014 |
| near-unique share, **v1** prior | **0.162** | **0.056** |
| near-unique share, **v2** prior | **0.098** | 0.024 |

This was computable with zero runs — tabulate the weight across c/n and look.
It was found instead by a sampling diagnostic that the pre-registration had
listed under "endpoints that cannot fail". So that classification was itself
unreliable, which is the more useful lesson: a diagnostic declared incapable
of failing is one nobody is checking.

v2 replaces the decay with the shrinkage weight `m / (m + k)`, m = n/c rows per
group, k = 10. It decays like 1/c rather than linearly.
`tests/test_key_prior.py` makes the tabulation a gate.

Two things the fix exposed, both left standing rather than patched:

- **`card1` ranks *below* `addr1` under v2** at k=10, because 8290 levels in
  120k rows is 14 rows each and an expanding statistic over ~7 earlier rows is
  thin. A test asserting `card1` should win was written and then deleted: that
  is the IEEE-CIS answer key smuggled into a gate, exactly the line CLAUDE.md
  draws between domain knowledge and recitation.
- **k is a declared choice, not an inert constant.** Across k = 5..30 the two
  defects the prior exists to fix stay fixed, but which *entity* key ranks top
  does change. An earlier comment claimed the whole ranking was k-insensitive.
  It is not.

### What the prior does once the decoys are there

With three decoy keys of identical cardinality beside `card_id`:

| oracle, 3 distractors | `card_id` mentions | near-unique share |
|---|---:|---:|
| no prior | 4.24 ± 2.92 | 0.206 |
| v2 prior | 2.72 ± 2.20 | 0.098 |

On IEEE the coarse-key half works as intended: `card1` mentions go 0.52 → 1.08
and the most-sampled keys move from `id_30`/`M7` 3-level flags to
`card2`/`DeviceInfo`/`addr1`.

But on the oracle **`card_id` mentions fall**, because the prior cannot tell it
from three decoys of the same shape and splits the entity-key budget four ways.
That is the falsification apparatus working: cardinality is enough to find the
*class* of useful keys and not enough to pick the one carrying signal.

## Does the cardinality prior cut the variance? Unresolved, and it does not unblock item 10.

The pre-registered test, 26 seeds per arm, both arms with three decoy keys,
arms differing in the prior only. Losing condition written and committed before
any run: **fails unless the between-seed sd falls by at least a third**.

| Arm (n = 26) | Mean holdout delta | sd | sd 95% CI |
|---|---:|---:|---:|
| decoys, no prior | +0.02460 | 0.01816 | 0.01424 – 0.02507 |
| decoys, **prior** | +0.01933 | 0.01506 | 0.01181 – 0.02079 |

**sd ratio 0.829, F = 0.688, one-sided p = 0.18. The bar was 0.67 and the
design resolves 0.60, so this is UNRESOLVED, not a pass and not a refutation.**
The mean fell 0.00527 (t = −1.14, p = 0.26); the secondary veto did not fire at
this n either. The pre-registration said unresolved must be reported as
unresolved, so that is what this is. **One shot per pre-registration: the prior
was not adjusted and re-run.**

What *is* established is the mechanism, from the accepted-feature composition:

| | no prior | prior |
|---|---:|---:|
| `card_id` features accepted | 2.19 | **1.46** |
| decoy (`dkey_*`) features accepted | 0.65 | **0.96** |

The prior moved budget from the signal-bearing key onto the decoys. That is the
cardinality-chasing signature the decoys were added to detect, and it is why
the mean drifted down rather than up. Cardinality identifies the *class* of
useful keys — which is real, and visible on IEEE, where the top keys move off
the 3-level flags — but it cannot pick which entity key carries signal, and on
a schema with several similar-shaped keys it dilutes.

**The prediction survived intervention.** Logged before the runs, from the
proposal-level mention sd and r = 0.91: predicted sd ratio **0.801**; observed
**0.829**. This is the more valuable result of the night. r = 0.91 was an
observational correlation across seeds, and the standing worry was that it
would not survive an intervention on the sampler. It did. The model "key
selection drives the run outcome, and you can predict a run-level change from a
free proposal-level measurement" is now supported by a prediction made in
advance rather than by a correlation read afterwards.

That model is reusable: any future change to key sampling can be costed in
seconds, and only the ones predicted to matter need to be paid for in runs.

### Item 10 is unblocked — by measuring the variance, not by the prior

The plain oracle, no prior and no decoys, at **n = 26**:

**+0.03622 ± 0.01562** (sd 95% CI 0.01225 – 0.02156).

The n = 5 estimate this file has been using was 0.01819 with a CI of
0.60×–2.87×. The new estimate sits inside that, so nothing is contradicted —
but the interval is less than half as wide, and that is what item 10 needed.

Seed counts for item 10 (LLM arm vs control, unpaired, alpha 0.05, power 0.80),
computed from the measured sd:

| Difference to resolve | As a share of a whole run's gain | n per arm |
|---:|---:|---:|
| 0.02700 | 100% | 7 |
| 0.02025 | 75% | 11 |
| 0.01350 | 50% | **23** |
| 0.00891 | 33% | 50 |
| 0.00675 | 25% | 86 |

**Item 10 costs 23 seeds per arm** to resolve half a run's worth of gain, and
at ~2.5 min a synthetic run that is about two hours per arm. The original
design failed because n = 5 was too few, not because the variance was
irreducible. The block was a measurement problem the whole time.

Unpaired throughout: Part 3 measured the arms correlating at −0.48 across
seeds, so pairing made the design worse.

One number worth flagging for whoever runs item 10: adding three decoy columns
cost **0.0116** of mean holdout gain on its own (+0.03622 plain against
+0.02460 with decoys, no prior in either). Schema width dilutes the sampler
badly, which is the same mechanism r = 0.91 describes, seen from another angle.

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

## Item 10: the agentic LLM arm beats the random control, decisively, and it ran with no API key

Pre-registered at `5b90654`. This is the first time the LLM planner arm has ever
executed. It ran as an **agent in the loop**, not an `anthropic` API client: the
framework wrote each prompt to a file, a cold sub-agent — inheriting none of the
orchestrating context — fulfilled it from the file alone, and the orchestrating
session acted only as a router that never read a prompt or a proposal. No key,
no SDK, no money.

Six fresh oracle seeds (100–105), disjoint from every seed used elsewhere. Both
arms at iterations=2, proposals=20, evaluations=40. One holdout per seed served
to a declared arm set.

| | gain over base | sd | recovery | positive |
|---|---:|---:|---:|---:|
| control (random) | +0.01359 | 0.01470 | 0.208 | — |
| **llm (agentic)** | **+0.05321** | 0.00765 | **0.750** | **6 / 6** |

Paired difference **+0.03962**, se 0.00630, **t = 6.29**. Per-seed diffs
+0.042, +0.053, +0.012, +0.041, +0.035, +0.055 — every one positive. Against the
pre-registered bar of t > 2 the verdict is **LLM beats control**, resolved even
at n=6 because the effect is very large, which is exactly the escape clause the
pre-registration named ("expected unresolved *unless the effect is very
large*"). The LLM arm recovers 3 of 4 planted signals on average against the
control's 0.8, and it does so at the same evaluation budget by proposing
features that clear the gate far more often (18–23 accepted vs 1–10).

(The recovery figures here are `recovery_report`'s by-value fraction of the 4
planted signals among *accepted* features, at iterations=2. They are a
different statistic from item 17's expected-recall of 0.792, which is a
bootstrap over the noise band at iterations=5 — do not read the control's 0.208
as contradicting it.)

### Two caveats that keep this honest

**The feature-count asymmetry, and what it does and does not explain.** The LLM
arm hands the final model 18–23 features; the control hands it 1–10. More
usable features raise holdout AUC on their own, so a reader must ask how much of
+0.0396 is "20 features beat 3" rather than "LLM reasoning beats random." From
the stored per-seed data, no new fits:

  * `corr(k_llm, llm_gain) = −0.07` — the LLM's gain is **flat** in how many
    features it accepts. It is not winning by piling on columns.
  * `corr(k_control, ctrl_gain) = +0.89` — the control's gain is **almost
    entirely** driven by how many features it manages to accept.
  * The one seed where the control accepted many (seed 102, k=10) is the one
    where the gap nearly closed (+0.012 against a mean of +0.040).

So the honest mechanism is not "the LLM reasons better per feature." It is **the
LLM reliably fills the evaluation budget with gate-passing features, while random
sampling mostly emits junk and only occasionally stumbles into a productive
batch.** That is still a real and decisive advantage — filling the budget with
acceptable features *is* the task — but it is a different claim from per-feature
quality.

**The matched-count check confirms it** (pre-registered `304cca6`,
`experiments/matched_k_check.py`). Giving each arm k = k_control features and
scoring on the development folds — the holdout is spent, so this cannot be a
fresh test, and it is deliberately **biased toward the LLM** because both arms'
features were selected on those folds and the LLM selected more:

| | matched-k dev-fold gain |
|---|---:|
| control (its k features) | +0.01375 |
| llm (its first k features) | +0.03456 |

Paired +0.02081, t = 2.06 — barely over the bar, on a test tilted the LLM's
way. And the per-seed split is the real evidence: on the three seeds where
k_control = 1, the LLM's single best feature is **level with** the control's
(+0.006 vs +0.006 twice, +0.019 vs +0.005 once) while its *full* set scores
+0.05–0.06. On the dev folds, most of the headline +0.040 looked like feature
count. A fresh-seed holdout run at matched k would settle the residual t=2.06; it
needs its own pre-registration and is not run here.

### The matched-k holdout run (2026-08-15) — per-feature quality is real

Pre-registered in `experiments/matched_k_holdout_prereg.md` and run by
`experiments/matched_k_holdout.py` (runner committed before any number). Fresh
seeds 200–211 (n=12), config identical to item 10 — iterations=2, proposals=20,
evaluations=40, synthetic, default gate, default 86400 s purge — so the arms do
not drift from the item-10 comparison. Four arms on ONE holdout per seed via
`take_holdout_for(("base","control","llm_matched","llm_full"))`; matching is by
construction, `llm_matched = accepted_llm[:k_control]` in acceptance order, not
top-k by delta. 24/24 planner prompts fulfilled by cold sub-agents; the
`.prompt`/`.response` files are the audit trail.

| arm | holdout gain over base | k̄ |
|---|---:|---:|
| control | +0.02479 ± 0.01693 | 4.83 |
| llm_matched | +0.05053 ± 0.00842 | 4.83 |
| llm_full | +0.05353 ± 0.00708 | 20.83 |

**PRIMARY: paired `llm_matched − control` = +0.02574, se 0.00664, t = 3.88,
positive 11/12.** The losing condition was |t| < 2.0; it is cleared. So **at
equal k the LLM still wins — the item-10 advantage is NOT explained by feature
count.**

This does not retract the earlier observation, which stands: *within* each arm,
control's gain still tracks its feature count (k=2 seeds give +0.007/+0.010; the
k=8 seed gives +0.053) and the LLM's does not. What the holdout adds is the
matched contrast the dev-fold test could not resolve cleanly. And the sharpest
number is on the LLM side: **`llm_matched` +0.05053 at k̄ 4.83 versus `llm_full`
+0.05353 at k̄ 20.83 — the LLM's first ~5 accepts carry ~94% of its whole gain;
the remaining 16 features add +0.003.** The LLM's budget-filling is nearly
irrelevant to its gain, which refutes the quantity explanation on the LLM side
directly, measured rather than inferred. `llm_full − control` is +0.02874,
t = 4.49, the item-10 total re-read on fresh seeds.

The runner's verdict string says "caveat removed"; that overstates and is
corrected here — the within-arm quantity observation was never wrong. **Seeds
200–211's holdout is now spent.** The open follow-ups this invites — a
deployment budget, and IEEE — are NOT run from these seeds, and IEEE stays
blocked on the training-data contamination threat item 10 already names.

### A gate-calibration observation, recorded not acted on

Control's holdout gain is +0.02479 with sd **0.01693 — twice the LLM's 0.00842**
— and it collapses on the seeds where control accepted few features (seed 204,
k=5 → +0.005; seed 208, k=3 → +0.002). The gate admitted those features because
they cleared the per-run noise band on the validation folds, and then they
delivered near-zero on the holdout. This is validation overfitting reaching the
holdout end-to-end, the first time it has been seen that way rather than against
synthetic nulls; it sits next to item 7's held-out-null false-accept rate of
14.6%. It is recorded here as an observation with its n behind it. It is **not**
turned into a roadmap item with a proposed fix in the same breath — the premise
would need its own measurement first, the pattern this file warns about
repeatedly.

**The control is below its own headline.** At iterations=5 it scores +0.03299
(the number that ships); at iterations=2, run here for pairing, +0.01359. Fewer
iterations means fewer refinement rounds, and the control has a `refine()` step
the LLM arm lacks. Both arms ran the identical budget fixed before any result,
and 6/6 at t=6.29 is no artefact — but the magnitude would shrink at
iterations=5, so the honest claim is directional-and-large, not "+0.040 exactly."

### What can and cannot be said

* **Can:** on the synthetic oracle, at equal evaluation budget, agentic LLM
  planning beats random type-correct sampling, decisively and in every seed.
  This is the falsifiable claim the control arm was built to test, and it holds.
* **Cannot:** a magnitude that transfers to iterations=5 or to a deployment
  budget — the control's own number moves with iterations, so the gap does too.
* **Cannot:** anything about IEEE-CIS. Its solutions are in every capable
  model's training data (a named threat to validity), which is why this ran on
  the oracle, whose generator is private repo code no model has seen.

### On blinding, because the result is strong

The sub-agents reasoned fraud features from column *semantics* — `card_id`,
`TransactionAmt`, `TransactionDT` — and proposed the obvious velocity and
amount-anomaly features. That is the domain-knowledge advantage being tested,
not a leak: the line the pre-registration drew is *derived from the schema* =
valid, *copied from the answer key the orchestrator read* = contamination. The
orchestrator never proposed, never read a proposal, and used a fixed spawn
template carrying only file paths. The `.prompt`/`.response` files are the audit
trail. One sub-agent early on fumbled its file paths and was discarded and
re-run clean; its output never entered the result.

## PaySim: the second fraud dataset, and what it forced into the framework

The owner's standing direction was to stop this being an IEEE-CIS script that
calls itself a fraud framework. PaySim is that second dataset, and it is
deliberately unlike IEEE: a synthetic mobile-money log (6.36M rows, 11 raw
columns), transfers between accounts rather than card purchases, where the known
signal is **balance errors** — a fraudulent transfer empties the origin account,
so `oldbalanceOrg - amount` fails to reconcile with `newbalanceOrig`. The DSL
reaches that with `sub`/`div` on the balance columns; nothing is hard-coded.

`--dataset paysim` loads it through `afd/data/paysim.py`. Three modelling
decisions are recorded in that file's docstring; the load-bearing one is that
`isFlaggedFraud` is **dropped**, because it is the output of PaySim's own naive
rule, not a raw observation — keeping it would let the loop recite a hand-rule
that is a weak copy of the label.

Integrating it surfaced two problems that were **general framework gaps**, not
PaySim quirks, and fixing them improved the framework:

1. **Time grain.** PaySim's time is an integer hour (`step`), exposed as
   `step * 3600` seconds. The 1-day default purge (86400 s) is disproportionate
   to an hour-grain dataset sampled over a few days. `--purge-seconds` now
   exposes it (default 86400, unchanged for IEEE/synthetic); PaySim wants 3600.
   You cannot purge finer than the time grain, and the framework had no way to
   say so before.

2. **Coarse time needs a big sample.** PaySim's early steps are dense — the
   first 250k rows span only ~13 hours, fewer distinct time values than the
   quantile fold-split can balance, so folds starve. It needs **~1M rows (96
   steps)** for healthy folds: at 1.06M rows the three validation folds carry
   63 / 157 / 111 frauds. Fraud is ~0.13% and concentrated (TRANSFER 0.77%,
   CASH_OUT 0.18%, zero in the other three types), so the sample must be large
   for both the time span and the positive count.

The near-unique account ids (`nameOrig` 6.35M levels, `nameDest` 2.72M) are
forced categorical and kept as **group keys, not base features** (`paysim-core`
excludes them). `auto_detect_id` is off for PaySim: it would file `nameOrig` as
an identifier and strip it, but a near-unique origin is exactly a key the loop
should be free to weigh and reject.

**The claim this supports is narrow and honest:** the framework *runs
end-to-end on a second, structurally different fraud dataset* — the loader, the
temporal protocol, the DSL, the gate and the holdout all work on PaySim. Whether
it *discovers strong features* there is a separate research question with its own
difficulty (the same wide-noise-band-under-imbalance issue seen on IEEE-60k),
and it needs its own pre-registered study, not a headline lifted from a smoke
run.

### PaySim feasibility check (2026-08-15) — no holdout spent

Before pre-registering a discovery study, one no-holdout run at the intended
scale, to see whether such a study could resolve anything. `--no-holdout`
(added for this; suppresses the final scoring and reports the noise band, the
wall-clock and the gate throughput) at 1.06M rows, `--ops causal --purge-seconds
3600 --base-cols paysim-core`, 6 iterations × 40 evaluations. Three readings:

1. **Resolution is not the blocker.** The measured noise band is **0.00385**
   (95% bootstrap 0.00142–0.00570) — *tighter* than IEEE's deployable effect
   (~0.005), not the hopelessly wide band that imbalance was feared to produce.
   The folds carry 63/157/111 frauds and that is enough.

2. **Cost is affordable.** One run is **~18.5 min** — 12 min of it noise
   calibration on 1.06M rows, 6.5 min for the loop. Five seeds ≈ 1.5 hours, an
   evening job, not overnight. RAM peaked at 1.2 GB under a 5 GB cap.

3. **But the study is premature: nothing clears the gate, and the reason is
   reachability, not resolution.** 72 proposals, 26 reached the harness, **0
   accepted**. 21 of the 26 had a *positive, consistent* marginal gain — the
   signal is real — but the **best was +0.00216, 56% of the band**, on
   `abs(div(newbalanceDest, oldbalanceOrg))` (a balance ratio). The strongest
   aggregations were the predicted mule signal — `cmax_by(newbalanceOrig,
   nameDest)`, `delta_prev_by(oldbalanceOrg, nameDest)` — positive but weak,
   because the 50k screening slice (item 5) has sparse `nameDest` repetition, so
   the destination key is starved where candidates are *selected*. The best
   single form the sampler found, `abs(div(newbalanceDest, oldbalanceOrg))`, is
   a destination/origin balance *ratio* — not the balance-error identity the
   loader names as PaySim's known signal, which the 72 random draws never
   proposed at all.

   So the identity was built by hand and scored on the same frame, to separate
   "the sampler missed a gate-clearer" from "the signal is genuinely sub-band"
   (`scratchpad/balance_error_check.py`, no holdout). The identity
   `sub(sub(oldbalanceOrg, amount), newbalanceOrig)` reaches **delta +0.00235,
   61% of the band** — marginally the strongest single form, and still below the
   gate. Its destination mirror is +0.00174 (45%). **Measured, not inferred: the
   balance-error signal is redundant with the raw balances already in
   `paysim-core`** — the base tree splits on them directly, so even the exact
   identity adds only a sub-band sliver. The sampler did not miss a gate-clearer,
   and — the reframe worth ruling out — a domain-aware planner that *did* propose
   the identity would still be rejected, so PaySim is not, on this base set, a
   ready LLM-arm target.

**Verdict: a discovery study run today would honestly accept ~0 and report a
near-null holdout — a true but boring negative, learned here at the cost of no
holdout.** The lever is *not* more rows (the band is already fine); it is a
design change to what the planner reaches — screening the `nameDest`
aggregations on more than 50k rows so the mule signal is not starved at proposal
time, or a base set that does not already contain the raw balances so
balance-error features have lift to add. Both are study-design choices to be
argued in a pre-registration, **not** knobs to turn until the gate passes —
picking the base set that makes PaySim accept is the outer-loop selection this
framework exists to prevent. So the study stays un-pre-registered until that
design is decided, and this check is recorded as the reason.

### PaySim discovery study (2026-08-21) — H1 SUPPORTED: the loop rediscovers the balance-error signal

The feasibility check above named the fix and pre-registered it
(`experiments/paysim_discovery_prereg.md`, owner-approved, ranked optional): keep
the balance columns in the frame but take them OUT of the base, so a feature that
reconstructs the balance-error relationship has lift to add. Run once, five fresh
seeds (0–4), one holdout each. Config reproduces the feasibility run exactly
except the base set and holdout scoring:

```
python -m afd.cli --dataset paysim --sample-rows 1060000 \
    --base-cols paysim-core-nobalance --ops causal --purge-seconds 3600 \
    --evaluations 40 --patience 6 --seed <0..4>
```

Runs: `0e740fea230d 0`, `b8882cf68394 1`, `0e466055fa70 2`, `99177073de64 3`,
`39ef737cb588 4` (recorded because `manifest.json` does not store `--base-cols`;
these ids are the only repo record of which runs are the nobalance arm).

| seed | base AUC | with features | holdout Δ | accepted | balance-derived |
|---:|---:|---:|---:|---:|---:|
| 0 | 0.8976 | 0.9994 | +0.10175 | 29 | 27 |
| 1 | 0.8967 | 0.9989 | +0.10220 | 28 | 25 |
| 2 | 0.8971 | 0.9996 | +0.10247 | 22 | 22 |
| 3 | 0.8965 | 0.9991 | +0.10257 | 23 | 22 |
| 4 | 0.8992 | 0.9997 | +0.10042 | 29 | 22 |

**Verdict: H1 SUPPORTED.** Mean holdout gain **+0.10188, positive 5/5**, a
balance-derived feature accepted every seed (23.6 of them on average), and
**zero contamination** — `any_non_causal` is false and every accepted feature is
`severity: ok, max_frac_changed 0.0` on all five, so `--ops causal` held. Each
holdout was scored once (`holdout_uses = 1`). The accepted set contains direct
balance-difference reconstructions the feasibility draws never proposed —
`sub(newbalanceDest, amount)`, `sub(oldbalanceOrg, oldbalanceDest)`,
`abs(sub(newbalanceOrig, oldbalanceOrg))` — i.e. the loop found the balance-error
family, not just a balance ratio.

**The +0.10188 magnitude is a saturation artifact and carries no information.**
`with features` sits within 0.001 of a 1.0 ceiling on every seed, because
PaySim's balance-error fraud signature is near-deterministic. So the tight
spread (0.10042–0.10257) is **five seeds hitting the same ceiling, not five
seeds agreeing on a magnitude** — its sd must NOT be quoted as an invariant-9
precision estimate, and is not. The study answers a yes/no question — can the
sampler reach the balance-error family under a base that does not pre-encode it —
and the answer is yes; how *well* it found it is unmeasurable once the metric
saturates.

**The base is strong, not gutted.** `[step, type, amount]` already scores
**0.897 AUC** — PaySim fraud lives only in TRANSFER/CASH_OUT and tracks amount,
so `type` alone carries most of the base signal. The finding is therefore the
sharper one: a 0.897 baseline **still leaves the balance-error signal fully
undiscovered**, and the control sampler finds it unaided. "A weak base makes any
feature look good" would be the wrong reading.

**Feasibility's redundancy claim is now confirmed by intervention, not
inference.** The feasibility check measured that the balance-error identity adds
only a sub-band sliver *because `paysim-core` already contains the raw balances*.
Removing exactly those four columns from the base flipped the gate from **0
accepts to 22–29**. That is the causal test the feasibility run could only
reason toward.

**What this does and does not claim** (pre-reg, kept attached to the number). It
is a **discovery-capability** result: the sampler reaches the balance-error
family when it is not handed the answer pre-encoded. It is **not** deployment
value — a deployed PaySim model keeps the raw balances in its base and gets this
signal for free; this base is weakened only to make discovery the variable under
test. Still open, unchanged by a positive result: nothing here shows the LLM arm
helps on PaySim (the guidance text is disqualified from refereeing it anyway),
nor that discovery beats keeping the raw balances in a deployed base. The single-
dataset-plus-oracle threat is further lifted; the framework now has a second
fraud dataset on which the loop demonstrably discovers a known signal end to end.

## Item 12's three fixes: two are dead on arithmetic, and no run was needed

`experiments/gate_metric_premises.py`. **No model fits.** This is an audit, not
a pre-registration — where arithmetic settles a question, no run can overturn it.

It is the fourth time a roadmap item has named a remedy aimed at the wrong
quantity. Items 5, 6 and 16 were the others; item 16's `n_null` remedy could not
lower the bar at all, for the same kind of reason.

### Fix 3 — "score the queue with an expected-cost function" — is inert

Score a queue of k alerts with benefit b per true positive and cost c per false
one. With TP = k·precision and FP = k·(1 − precision):

    net = b·TP − c·FP = k · [ (b + c)·precision − c ]

**Net value is an affine function of precision@k.** The verdict is
`|delta_mean| / stderr(delta)`; an affine map scales numerator and denominator
by the same k(b + c), and the constant −k·c cancels in a difference. **snr is
identical for every b and c.** Measured deviation over 400 simulated paired
runs, four (b, c) pairs and three capacities: **1.3 × 10⁻¹³** — machine
precision.

The transform stays affine only while k is the same for the baseline and the
treatment fit. It is: `precision_at_capacity` sets k = ceil(capacity · n_val),
`n_val` comes from `fold.val_idx`, and a feature changes the width of X, never
the fold. That is asserted in the script rather than assumed.

An expected-cost function that also *chooses* the cut is a different statistic
and is not refuted. It is also not the fix that was named.

### Fix 2 — "raise n_seeds for the precision reading only" — has a false premise

The stated reason is "scoring is free once the fit exists". Scoring is free:
`_score_predictions` computes every metric from one prediction vector, which is
what lets a run be read as AUC and as precision without being run twice. But
`n_seeds` does not control scoring. It controls fits, exactly linearly —
measured at 6, 18 and 36 fits for n_seeds of 1, 3 and 6, a flat 6 fits per seed.
Fits are the scarce resource, so this fix costs the thing the whole exercise is
trying to save.

### Fix 1 — averaging over capacities — survives the arithmetic, small effect

Averaging precision over a range of capacities is not an affine map of precision
at any one of them, so it can move snr. Whether it moves it **enough** was
expected to cost fits — but most of it is readable off disk, because every
harness fit already stored precision@{0.5,1,2}pct per fold
(`experiments/precision_averaging_audit.py`, free, 3902 oracle features).

**The expectation going in was wrong, and cheaply so.** The three capacities are
nested prefixes of one ranking, so the LEVELS are highly correlated and averaging
them looked inert — the family the other two fixes died in. But the gate reads
the DELTAS, and a feature reshuffles which rows sit at each cut differently, so
the per-fold delta correlation is only **rho = 0.20**. Averaging three
weakly-correlated estimators cuts the per-fold sd by **32%**, not a few percent.
So arithmetic does not kill this fix.

**But the sd cut is not the gate.** A gate improves only if signal/noise
separation improves, and averaging lifts both. On the recorded features the
median precision@1pct snr rises **+22%** on the 700 accepted (signal) features
and **+15%** on the 3202 rejected (near-null) ones — so the net separation
improves only **~6%** (signal-to-null snr ratio 1.63 → 1.74). The effect is
real, not inert, but small: item 12's standing verdict is that the precision band
is *wider than the effect it judges*, and a 6% separation gain is unlikely to
close a multiplicative gap.

**The "band measurement would settle it" sentence that stood here was naming the
wrong measurement, and the correction is the result of this pass (2026-08-16).**
Two facts kill that plan before it spends a fit. First, the off-disk route that
made the audit free does **not** extend to the null band: item 18's stored null
pool (`fold_false_accept_check.json`) kept only the scalar AUC `delta_mean` per
null, not precision@k per fold, so a null band for the averaged metric needs a
fresh pool of fits. Second, and decisive: under the `mean_plus_3sd` estimator the
false-accept rate is **scale-free** — it is set by the shape of the null
distribution, not its width (item 18's own finding, DESIGN Part 3). Averaging's
whole effect is a 32% cut in per-fold *sd*, i.e. scale, so it **cannot show up as
a lower false-accept rate at all**. A band-measurement pre-registration written
against false-accept would fix a bar for a quantity the change cannot move — the
same wrong-quantity error items 5, 6, 16 and item 12's own first two fixes made.

What averaging actually buys is **power at a matched false-accept rate** (the +6%
separation), and measuring that needs a *signal arm* beside the null arm, matched
on a rate defined in advance. So item 12's standing verdict is unchanged, and its
successor needs that different endpoint specified before any fit — not the null
band this text used to name. **Not run, and deliberately: the fits would answer
the wrong question.**

So item 12 does **not** close three-for-three. Two fixes are refuted on
arithmetic; the third survives the free audit as a small effect of unresolved
sufficiency.

### What this does not license

Two replacements suggested themselves while the refutations were being written:
an expected-cost function with a chosen cut, and precision averaged over
resampled validation rows within a fit. **Both are mine, and neither was named
before the result.** Substituting them and calling it "item 12's fixes tested"
would be the item 19 shape — the surviving candidates chosen after seeing which
ones the arithmetic killed. They are recorded as proposals for a successor with
its own pre-registration, not as work in hand.

The question behind item 12 — *does AUC give credit for ranking no one acts
on?* — is still open, and the honest position is that two of the three routes to
answering it were never routes at all.

## afd against OpenFE: the pre-registered verdict is a win, and it is weak evidence

Item 11, pre-registered at `453e94b`. Twelve oracle seeds, 120k rows, one
holdout per seed served to a declared arm set, OpenFE given exactly as many
features as afd accepted on that seed.

| | Mean | sd | Positive | t vs 0 |
|---|---:|---:|---:|---:|
| **afd** gain over base | **+0.03199** | 0.01833 | **12 / 12** | +6.05 |
| **OpenFE** gain over base | **−0.00175** | 0.00133 | **1 / 12** | −4.55 |

Paired difference **+0.03374**, se 0.00547, **t = 6.17**. Against the
pre-registered bar of t > 2 the verdict is **afd beats OpenFE**, and afd's
+0.03199 sits right on the measured oracle headline of +0.03299, which is the
reassuring part: the comparison rig reproduces the number the framework gets on
its own.

### Why this is not the result it looks like

**OpenFE is negative on 11 of 12 seeds, significantly so (t = −4.55).** A
well-regarded tool that cannot beat its own baseline is far more likely to be
mis-driven than bad, and the thing driving it is mine. Read this row as a
finding about the harness around OpenFE, not about OpenFE.

**The paired sd is 0.01895 against afd's own sd of 0.01833.** OpenFE
contributes essentially no variance because it sits flat near zero, so
"t = 6.17" is arithmetically almost the same statement as "afd beats base at
t = 6.05" — which was already known. The comparison adds one fact: **OpenFE's
top-k, as configured here, delivered nothing.** It does not establish a ranking
between two working methods.

The most likely cause is the budget rule. OpenFE enumerates ~1200 candidates
and ranks them; this design hands it the top **4 to 11**, because that is what
afd accepted. Equal delivered feature count was chosen before any number was
seen and it is defensible — it is what a team receives — but it may be far
inside OpenFE's operating range. That is a limitation of the question asked,
not a defect in the answer.

### What can and cannot be said

* **Can:** on a planted-signal oracle, at equal delivered feature count, this
  framework's accepted features carry the signal and OpenFE's top-k did not.
* **Cannot:** that this framework is better than OpenFE. One dataset, one
  budget definition, and a baseline arm that underperformed its own published
  behaviour badly enough to suspect the wiring.
* **Cannot:** anything about IEEE-CIS, which is the harder test and was not
  run. The oracle's signal is DSL-expressible by construction, which is a real
  advantage to afd and was stated in the pre-registration before the result.

`k` correlates with afd's gain at r = 0.54, so seeds where the loop accepted
more also gained more — consistent with the r = 0.91 key-selection story rather
than with feature count driving the result on its own.

### Why OpenFE lost: not my budget rule, and not a wiring bug

Three checks, run *after* the result and allowed for one specific reason —
**each could only weaken my own claim.** Choosing an analysis that helps you is
selection; one whose outcomes are neutral or damaging is not. That asymmetry is
the justification and not a general licence. Run on **fresh seeds**, because
seeds 0–11 had already spent their holdout and `take_holdout_for` guards one
process, not my judgement.

**1. The top-k budget rule is refuted.** Giving OpenFE 50 features instead of
afd's 4–12 makes it *worse*: −0.00312 against −0.00137, 0 of 3 seeds positive.
Starvation was the obvious explanation and it is wrong.

**2. Row alignment is correct.** `transform` preserves the pandas index on both
blocks and `TransactionAmt` comes back identical, so the features are not
scrambled — which would have produced exactly this "slightly negative
everywhere" signature.

**3. The real reason is structural, and it indicts the benchmark.** OpenFE's
top-ranked features on this frame, seed 20:

    (TransactionAmt/card_id)   freq(card_id)      (TransactionAmt+C3)
    (card_id*addr_id)          (noise_3*noise_7)  (noise_12/C1)
    (TransactionAmt-card_id)   (noise_14/C4)      (noise_0/noise_4)

Two things stand out. **`TransactionDT` never appears at all** — OpenFE has no
notion of row order, so `time_since_prev_by(TransactionDT, card_id)` and
`hour_of(TransactionDT)`, two of the four planted terms, are outside what it
can express. And it does arithmetic on `card_id`, a 3000-level identifier,
dividing and multiplying by a category code. `freq(card_id)` is a genuine hit
close to the planted velocity term, so the tool is not blind — it is
handicapped by the shape of this problem.

**That reframes the result rather than rescuing it.** The oracle is a
fraud-shaped benchmark whose signal is temporal and entity-sequential. A
general-purpose AutoFE tool with no time ordering cannot reach half of it. So
+0.03374 measures "this benchmark suits a fraud-specialised DSL and not a
general one" at least as much as it measures either tool's quality — which is
what the pre-registration warned about in advance, in the section headed *what
this cannot show*.

**The honest comparison is IEEE-CIS**, where the signal was not planted by us
and no one chose it to suit a DSL. That is the open half of item 11, and it
needs its own design because OpenFE has no causality constraint.

### The IEEE half is feasible after all — at 30k rows, and OpenFE is a real competitor there

The first attempt drove memory to zero on the full 120k frame (431 columns,
92,665 pairs). At the reduced symmetric 40-column schema (`IEEE_CORE` + 8
card/addr keys, 780 pairs) OpenFE still OOM'd at 60k rows under a 2.5 GB cap.
**At 30k rows it completes: 1998 candidates, 215s, peak RSS 2.56 GB**
(`experiments/ieee_openfe_feasibility.py`, capped run). Memory scales with rows,
so 30k is the working size on this 14 GB machine.

And OpenFE's top features on IEEE are **nothing like** its crippled oracle
showing:

    (C1/C14)   (card1*addr1)   CombineThenFreq(card6,C10)
    GroupByThenRank(C1,ProductCD)   (D2+card5)   (card2*addr1)

`card1*addr1`, `CombineThenFreq`, `GroupByThenRank` are genuine UID-style
aggregations — the family the best hand-built IEEE features live in. On IEEE,
OpenFE is a real competitor, not a benchmark victim. **So the IEEE comparison is
the one worth running, and it is now runnable.**

Two things it must handle, and why it is not run here: OpenFE builds whole-frame,
non-causal statistics, so a fair comparison either restricts it to a
development-fitted transform (as the feasibility harness does) or compares it
against afd `--ops all` rather than `--ops causal` — and either choice needs
stating in a pre-registration before the run.

**Built, smoke-tested, and stopped at three design forks** — the runner is
`experiments/baseline_compare_ieee.py`, and its smoke tests (seed 0, no endpoint
read) surfaced difficulties beyond feasibility:

  * **Row count fights the temporal folds.** 30k IEEE rows span 7.8 days and the
    1-day purge starves the first fold (768 train rows); 60k spans 14.9 days and
    the folds are healthy, but 60k is at or over OpenFE's memory ceiling here.
  * **The random planner finds almost nothing on reduced IEEE.** At 60k on the
    40-column schema, `--ops all`, 40 evaluations, afd's template planner
    accepted **zero** features — real IEEE signal is subtle and random
    type-correct sampling rarely clears the gate. Both arms collapse onto base,
    and OpenFE is starved because its feature count is tied to afd's.

The three forks — shrink the purge (changes a leakage guarantee), give OpenFE a
fixed k (drops equal-count fairness), or accept the comparison is out of reach on
this machine — are an owner decision, not something to hack through unattended.
The smoke tests did their job: they caught this before a flawed one-shot was
committed.

### Fork B was run, and the IEEE comparison is infeasible — for a deeper reason than memory

The owner chose fork B: **afd `--ops causal` vs OpenFE whole-frame, fixed k=20,
60k rows** (pre-registered `8a49a4a`). The op-class asymmetry favours OpenFE on
purpose — it may build features that see the row's future, which afd cannot.
Four analysis seeds (seed 0 dropped: a stale process wrote it in the old schema,
and re-reading its holdout under two configs is a double look):

| | gain over base | avg k |
|---|---:|---:|
| afd (causal) | −0.00036 ± 0.00071 | **0.25** |
| OpenFE (whole-frame) | +0.00022 ± 0.00145 | 20.0 |

Paired **t = −0.75 — unresolved**, and both arms sit at zero. **Neither tool
finds signal on 60k IEEE.**

The diagnosis is the finding, and it is not about OpenFE's memory (solved at
60k): **afd's discovery loop and OpenFE have no overlapping working row count.**
afd's random planner clears its per-run noise band only with enough rows — the
deployable +0.00537 needed 120k — and at 60k it accepts 0.25 features per run
and patience-halts. `--ops causal` did not change this, so it is the row count,
not the op class. But 120k is exactly where OpenFE OOMs. There is no size on
this 14 GB machine where both work: 60k (both run, afd finds nothing) and 120k
(afd works, OpenFE dies) do not meet.

**So the same-machine IEEE comparison is out of reach** — not abandoned for
convenience, but shown infeasible by running the fork the owner chose. A machine
with more memory (OpenFE at 120k) or a genuinely lighter external baseline would
reopen it. **This is where item 11 rests.**

**Correction (2026-08-21), two of the sentences above are now wrong.** A probe of
the reduced-schema lever (`experiments/item11_openfe_120k_probe.md`, no holdout)
found: OpenFE **does** run at 120k on the symmetric 40-column schema — 6.85 GB at
n_jobs=1 — so "120k is exactly where OpenFE OOMs" holds only for the *whole* frame,
not this schema. And "a machine with more memory would reopen it" no longer
follows: on that same 40-column schema afd accepts **0 features at 120k** (two
throwaway seeds, band ~0.002), so the missing overlap is in **column space** —
OpenFE holds 40 columns and afd finds nothing in them; afd needs 431 and OpenFE
cannot hold them. More memory buys whole-frame OpenFE but does not make afd's
signal survive a schema OpenFE can hold. See Part 4 item 11 and the probe note.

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

5. ~~**[review] Screening runs on 50k rows, evaluation on 150k.**~~ **Measured;
   not worth fixing.** The discrepancy is real and negligible: 1.53% of
   `CONSTANT` rejections on the oracle (7 of 457, mostly near-unique composite
   keys that are waste anyway) and a *net* 1 candidate in 881 on IEEE, where 5
   rescues are offset by 4 features that pass the 50k screen and are degenerate
   at full size. It cannot be the cause of a zero-acceptance run. A full-size
   screen costs +9% wall-clock. On IEEE the mechanism is also not the one this
   item named — the rescued features are `round_to(V…)` terms caught by
   non-stationarity in a time-contiguous leading slice, not group keys.
   `execute_sample_rows` stays at 50k. See Part 3.
6. ~~**Fix the recovery metric.**~~ **Done, and it changed nothing.** Rank
   correlation with one-to-one bipartite matching is in `recovery_report`, and
   `[review]`'s warning about needing an assignment was right — three of four
   planted features correlate with each other. But re-scoring four recorded
   oracle runs gives results identical to string matching, and the reason this
   item was raised — that `mean_by` was the same mechanism as
   `ratio_to_mean_by` — is false at |rho| = 0.001. Kept as a correctness
   improvement with no measured effect. See Part 3.

## Medium

7. ~~**[review] The noise band is a quantile of 8 points with no uncertainty of
   its own.**~~ **Measured; reporting fixed, gate untouched.** The bar has
   CV = 0.21, a 95% interval spanning 2.5×, and admits **14.6% of held-out
   nulls** — "0.95 quantile" names the estimator, not the false-accept rate.
   The one-null-above-the-band effect is an artefact of numpy's interpolation
   at n=8 and is true of every run ever made, not of the precision experiment.
   `noise_band_ci` is now reported beside the band. No oracle accept flips. See
   Part 3.

13. ~~**Choose a noise-band estimator, on a held-out configuration.**~~
    **Done; negative.** Pre-registered at `e7a8092`, run once. The rule
    returned KEEP `quantile_0.95` because *no* candidate satisfied the
    constraint — the incumbent included. The false-accept ranking replicated
    on IEEE (0.146 / 0.122 / 0.082 / 0.031 against the oracle's 0.146 / 0.118
    / 0.072 / 0.020), so the estimators are well ordered; the decision rule was
    the broken part. Not re-run. See Part 3.

14. ~~**Fix item 13's rule, then re-decide the estimator.**~~ **Done; the
    gate changed.** Pre-registered at `37de0c1`, run once, rule returned ADOPT.
    `mean_plus_3sd` is now the default: IEEE false-accept 0.146 -> 0.031,
    expected recall 0.829 -> 0.790 over ten held-out seeds, against a 10%
    allowance. **All earlier numbers used the old bar and are not comparable.**
    See Part 3.

15. ~~**Re-measure the headline numbers under the new gate.**~~ **Done.**
    IEEE causal **+0.00537 ± 0.00549** (4/5 positive, 1 zero-acceptance run,
    0 contaminated); oracle plain **+0.03299 ± 0.01642** (26/26 positive).
    Neither differs resolvably from its pre-change value (t = 0.27 and −0.73),
    so the gate change did not measurably move the end-to-end result either
    way. Accepted features on IEEE fell 30 → 17 across the arm. Item 10
    re-costed at 17 seeds per arm. See Part 3.

16. ~~**Raise `n_null`, or otherwise lower the noise floor.**~~ **Done as
    analysis; the premise was wrong.** `n_null` cannot lower the bar, only
    steady it — the bar measures a spread that more nulls estimate rather than
    shrink. Only more fits lower it, and folds beat seeds badly per unit of
    compute: the fold-systematic component is 53% of the variance, so more
    seeds asymptote at 0.88x for unbounded cost, while 6 folds x 3 seeds
    predicts 0.71x at 2x the fits. Free, from recorded fold scores. See Part 3.

17. ~~**Test 6 folds x 3 seeds against 3 x 3.**~~ **Done.** Bar ratio
    **0.782** (predicted A 0.707, B 0.765 — B closer), expected recall
    **0.792 -> 0.890** at 2x the fits, planted deltas unchanged. Item 16's
    losing condition (>0.95) not met, so the decomposition stands as a guide —
    but between-fold variance rose 1.80x, which neither model predicted, and
    the model does not reproduce 0.782 from its own observed components (it
    gives 0.944). Useful heuristic, not a validated mechanism. Also corrected:
    `n_folds` does NOT move the holdout boundary, contrary to what this item
    said when opened. See Part 3.

18. ~~**Measure the false-accept rate at 6 folds, then decide whether to
    adopt.**~~ **Done; KEEP 3 folds.** False-accept 0.0448 -> 0.0580 and null
    skew +0.882 -> +1.060, so the recall gain is NOT free — the null
    distribution is heavier-tailed and a mean-plus-sd bar sits relatively lower
    in it, refuting the scale-equivariance argument. The pre-registered
    absolute constraint (<= 0.05) failed at 0.0580, but the 0.05 threshold sits
    inside that estimate's 95% CI (0.0439-0.0722), so the design could not
    resolve its own bar. Verdict stands, reading is *unresolved*. See Part 3.

19. **Re-decide the fold count with a relative rule.** ~~Costed at 23 seeds.~~
    **DEFERRED, and the reason is the finding.** I opened this item hours after
    item 18 returned KEEP, and did not notice what I was proposing.

    Item 18 pre-registered **two** constraints. The absolute one failed
    (0.0580 against 0.05). **The relative one passed** (0.0580 <= 1.5 x 0.0448
    = 0.0672). So "re-decide with a relative rule" is not a new experiment. It
    is dropping the constraint that failed and keeping the constraint that
    passed, and the verdict is close to determined before any seed is spent —
    the observed ratio is 1.29 against a bar of 1.5, and more seeds tighten it
    *under* the bar, not over.

    That is choosing the rule after seeing which rule the data satisfies. It is
    the exact outer-loop failure PROTOCOL.md exists to prevent, it would have
    produced a clean-looking pre-registration and a real number, and no test in
    this repository would have caught it. **The pattern to recognise: a
    successor item that narrows the previous item's rule to the part that
    passed.**

    Running this needs one of two things, not more seeds:
    * **owner sign-off**, with the above stated plainly — the fold count is
      genuinely worth 12 points of recall and the owner may judge the cost
      acceptable; or
    * **a different endpoint that was not chosen after the fact** — for
      example expected true accepts minus expected junk accepts per run, which
      prices recall and false accepts against each other instead of gating on
      either alone. It has the same problem in weaker form, so it needs to be
      argued before it is run, not after.

    `n_folds` stays at 3 in the meantime. That is the incumbent, and no
    measurement has displaced it.

    **CLOSED 2026-08-16 (owner decision): 3 folds stands, item not reopened.**
    The tradeoff is fully measured — +12% oracle recall at 6 folds, bought with a
    heavier-tailed null and a false-accept rate rising 0.0448 → 0.0580 (item 18).
    Neither valid route to run item 19 is worth a fold-count tweak: owner sign-off
    to *spend* recall was declined, and inventing the "expected true minus junk
    accepts" endpoint just to reopen a settled tradeoff is effort chasing a knob
    whose incumbent already wins on the false-accept axis. The question is not
    live; `n_folds = 3` is the decision.
12. ~~**Make precision at capacity usable as a gate.**~~ **CLOSED — AUC stays the gate (see below).** It is measured but cannot
    decide, because its noise band is wider than the effects it judges (see
    Part 3). Three candidate fixes were named here. **Two are now dead on
    arithmetic, at no cost in fits** (`experiments/gate_metric_premises.py`):

    * ~~score the queue with an expected-cost function rather than a hard
      cut~~ — **inert.** At a fixed cut, net value is an affine map of
      precision@k, so snr is identical for every benefit/cost pair. Measured
      deviation 1.3e-13.
    * ~~raise n_seeds for the precision reading only, since scoring is free
      once the fit exists~~ — **false premise.** Scoring is free; `n_seeds`
      buys fits, exactly linearly, and fits are the scarce resource.
    * **average precision over a range of capacities** — **survives the free
      audit, small effect** (`experiments/precision_averaging_audit.py`). The
      capacity *deltas* correlate at only rho = 0.20 (not the high value nesting
      suggested), so averaging cuts the per-fold sd 32% — but it lifts signal snr
      +22% and near-null +15%, a net separation gain of ~6%. Not inert, but small
      against a band wider than the effect. The "band measurement on null fits
      would settle it" plan **named the wrong quantity** and is retracted in Part
      3: under `mean_plus_3sd` false-accept is scale-free, so a 32% sd cut cannot
      move it; the endpoint would have to be power at matched false-accept, a
      different design with a signal arm.

    Do not tune the capacity until one of these passes the oracle — picking the
    k that makes the gate look good is the outer-loop version of the selection
    effect this framework exists to prevent.

    **A successor must not quietly substitute.** Two replacements suggested
    themselves while the refutations were being written — a cost function that
    chooses its own cut, and precision averaged over resampled validation rows
    within a fit. Both were thought of *after* seeing which candidates the
    arithmetic killed, so a successor testing them is a new proposal needing
    its own pre-registration, not a continuation of this item.

    **CLOSED 2026-08-16 (owner decision): AUC stays the gate; item not reopened.**
    Three fixes are exhausted — two dead on arithmetic, the third a real but ~6%
    effect that changes no decision (AUC already gates well and is simpler), and
    whose only clean test needs a fresh endpoint and a signal arm. The precision
    metric is too noisy to gate, full stop. **The question underneath it survives
    the closure — does AUC credit ranking no one acts on? — but this metric
    cannot answer it, so it stays open as a question, not as this item.**
8. ~~**Control-arm coverage.** A cardinality-aware prior over group keys.~~
   **Done and unresolved.** Built, pre-registered and run at 26 seeds per arm.
   sd ratio 0.829 against a bar of 0.67 (p = 0.18) — not a pass, and the
   design cannot call it a refutation either. The prior moves budget onto
   decoy keys of the same cardinality, so it finds the *class* of useful keys
   without picking the one carrying signal. `--key-prior` stays in the code,
   off by default, with the result in Part 3. **Not re-tuned: one shot per
   pre-registration.**

   Two things came out of it that outlive the prior. The premise the item was
   written on ("the sampler wastes budget on near-unique group keys") was
   false and is corrected in Part 3. And the r = 0.91 key-selection model now
   has a successful advance prediction behind it, which makes future sampler
   changes costable for free — see below.

   What is still open, and is the honest next version of this item: the prior
   ranks keys by *shape* alone. Ranking them by shape plus a target-free
   measure of within-key structure — how much of a numeric column's variance
   is between-key rather than within-key — would distinguish `card_id` from a
   decoy, and would still never touch the target.

   **Premise-check (2026-08-15), free** (`experiments/within_key_structure_
   premise.py`, no fits, no holdout). The statistic is the max over numeric
   columns of the one-way ICC (between-key variance ÷ total variance) under each
   candidate key. **The raw ICC is the WRONG statistic, and its failure is the
   same one `key_prior_weight`'s first version made** — it is confounded with
   cardinality. A random grouping into `k` levels over `n` rows carries
   E[ICC] = (k−1)/(n−1) by sampling alone, so raw ICC rises with cardinality for
   pure-noise keys and a unique key floors at 1.0. Measured over 8 seeds:

   | key | levels | RAW ICC | NULL-ADJUSTED ICC |
   |---|---:|---:|---:|
   | `card_id` (real) | 3000 | 0.6814 | **0.6732 ± 0.0121** |
   | `dkey_0/1/2` (decoys) | 3000 | ~0.0260 | ~0.0010 |
   | `addr_id` (real) | 66 | 0.0007 | 0.0002 |
   | `nukey70` (noise) | 84000 | 0.7038 | 0.0125 |
   | `nukey` (noise, unique) | 120000 | **1.0000** | **0.0000** |

   Raw ICC ranks the meaningless per-row `nukey` (1.0000) and `nukey70` (0.7038)
   **above** `card_id` (0.6814) — it would promote precisely the near-unique
   waste the key prior exists to suppress, which is the oracle's real waste class
   (`day_offset(TransactionDT, <continuous>)`). The **null-adjusted** form
   `(ICC − null)/(1 − null)`, `null = (k−1)/(n−1)`, subtracts that floor: it
   leaves `card_id` at 0.673 and sends every noise key, at any cardinality, to
   ~0. On the adjusted statistic `card_id` sits ~4600 decoy-sd above the null and
   the unique key is correctly demoted to 0. **The premise holds for the adjusted
   statistic, not the raw one** — and it reads `TransactionAmt`, never the
   target. (This correction is why the first commit of this paragraph, which
   quoted raw ICC and had not tested a near-unique key, was wrong in the same way
   the PaySim balance-error claim was: a plausible statistic, not the measured
   one.)

   **The check states the limit, so it is not discovered later.** `addr_id`
   reads as null on both forms. It is a real signal-bearing key (the velocity
   term `count_by(combine(card_id, addr_id))`), but its signal lives in event
   co-occurrence, not the level of a numeric column, so an ICC-over-numerics
   prior finds *amount* keys and misses *velocity* keys.

   This green-lights a pre-registration, it does not substitute for one: the
   check shows the adjusted statistic ranks the key, not that a prior built on it
   lifts end-to-end recall or cuts the between-seed sd (item 8's actual, unmet
   endpoint). The weighting is additive, `weight × (1 + β·ICC_adj)` with β
   fixed in advance, so a real key with ~zero adjusted structure (`addr_id`) is
   not zeroed.

   **Free costing (2026-08-15), β = 4.0 fixed in advance — FREE KILL, no fits
   spent** (`experiments/within_key_structure_costing.py`). The same cheap
   predictor item 8 used: `predicted_sd_ratio = sqrt(0.83·mention_sd_ratio² +
   0.17)` from the r = 0.91 delta↔mention link, bar ≤ 0.67, decided before the
   number was read. 120 seeds × 30 proposals, oracle + 3 decoys:

   | arm | card_id mentions | decoy mentions | near-unique share |
   |---|---:|---:|---:|
   | control (no prior) | 7.28 ± 4.23 | 20.38 | 0.199 |
   | card (cardinality) | 4.72 ± 2.83 | 13.67 | 0.093 |
   | **struct** | **13.44 ± 6.00** | **12.00** | 0.146 |

   The prior does what the premise promised on the axis the premise named: it
   **concentrates budget on `card_id`** (mentions 7.28 → 13.44) and **cuts the
   decoys** (20.38 → 12.00) — the discrimination item 8's cardinality prior never
   had (that arm *lowers* `card_id` to 4.72 and cannot separate it from decoys).

   But it **fails item 8's endpoint**, which is between-seed sd *reduction*: the
   sd of `card_id` mentions rises 4.23 → 6.00, `mention_sd_ratio` 1.418, so
   **predicted holdout sd ratio 1.356 — it would widen the spread, not cut it.**
   The mechanism is general and worth carrying forward: a multiplicative
   reweight lifts the mean and the variance together, so *any* prior of this
   shape is a poor bet for a variance endpoint, ICC or not. (The `card` arm here
   predicts 0.736 — consistent with item 8's 0.801, not the same measurement:
   different seed count and different mention counts.)

   Two honest costs, both measured not asserted. The additive form I chose to
   protect `addr_id` has a price: near-unique share is **worse** under struct
   (0.146) than under cardinality-only (0.093), because a high-ICC key wins back
   weight `key_prior_weight` had correctly discounted. And item 8's sd endpoint
   was itself chosen to unblock item 10 — which is now resolved independently
   (the matched-k run above), so a *mean-recall* endpoint is a different, open
   question. It is **not** predicted favorable here: the same table shows the
   near-unique regression, which a mean endpoint would pay for. No successor is
   named: cap-the-boost, rank weighting and β sweeps were all visible only after
   this result, and proposing from a residual is the pattern this file warns
   against. Recorded as a kill; the code stays (off by default), the fits are
   unspent.
9. **[review] DSL gaps.** ~~No rolling windows~~ **— built and measured;
   UNRESOLVED, and they stay out of the default op set.** Five bounded-lookback
   ops exist in `afd/dsl.py` and are withheld by `exclude_ops=WINDOW_OPS` in the
   CLI. At proposal level over 60 seeds the five-signal hit rate went 0.357 →
   0.383, t = 1.05 against a bar of 2. Dilution of the four original signals is
   not detectable (ratio 0.972, t = −0.45); what binds is that the sampler
   proposes the window signal in only 11 runs of 60. 14.0% of proposals reach
   the family and then scatter over 27.9 distinct forms per run, because each op
   carries a four-value window size.
   n = 60 was chosen because proposals are free rather than from a power
   calculation; +0.027 needs 218. See Part 3.

   A successor must state its change *before* running, since both obvious ones
   — fewer window sizes, more seeds — were visible only after the result. **Not
   re-run.** Adoption would also oblige an end-to-end headline re-measurement,
   which no proposal-level number can stand in for.

   **The "more seeds" successor was pre-registered and RUN 2026-08-22 — still
   UNRESOLVED at the powered n, and the n=60 pilot was optimistic.**
   `window_ops_218_prereg.md` fixed n=218 (the item's own number) before running,
   everything else identical, read once. Result over 218 seeds: five-signal hit
   rate **A 0.357 / B 0.368, paired +0.011, t = 0.84** — the gap *shrank* from the
   n=60 pilot's +0.026, not grew (arm A identical at 0.357; arm B fell 0.383 →
   0.368 as the extra 158 seeds pulled it down). So "+0.027 needs 218" was a
   projection off an underpowered pilot, and the true proposal-level effect is
   both smaller and unresolved at proper power. The VETO passes (four-signal ratio
   **0.943**, right on the 0.92 dilution prediction), and the window burst signal
   is reached in only **15.6%** of arm-B runs — the four-value window size still
   scatters the family. **The window ops stay withheld, now on a properly-powered
   basis rather than a noisy null.** The "fewer window sizes" branch is a separate
   successor needing its own pre-registration; it is not opened. See
   `window_ops_check_n218.json`.

   **Quantile binning — built, measured, withheld (2026-08-15).** `qbin(x, k)`
   buckets a numeric column into k quantile bands and returns it AS A CATEGORICAL,
   so a continuous column can finally be a group key (`count_by(qbin(amount, 4))`)
   instead of only a value a tree re-splits. It is in `afd/dsl.py`, in
   `WITHHELD_OPS` beside the window family, excluded by the CLI, non-causal (the
   bin edges are whole-column quantiles). k is **two** values [4, 10], not the
   four the window ops carried — item 9's own record is that four sizes scattered
   the family over 27.9 forms per run and it never resolved.

   **The oracle can measure whether qbin hurts, not whether it helps, and that
   asymmetry is half the result.** All four planted oracle signals live in an
   existing categorical key; none needs a continuous column banded. So the free
   proposal-level check (`experiments/qbin_dilution_check.py`, 60 seeds) is
   one-sided: dilution of the four signals is undetectable (**ratio 0.991, t =
   −0.30** against a veto bar of 0.85) and qbin is reachable (8.5% of proposals),
   so it is **safe to carry withheld** — but its value needs a dataset whose
   signal is "which amount/hour band," which the oracle is not. Same landing as
   the window ops: cheap, reachable, value unresolved here. Adoption obliges a
   headline re-measurement. 9 tests gate the binning and the withholding.

   Still open and untouched: **no string operations** — deferred deliberately.
   The oracle's and IEEE's categoricals are integer-coded ids, so a string op
   (prefix, length, hash-bucket) has no column it could bite on; PaySim's account
   ids are the only string-ish keys and it is not obvious a domain-free string
   primitive helps there. Better added when a dataset motivates a specific one
   than built untestable now.

### The domain-knowledge prompt is not mine to write (2026-08-15)

The owner's standing direction is domain knowledge in the op set and the planner
prompt. The op-set half is being done (fraud-shaped op *families*, domain-free
primitives like `qbin`). **The prompt half is blocked by a structural conflict,
not a technical one, and it is worth stating plainly.**

`LLMPlanner`'s prompt (`_PROMPT` in `afd/agents/planner.py`) is domain-generic
today — it names "fraud detection" but carries no guidance on what features
matter. Adding that guidance is exactly what the owner asked for, and the line
CLAUDE.md draws is "aggregations over an entity key matter in fraud" (allowed)
vs "use `card1 + addr1`" (not). But every item in the wide band between them —
"velocity matters," "amount normalised by a card's own history matters,"
"recency matters" — is a paraphrase of the oracle's four planted terms, which
**this session knows verbatim** from reading `synthetic.py`. A contaminated
author cannot write the domain prompt *and* certify it is not reciting the answer
key; the wording is not the risk, the authorship is. It is the same conflict that
made `AgentBridgeClient` necessary for the LLM arm.

So this is left for the **owner** to write the domain text, or to approve text
written by an uncontaminated agent — put to them as a question, not shipped as a
patch. Recorded here so the direction is not silently dropped.

**Owner decision 2026-08-16: approved the uncontaminated-agent route; built and
pre-registered, NOT run** *(as of this date — it was run next; see RESULT below,
then RETRACTED, then the CORRECTED v2 verdict that stands)*. The pieces now exist:

- **Plumbing.** `LLMPlanner.domain_guidance` splices a domain block into the
  prompt. Empty by default → a **byte-identical** prompt to item 10's arm, gated
  by `tests/test_domain_prompt.py` so item 10's numbers stay a valid control. The
  text is placed verbatim; the planner never edits or selects from it.
- **The text, authored uncontaminated.** `experiments/domain_guidance_v1.txt`,
  written by a cold sub-agent that made **0 tool uses** and never saw
  `synthetic.py` — provenance in the file header. General fraud principles
  (entity aggregation, velocity, recency, amount patterns), no dataset, no column,
  no recipe. A principle that aligns with a planted oracle signal is domain
  knowledge working, not recitation, *because the author never saw the answer*.
- **Pre-registration + runner.** `experiments/domain_arm_prereg.md` and
  `domain_arm.py`: `generic` vs `domain` at item 10's budget, fresh seeds 300–311,
  one holdout per seed, endpoint paired `domain − generic`, losing condition
  |t| < 2. Owner starts the run — the pre-reg reviewed before the fits, which item
  10's own was not.

**A reversal, stated because it was told to the owner the other way.** The plan
was "measure on real data, not the oracle." It is now **oracle-only.** On review
two bullets of the authored text name PaySim's own mechanisms ("expected versus
observed balances" is its balance-error signal; fan-in/fan-out is its mule
signal). This session has read both the text and the PaySim feasibility finding,
so it can no longer certify a PaySim study using this text is blind to PaySim's
answer — the text is **disqualified from refereeing PaySim.** IEEE is out too
(public solutions in training data). The oracle, which the text's author never
saw, is the one clean venue. The cold-author guarantee protects the oracle
measurement; it does not survive a referee who has read both text and answer.

**RESULT 2026-08-16 — RETRACTED 2026-08-17: the run is CONFOUNDED and its
conclusion is withdrawn.** What the 12-seed run (300–311) measured:

| arm | holdout gain over base | planted-signal recovery | features accepted |
|---|---:|---:|---:|
| generic (`domain_guidance=""`) | +0.05562 ± 0.00795 | 0.812 | 20.6 |
| domain | +0.03928 ± 0.00750 | 0.354 | 13.1 |

Paired `domain − generic` −0.01634, t = −16.55, 0/12. Written up first as "domain
guidance hurts, H1 refuted", with an over-elaboration mechanism. **That
conclusion does not hold, because the two arms were not independent.**

**The confound.** `experiments/llm_arm.py::_accepted_exprs` builds the memory
store from a `token` computed **once per seed** and passes it to **both arms**, so
generic and domain **share one `MemoryStore`** and run in sequence (generic
first). The store is the planner's "already tried — do NOT propose these again"
list. So the domain arm ran *second, forbidden from re-proposing every feature the
generic arm had just accepted* — including the plain planted-signal winners
(`cratio_to_mean_by(TransactionAmt, card_id)` and friends). It is confirmed in the
prompt files: `seed_303/ce55e61d….prompt` is the domain arm's first iteration and
its DO-NOT-PROPOSE list already contains the generic arm's accepts.

**The arithmetic that decides retract vs caveat** (`/tmp` scratch, no fits, on
`domain_arm.json`). Of the domain arm's 31 recovery misses across 12 seeds, **22
(71%) are signals the generic arm had already claimed** — exactly the ones the
shared store forbade — and the other 9 are signals *both* arms missed (shared
difficulty, not a guidance harm). The domain arm **never out-recovers generic on
any seed.** So there is **no clean evidence that the guidance itself lowered
recovery**: the domain<generic gap is substantially the order/forbid artifact, and
the "over-elaboration" story was largely the domain arm being pushed off the
simple forms the generic arm had claimed. The holdout-gain gap is driven by the
same mechanism. **Verdict withdrawn.** H1 is neither supported nor refuted here;
the experiment cannot separate guidance from arm order.

**What is NOT retracted, and why the damage is bounded.** Item 10 and the
matched-k follow-up use the same shared-store `_accepted_exprs`, but their first
arm is the **control `TemplatePlanner`, which IGNORES the memory digest** (random
type-correct sampling — its documented asymmetry). So control-first writes to the
store but reads nothing, and the LLM arm second is forbidden only from control's
*random* accepts — a mild handicap in the direction that makes the LLM's win
**conservative**, not inflated. Those results stand; this is a recorded note on
them, not a retraction. The order effect bites **only** where both arms read the
digest, which is the domain arm alone — that contrast is the whole finding.

**The fix** (done): `_accepted_exprs` now takes a per-arm store tag so each arm
gets an isolated `MemoryStore`, restoring the independence invariant 7 protects.
A corrected re-run is a fresh pre-registration and another 48-prompt marathon — 
**not run at the time of this retraction; the owner then signed off and it ran —
see CORRECTED RE-RUN (v2) below.**

Two earlier "disclosures" in this section were themselves wrong and are corrected:
- The claim **"prompt hashing is not stable across processes (set-iteration
  ordering)" was FALSE.** Verified: prompt rendering is byte-identical across
  `PYTHONHASHSEED` (`op_summary` is sorted, the schema is list-ordered), and the
  memory digest is byte-identical across processes given the same store. The
  re-run's "new" prompts were **genuinely different prompts** — diffing the files
  shows the generic arm's prompts were reused from cache and only the domain arm's
  later iteration differed (different memory state). There is no rendering bug.
- Seed 303's re-run: it was the **domain** arm that re-issued fresh prompts, not
  the generic arm — the earlier disclosure had the arms backwards.

**CORRECTED RE-RUN (v2, 2026-08-17): with independent arms, domain guidance makes
NO measurable difference — UNRESOLVED, as pre-registered.**
`experiments/domain_arm_v2_prereg.md`, fresh seeds 312–323, per-arm stores (the
fix), same budget and blinding, `domain_arm_v2.json`. The fix was verified live:
the domain arm's first prompt showed **0 candidates on record**, not the generic
arm's accepts.

| run | generic | domain | paired domain−generic | t | recovery gen / dom |
|---|---:|---:|---:|---:|---|
| v1 (shared store) | +0.05562 | +0.03928 | −0.01634 | **−16.55** | 0.81 / 0.35 |
| **v2 (independent)** | +0.05682 | +0.05680 | **−0.00001** | **−0.05** | 0.77 / 0.81 |

The two arms are statistically indistinguishable (t = −0.05, 5/12 positive), and
the domain arm's recovery (0.81) is now level with the generic arm's (0.77). So:

- **The v1 "domain guidance hurts, t = −16.55" was entirely a shared-memory
  artifact.** The corrected effect is zero.
- **The v1 interpretations built on it are also withdrawn** — the
  "over-elaboration mechanism" and the "oracle is a poor referee for breadth"
  claim. There is no breadth penalty; the domain arm is not handicapped once it
  is not forbidden from the generic arm's accepts.
- **The honest answer to the owner's question:** on this oracle, general fraud
  domain guidance in the prompt is **neutral** — it neither helps nor hurts the
  LLM planner at equal budget. This was the pre-registered *expected* outcome,
  since both arms are already the strong LLM planner and the guidance's general
  principles largely restate what that planner already does. Whether the guidance
  helps on data whose true signals are richer than the oracle's four remains
  unmeasurable with the available venues (IEEE training-contaminated, PaySim
  disqualified by the text). One shot; not re-run.

## The actual experiment

10. ~~**Run the LLM arm** against the control arm at equal evaluation budget.~~ **DONE — agentic route, no API key; see the banner below.**
    ~~**Unblocked, and costed: 17 seeds per arm.**~~

    **DONE 2026-08-10, and by a fourth route none of the analysis below
    foresaw — no API key, no hardware.** The owner identified that the LLM
    planner was always meant to be an **agent in the loop**, not an `anthropic`
    API client. `AgentBridgeClient` wires a cold sub-agent as the `client`
    `LLMPlanner` already accepts: the framework writes each prompt to a file and
    blocks, the sub-agent fulfils it from the file alone, and the orchestrating
    session routes without reading a prompt or a proposal (the blinding that
    makes route (b) below valid after all). Six oracle seeds (100–105) at equal
    budget: **agentic LLM +0.05321 vs control +0.01359, paired +0.03962, se
    0.00630, t = 6.29 → LLM beats control**, 6/6 positive, resolved at n = 6
    because the effect is large. The matched-k follow-up (2026-08-15, seeds
    200–211) then showed the edge is per-feature quality, not count: at equal k
    the LLM still wins, paired +0.02574, t = 3.88. Both in Part 3. Says nothing
    about IEEE (training-contamination) or a deployment budget.

    **Everything below is kept as what was true before the agentic route —
    the "17 seeds", the "three routes, two traps", the "stays blocked" close.
    It is the reasoning the owner's redirect overturned, not a live to-do.**

    The block was never that the variance was irreducible — it was that the
    variance was measured at n = 5, where the sd's own CI is 0.60x-2.87x. Under
    the current gate the plain oracle gives **+0.03299 ± 0.01642** at n = 26,
    and **17 seeds per arm** resolve half a whole run's gain (0.0165). At
    ~2.5 min a synthetic run that is about 45 minutes per arm. Unpaired: the
    arms correlate at −0.48.

    The 23-seed figure quoted before the gate change is superseded. It is kept
    in the item 8 and item 15 sections above as what was true then; the seed
    count fell because the target moved with the mean, not because anything got
    more precise.

    Item 8 did not deliver the variance reduction that was supposed to unblock
    this. It did not need to. See Part 3.

    Before running it: `pip install anthropic` and an API key are still
    required, and the run should be pre-registered like any other — what
    result would count as the LLM arm failing, written down first.

    ### Is there a route without an API key? Three, and two are traps.

    Asked by the owner on 2026-08-09. Checked rather than guessed.

    **(a) A local open-weights model.** No money, and arguably a *cleaner*
    test — a small model is far less likely to have memorised published
    IEEE-CIS solutions, which is a named threat to validity above. Blocked on
    hardware, not on principle: this machine has **no GPU, 12 CPU cores, 14 GB
    RAM with ~3 GB free**, and no inference tooling installed (no ollama, no
    llama.cpp, no torch). A 7B quantised model is ~5 GB. Item 10 needs roughly
    1,000 generations per arm; on CPU that is days, and it would compete for
    the memory that already had to be capped. **It also changes the claim** to
    "a 7B local model beats random sampling", which is a different and weaker
    result than the one this framework was built to test.

    **(b) Claude-in-the-session as the planner.** Free, available, and
    **invalid**. Whoever is reading this has read `afd/data/synthetic.py` and
    therefore knows the oracle's planted answer key verbatim, and IEEE-CIS
    solutions are public and in training data. That is recitation, which is
    precisely the threat listed under *Known threats to validity*, and it
    cannot be blinded away by an agent blinding itself. **This is the option
    that looks free and is not.** It would produce a number, the number would
    look good, and nothing in the run would show why it was worthless.

    **(c) Drop the LLM and test the mechanism underneath it.** The question
    beneath item 10 is whether *domain knowledge* in proposal generation beats
    type-correct random sampling at equal budget. A hand-written, fraud-shaped
    proposal prior is a free stand-in for that and runs tonight.

    **(c) does not answer item 10 and must not be labelled as it.** It is a
    different question with a different claim, and it needs its own item and
    its own pre-registration. Item 8 already tried a prior over group *keys*
    and came back unresolved; a prior over op families and templates is a
    different object, and its predecessor's result is a warning about the
    likely effect size, not a reason to skip the design.

    So: item 10 stays blocked, and the block is money plus hardware, not
    imagination.

    **[Superseded — the fourth route.** Route (b)'s "invalid" verdict was the
    right call for a session that *reads a prompt and answers it*, and the wrong
    frame for the problem. The agentic route keeps (b)'s recitation objection
    fully: the fulfilling sub-agent is cold and the orchestrator never reads a
    prompt or proposal, so no one who knows the answer key touches the loop. The
    block was a money-plus-hardware block on *one way of running an LLM*, not on
    the question. See the DONE banner at the top of this item and Part 3.]**
11. ~~**Integrate external baselines.**~~ **DONE — OpenFE both venues; the open half is CLOSED (see below).** The premise stands — without them this is
    internally valid and not comparable to published work. What was wrong was
    treating five tools as one job. **They have three different blockers, and
    only one of the five is actually runnable here.**

    | Baseline | State | Blocker |
    |---|---|---|
    | **OpenFE** | **installed, runs; oracle done, IEEE feasible at 30k rows** | none |
    | featuretools/DFS | blocked | imports `pkg_resources`, removed in setuptools 81+ |
    | AutoFeat | blocked | requires `numpy<2`, `pandas<3`; we run 2.5 / 3.0 |
    | CAAFE | blocked | needs an LLM API key — same money gate as item 10 |
    | LLM-FE | blocked | same |

    featuretools needs a setuptools downgrade; AutoFeat needs numpy and pandas
    downgraded, which would move every number in this file. Neither is worth
    doing unattended. Verified from package metadata and by importing, not
    assumed — the first two guesses about this environment (that the network
    was blocked, and that featuretools pinned `pandas<3`) were both wrong.

    **The design blocker is the holdout, and it is now handled.** N baselines
    means N holdout scorings, and `take_holdout` raises on the second. The
    guard as it stood did not stop the failure a comparison actually invites:
    score afd, read the number, then decide to add OpenFE with a fresh
    protocol object. Every rule kept, comparison still selected.
    `take_holdout_for(arms)` fixes the arm names before the fold is served and
    `confirm_arms` refuses to report if the set changed. Adding a winner or
    dropping a loser now raises.

    **The OpenFE comparison is run.** afd +0.03199 (12/12 positive) against
    OpenFE −0.00175 (1/12), paired t = 6.17, so the pre-registered verdict is
    a win — and it is weak evidence, because OpenFE lost to its own baseline.
    Three follow-up checks, each able only to weaken the claim, found the cause:
    **not** the top-k budget rule (50 features are worse than 4–12), **not**
    row misalignment, but that OpenFE never builds a feature from
    `TransactionDT` at all and does arithmetic on `card_id` as if it were a
    number. Two of the four planted terms are temporal and outside what it can
    express. **The oracle is a fraud-shaped benchmark and does not referee this
    fairly.** See Part 3.

    ~~Still open, and now the only version of this worth running: **IEEE-CIS**,
    where the signal was not planted by us. It needs its own design, because
    OpenFE has no causality constraint and `--ops causal` does.~~

    **DONE 2026-08-08 (owner chose fork B), and the result is a diagnosis, not a
    winner.** The design problem the "still open" line named — OpenFE has no
    causality constraint, `--ops causal` does — was resolved by the owner picking
    **afd `--ops causal` vs OpenFE whole-frame, fixed k = 20, 60k rows**
    (pre-registered `8a49a4a`, four analysis seeds). Result: **afd −0.00036 ±
    0.00071 vs OpenFE +0.00022 ± 0.00145, paired t = −0.75 — unresolved, and both
    arms sit at zero.** The finding is not that either tool wins: it is that
    **afd's discovery loop and OpenFE have no overlapping working row count** —
    afd's planner clears its noise band only near 120k (where the deployable
    +0.00537 lives), but 120k is exactly where OpenFE OOMs under the memory cap,
    and at 60k afd accepts 0.25 features per run and patience-halts. One shot; see
    Part 3 "Fork B was run".

    **CLOSED 2026-08-21 — probed, then the last lever pre-registered and refuted;
    no venue on this machine.** The probe
    (`item11_openfe_120k_probe.md`, no holdout) found OpenFE **does** fit 120k on
    the symmetric 40-column schema (6.85 GB, n_jobs=1) — so "OpenFE OOMs at 120k"
    was true only of the whole frame — but afd, restricted to those 40 columns,
    accepts **0 features at 120k**. The tools miss each other in **column space**,
    not row space. The one lever left, that afd's keys sit in the base and absorb
    its aggregation signal (the PaySim redundancy), was pre-registered
    (`item11_keys_out_of_base_prereg.md`) and **stage 1 refuted it**: keys held out
    of the base gave afd a key-based accept on **1 of 3** seeds (bar ≥ 2 of 3), and
    the one pass was mostly `card2`-as-numeric, not aggregation. Contrast PaySim,
    where the same intervention flipped 0 → 22–29 accepts on 5/5 — so
    base-redundancy was PaySim-specific, and the reduced schema starves afd
    regardless of its base. Item 11's open half is **closed**: no venue here, and
    the last lever is spent. Reopening needs a bigger box for whole-frame OpenFE,
    or a genuinely lighter external baseline — a hardware/tooling change, not a
    design one.

## Known threats to validity

- Grouped aggregations use the full frame, including future rows. Conventional
  on IEEE-CIS, optimistic versus deployment. `cum_count_by` is the causal
  alternative.
- IEEE-CIS is a famous public competition, so an LLM planner may recite
  published solutions rather than reason from the schema. The synthetic oracle
  is uncontaminated and is the cleaner comparison.
- One dataset. The framework is dataset-agnostic; the result is not.
