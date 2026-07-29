# Architecture and Methodology Review — Agentic Feature Discovery Framework

Read-only review. No code changed. All line numbers refer to the state of the
repository at review time.

## Executive summary

The framework's stated design principles (paired scoring, measured noise
bands, DSL-as-safety-boundary, honest single-use holdout) are sound in
intent, and several components are implemented carefully (duplicate
detection via rank correlation, the target-reference static check, the
holdout-exhaustion guard). But two defects undermine the headline claims:

1. **The signal-to-noise gate is measuring something close to nothing.**
   `HarnessConfig`'s default LightGBM params (`feature_fraction=1.0`,
   `bagging_fraction=1.0`) disable the model's only real sources of
   seed-dependent randomness, so the 3 "seeds" per fold are bit-identical
   fits, not independent draws. `delta_std`/`snr` are computed over 9
   pseudo-observations that are really 3, inflating `snr` by ~2x. This is
   not hypothetical: the one feature accepted on real IEEE-CIS in
   `runs/memory-ieee-template-s0-20260729-050743/accepted.jsonl` has
   bit-for-bit identical fold_scores across its three seeds, a reported
   `snr=3.89`, and a recomputed true `snr≈1.94` — below the `min_snr=2.0`
   acceptance bar. The framework's one real-data "discovery" is very likely
   a false accept caused by its own variance estimator.
2. **The holdout is not as honest as the docs claim.** `score_holdout`
   materialises grouped-aggregation features over the *entire* frame,
   holdout rows included, so the "number that means anything"
   (`workflow.md`) carries the same full-data-aggregation optimism that
   `leakage.py` explicitly documents and flags for validation folds — but
   the flag is never raised, or even computed, for the holdout period.

Below these, screening on a 3x-smaller sample than the harness evaluates on
plausibly explains why the control arm found zero features on real
IEEE-CIS, the recovery metric under-credits exact rediscoveries in a fixable
way, and there is a real evaluation-budget asymmetry between the two arms
whenever the critic nominates refinement targets. Several design decisions
that could have gone wrong did not: target encoding really is unreachable,
duplicate detection uses rank not Pearson correlation, and the holdout
single-use guard is enforced in code, not convention.

---

## Findings, by severity

### F1 — CRITICAL: `snr` is computed over pseudo-replicated, not independent, observations

**Evidence.** `afd/evaluation/harness.py:66-83` (`DEFAULT_LGBM_PARAMS`) sets
`feature_fraction: 1.0` and `bagging_fraction: 1.0` — LightGBM's two
sources of per-seed stochasticity are both disabled. `_fit_auc`
(`harness.py:274-307`) still pins `seed`, `bagging_seed`,
`feature_fraction_seed`, `data_random_seed` per call, but with both
fractions at 1.0 and `deterministic=True`/`force_row_wise=True`
(reproducibility knobs, not randomness sources), none of those seeds
change what the trees split on for a dataset under LightGBM's
`bin_construct_sample_cnt` default (200,000 rows; the 150k-row IEEE run is
under that, so no seed-dependent bin subsampling happens either). The
result: for a fixed fold, all `n_seeds` fits are bit-identical.

Direct proof, not inference — `runs/memory-ieee-template-s0-20260729-050743/accepted.jsonl`,
the accepted candidate `sub(log1p(V140), V83)`:

```
fold=0 seed=0 baseline=0.8364668370816535 with_feature=0.8432629415705768
fold=0 seed=1 baseline=0.8364668370816535 with_feature=0.8432629415705768
fold=0 seed=2 baseline=0.8364668370816535 with_feature=0.8432629415705768
fold=1 seed={0,1,2}  baseline=0.8837484209112807 with_feature=0.8839691941859447  (identical x3)
fold=2 seed={0,1,2}  baseline=0.8960994007443145 with_feature=0.9002056567123745  (identical x3)
```

The same pattern shows up independently in `runs/ieee_run2.json`'s holdout
`per_seed` block (three seeds, bit-identical baseline and with-feature AUC
to 16 significant figures).

`EvalResult.snr` (`afd/contracts.py:225-230`) computes
`se = delta_std / sqrt(n)` with `n = len(fold_scores) = n_folds * n_seeds`
and `delta_std = np.std(deltas, ddof=1)` over all 9 (`harness.py:437`).
Because each fold's 3 "seed" deltas are identical, this is exactly the
pseudo-replication problem: the algebra (worked from the fold-level
sum-of-squares) shows that for `n_folds=3, n_seeds=3` the reported
`se` is exactly **half** the `se` you'd get computing `std`/`sqrt(3)` over
the 3 true independent fold-level deltas — i.e. **`snr` is inflated by
exactly 2x**, not the `sqrt(3)≈1.73` a naive reading of "3 extra
pseudo-samples" would suggest (the ddof=1 denominator shrinking from 8 to
2 partially offsets the naive inflation, but not enough).

Recomputing on the fold-level deltas only (`0.0067961`, `0.0002208`,
`0.0041063`; mean `0.0037077`, matching `delta_mean`): `std(ddof=1) =
0.0033049`, `se = 0.0033049/sqrt(3) = 0.0019080`, **`true_snr =
0.0037077/0.0019080 = 1.94`** — below `min_snr=2.0`
(`harness.py:98,555`). The feature's `delta_mean` (0.0037077) does clear
`noise_band` (0.0033974), so it is a real positive mean, but the *STRONG*
verdict specifically depends on the inflated `snr`, and under the
corrected estimator it becomes WEAK.

**Impact.** Every acceptance decision that depends on `snr > 2` (i.e. every
STRONG/HARMFUL vs. WEAK/NEUTRAL split, `verdict()` at `harness.py:527-559`)
is running on a standard error that is systematically too small whenever
seeds don't perturb the fit — which, under the shipped default config, is
always. The framework's own reference run's single accepted feature on
real IEEE-CIS data is a plausible false accept traceable to this exact
mechanism. `noise_band` itself (a quantile of `|delta_mean|`, not of `snr`)
is not directly biased by this, but every STRONG call built on top of it
is.

**Recommendation.**
- Immediate: compute `delta_std`/`snr` over **fold-level means** (collapse
  seeds within a fold before computing variance), i.e. treat `n_folds` as
  the unit of independence, not `n_folds * n_seeds`. This requires no new
  measurements, only a fix to `EvalResult.snr` / how `fold_scores` are
  aggregated.
- Better: make seeds actually vary the fit — e.g. re-enable
  `bagging_fraction < 1.0` with `bagging_freq` fixed at 1 and rows still
  fully determined by the paired seed (bagging still preserves the paired
  comparison across baseline vs. treatment for a *given* seed; it is
  `feature_fraction` that is more dangerous to re-enable per the module's
  own docstring at `harness.py:15-19`, since column subsampling
  interacts with the appended feature column). Alternatively, replace
  "seeds" with genuinely independent variance sources: bootstrap-resampled
  folds, or repeated folds with jittered purge/holdout boundaries.
- Re-run the synthetic oracle and the IEEE control/treatment comparison
  after the fix; the reported 7-feature/0.29-precision synthetic result and
  the one IEEE acceptance should both be treated as provisional until this
  is corrected.

### F2 — CRITICAL: the holdout number inherits full-data-aggregation leakage that the framework has a mechanism to detect but never applies to it

**Evidence.** `score_holdout` (`harness.py:563-608`) computes each accepted
feature's column via `self.compile_candidate(c)` (line 578), which (per its
own docstring, `harness.py:364-374`) evaluates the expression "over the
whole prepared frame" — for `score_holdout` that frame is `self.frame`,
i.e. dev + holdout combined. It is then split into `fold.train_idx` /
`fold.val_idx` (the holdout fold from `TemporalProtocol._build_holdout`)
only at the *model-fitting* stage. For any `GROUP_OPS` feature
(`count_by`, `mean_by`, `ratio_to_mean_by`, etc. — the family the DSL and
the control-arm weighting are specifically tuned toward, per
`architecture.md:89-93`), this means the group statistic used for the
holdout evaluation includes the holdout rows themselves — the exact
"future information" pattern `leakage.py` was built to surface
(`leakage.py:41-60`, `future_information_test`). But
`future_information_test` is only invoked from `check_leakage`
(`leakage.py:282-363`), which runs once, during validation, against
`screen_frame` (the dev-period sample) — it is never re-run against the
holdout split, and `score_holdout`'s return dict
(`harness.py:591-608`) carries no leakage/warning field at all.

`workflow.md:64-83` and `experiments/ieee_cis/README.md:82-83` both call
the holdout delta "the honest number" / "the honest number... [validation
is] explicitly labelled as an upper bound." That framing is correct for
the *reuse-of-validation-folds* problem (multiple comparisons), which the
single-use guard genuinely fixes. It is not correct for the *full-data
aggregation* problem, which the holdout computation does not fix at all —
it has exactly the same optimism as validation for any grouped feature,
and nothing in the code or the README says so.

**Impact.** A reader who takes `workflow.md` at its word will conclude
that a reported holdout AUC delta for, say, `count_by(card1)` reflects
what a live deployment would see. It does not: the group counts baked
into that holdout evaluation were computed using rows from the holdout
period itself. This is a materially different (weaker) guarantee than
"scored once, so no selection bias" — the current code only delivers the
latter.

**Recommendation.** Either (a) recompute accepted features for holdout
scoring using only rows up to the holdout boundary (i.e. respect
`fold.train_idx`/`fold.val_idx` when building the aggregation, not just
when fitting), and report that as the primary holdout number, with the
full-data version reported alongside and explicitly labelled optimistic —
mirroring what `leakage.py` already does for validation; or (b) at
minimum, run `future_information_test` against the holdout split too and
attach its verdict to `score_holdout`'s return value and to
`RunReport`, so the same warning discipline applies everywhere the number
is quoted.

### F3 — HIGH: `RunReport.to_dict()` drops the leakage warning the framework's own docs say must travel with the number

**Evidence.** `orchestrator.py:99-110`: the `accepted` list in
`RunReport.to_dict()` keeps only `expr, hypothesis, delta_mean, delta_std,
snr, proposed_by, iteration` — `candidate.stats` (which holds
`future_information`, the severity/`max_frac_changed` leakage-warning
object described in `leakage.py:41-60`) is dropped entirely. `cli.py:160`
prints exactly this `to_dict()` output as the run's summary.
`leakage.py:59-61` says explicitly: "Anyone reporting results from this
framework should quote the warning count alongside the AUC. That is the
whole point of making it visible" — but the one artifact a user is likely
to read (stdout / `report.json`) never shows it. The information survives
only inside the raw `candidate.to_dict()` blob written to the memory
store's JSONL (`memory/store.py:171-179`), which is not what gets printed
or summarised.

**Impact.** The framework's stated honesty mechanism for the single most
arguable methodological decision in the codebase (full-data aggregation,
`experiments/ieee_cis/README.md:122-127`) is implemented but not
surfaced where the docs say it must be. This is a documentation/code
mismatch a reviewer would catch immediately by trying to reproduce the
"quote the warning count" instruction and finding nothing to quote.

**Recommendation.** Add `future_information` (severity, `max_frac_changed`,
ops) to each accepted-feature entry in `RunReport.to_dict()`.

### F4 — HIGH: the execute-stage screening sample is 3x smaller than the harness evaluation frame, plausibly explaining the zero-acceptance control-arm run

**Evidence.** `orchestrator.py:160-162`: `self.screen_frame =
frame.head(n)` where `n = self.config.execute_sample_rows`, default `50_000`
(`orchestrator.py:63`). The reference zero-acceptance IEEE run
(`runs/bd8e500c1b3b/manifest.json`) confirms `execute_sample_rows: 50000`
against `n_rows: 150000` — screening runs on one third of the data the
harness actually scores on. `dynamic.py`'s degeneracy checks
(`NEAR_CONSTANT_SHARE = 0.999`, `dynamic.py:80`; `n_unique <= 1` →
CONSTANT) run against that smaller sample. High-cardinality group keys
(`card1` has 13,553 distinct values over the full 590,540-row IEEE-CIS)
have proportionally fewer rows per group on a 50k-row contiguous slice
than on the 150k-row frame the harness fits against — exactly the
"near-unique key → each group has ~1 row → CONSTANT" failure mode the
critic's own rule names (`critic.py:121-132`). The zero-acceptance run's
rejection breakdown (`runs/bd8e500c1b3b/report.json`,
`memory_stats.by_reject_reason`) is `{no_lift: 24, constant: 10,
disallowed_syntax: 3, duplicate_of_existing: 5}` — CONSTANT is the
second-largest bucket, and it fires before a candidate ever reaches the
harness's fuller frame, so a feature that would have been a legitimate
grouped aggregate at 150k rows can be killed by a sample-size artifact at
50k rows.

**Impact.** This directly and disproportionately penalises the
grouped-aggregation family that `architecture.md:89-93` says the control
arm's `1/sqrt(cost)` weighting was specifically tuned *not* to starve —
the tuning happens at the proposal-sampling stage, but the execution stage
can still kill the resulting candidates for an unrelated reason
(sample-size-induced sparsity). This is a strong, directly testable
hypothesis for "why the control arm found nothing" (Q5).

**Recommendation.** Test directly: re-run the zero-acceptance configuration
with `execute_sample_rows` unset (or raised to match the harness frame,
150k) and compare CONSTANT rejection rates and acceptance counts. If the
hypothesis is confirmed, either (a) default `execute_sample_rows` to the
harness's row count (accepting the added execution cost), or (b) sample
whole groups (e.g. a random subset of card IDs with all their rows) rather
than a time-contiguous prefix for the *degeneracy check specifically*,
while keeping the time-contiguous sample for the temporal-leakage check
that needs it (`dynamic.py:198-209`'s stated rationale for `head`, not
random sampling, applies to `time_since_prev_by` semantics, not to
group-size estimation).

### F5 — MEDIUM-HIGH: the control-vs-treatment comparison silently drops proposals for the LLM arm whenever the critic nominates refinement targets

**Evidence.** `orchestrator.py:229-253` (`_propose`): `n_refine =
int(n * refine_fraction) if critique.refine_targets else 0` is computed
unconditionally, and `out = list(self.planner.propose(..., n - n_refine))`
reduces every planner's per-iteration ask by `n_refine` before checking
whether the planner can actually produce refinements. The refine
candidates are only generated `if n_refine and hasattr(self.planner,
"refine")` (line 249). `LLMPlanner` (`afd/agents/planner.py:309-350`)
defines no `refine` method. So from the first iteration in which either
arm accepts a STRONG feature onward — i.e. exactly the iterations that
matter for the comparison — the LLM arm receives `n - n_refine` proposals
per iteration with no compensating refine candidates, while the control
arm receives `n - n_refine` proposals *plus* `n_refine` refine candidates
(`TemplatePlanner.refine`, `planner.py:134-164`), i.e. genuinely `n`
candidates.

**Impact.** `experiments/ieee_cis/README.md:42-49` states the two arms are
"identical in everything except the proposer," under an "identical"
evaluation budget. This is not true at the proposal-count level whenever
`refine_targets` is non-empty: the LLM arm is structurally shorted
proposals for no reason connected to the paper's variable of interest.
Whether this favours or disfavours the LLM arm depends on whether
refinement candidates are, on average, more or less likely to be accepted
than fresh proposals — but either way it is an unintended, uncontrolled
confound in a comparison whose whole point is controlling confounds.

**Recommendation.** Either give `LLMPlanner` a `refine()` (e.g. include
the nominated targets and an explicit "propose near-neighbour variants of
these" instruction in the prompt, still going through the same
validator/harness), or change the `n - n_refine` reduction in
`orchestrator.py:244` to only apply when `hasattr(self.planner,
"refine")` is true for that planner.

### F6 — MEDIUM: the recovery metric under-credits exact rediscoveries; the proposed rank-correlation fix is a real improvement but needs bipartite matching to avoid new false positives

**Evidence for the defect.** `dsl.py:281-322` (`canonicalize`/`_canon`) is
a purely syntactic normaliser — it collapses formatting, operator/function
spelling, and commutative argument order, but has no notion of
non-negativity or other algebraic identities, and the `Op` dataclass
(`dsl.py:36-54`) carries no such metadata. `ratio_to_mean_by` is
`_safe_div(x, x.mean().over(g))` (`dsl.py:139-142`); for a non-negative
`TransactionAmt` this is always `>= 0`, so `abs(ratio_to_mean_by(...))` is
mathematically a no-op — but `canonicalize` has no way to know that and
produces `"abs(ratio_to_mean_by(TransactionAmt,card_id))"`, a distinct
string from the planted `"ratio_to_mean_by(TransactionAmt,card_id)"`.
`recovery_report` (`afd/data/synthetic.py:316-376`) matches purely on
`_safe_canon(expr)` equality (`synthetic.py:343-358`), so this genuinely
recovered feature scores as both a recall-miss and a false discovery,
exactly matching the empirical precision 0.29 / recall 0.50 result quoted
in the task context.

**Assessment of the proposed fix (materialise + rank-correlate).** This is
directionally correct and would catch this case and others the syntactic
normaliser structurally cannot (monotone rescalings, re-derivations that
reach the same information via a different but proportional expression).
But two specific hazards should be designed around before it replaces the
current metric:

1. **Planted features are correlated with each other by construction.**
   `mean_by(TransactionAmt, card_id)` (delta +0.0326 in the empirical
   context) and `ratio_to_mean_by(TransactionAmt, card_id)` share the same
   group-mean computation and will show non-trivial rank correlation with
   each other even though they encode different information (absolute
   group level vs. row-relative deviation). A single similarity threshold
   applied independently per (accepted, planted) pair risks one accepted
   feature matching two ground-truth entries, or vice versa. Use bipartite
   (e.g. Hungarian) matching over the full rank-correlation cost matrix
   with a conservative threshold (e.g. ≥0.98) and an explicit "ambiguous —
   above threshold against more than one planted feature" bucket, rather
   than independent thresholding.
2. **Report both metrics, don't replace one with the other.** A
   correlation-based recall is mechanically ≥ the syntactic one; without
   also reporting the syntactic (exact) match rate, a reader loses the
   ability to distinguish "found the exact planted mechanism" from "found
   something highly correlated with it," which is a materially different
   claim for a discovery loop.

**Cheaper, more precise complementary fix**, worth doing regardless of
whether rank-correlation is adopted: add a small amount of sign/interval
metadata to the `Op` registry (an `always_nonneg: bool` flag on ops that
are provably non-negative — `ratio_to_mean_by`, `count_by`, `freq`,
`nunique_by`, `abs`, `sqrt_abs`) and teach `canonicalize` to drop a
wrapping `abs()` when its argument is flagged non-negative. This is a
targeted, unambiguous fix for exactly the case the empirical run
surfaced, with none of rank-correlation's matching ambiguity.

### F7 — MEDIUM: DSL expressiveness gaps beyond the one `architecture.md` names

**What holds up.** The claim that target encoding is "unavailable by
construction" (`architecture.md:46-49`) is genuinely true on inspection:
no `Op` in the registry takes the target as an argument, and
`static.py:207-215` rejects any `Name` matching a target spelling anywhere
in the AST, including nested inside an aggregation call — this is a
real, structural guarantee, not just a filter someone has to remember to
apply. Also better than a naive reading suggests: `combine`/`combine3`
are treated by the compiler and static validator as accepting 2–8
positional args (`static.py:86`, `_VARIADIC`), despite the `Op` registry
entries declaring arity 2 and 3 respectively (`dsl.py:115-118`) — so an
8-way composite UID key (the single strongest published IEEE-CIS feature
family) is in fact reachable, which is easy to miss from the registry
alone.

**What's missing but not called out.** `architecture.md`'s "one
deliberate consequence" framing implies target encoding is the DSL's only
notable gap. It is not the only one relevant to IEEE-CIS:
- **No time-windowed rolling aggregation.** The only backward-looking ops
  are `time_since_prev_by`, `delta_prev_by` (gap/delta to the single
  previous event) and `cum_count_by` (running count since the start of
  time) — `dsl.py:154-164`. There is no "count of this card's
  transactions in the last hour/day," which is consistently among the
  strongest hand-built velocity features on this dataset and is
  structurally unreachable, not merely hard to sample.
- **No string operations on categoricals.** `combine`/`combine3` only
  concatenate whole categorical values into an opaque composite key; there
  is no way to extract, say, the domain suffix of `P_emaildomain` or parse
  `DeviceInfo`.
- **No quantile/rank-based binning.** `round_to` (`dsl.py:101-102`) is
  fixed-step rounding; there is no "which decile of this card's historical
  spend does this transaction fall in."

**Recommendation.** If `architecture.md` is going to make a claim of the
form "the language cannot express X," it should either enumerate the
feature families this is known to exclude (so a reader doesn't infer the
DSL's only limitation is the deliberate one) or soften the framing to "the
language cannot express target encoding; it has other, unintentional
expressiveness gaps documented in [ops backlog]."

### F8 — MEDIUM: the noise band is a tiny-n empirical quantile with no reported uncertainty of its own

**Evidence.** `calibrate_noise` (`harness.py:488-517`) scores `n_null=8`
worthless features and takes the 0.95 quantile of `|delta_mean|`. The
docstring is candid that "with n_null=8 the 0.95 quantile is essentially
the maximum observed" (`harness.py:495-498`) — which is an honest
description of a real weakness: an 8-sample empirical maximum-ish
statistic has substantial sampling variance itself, and nothing in the
code reports a confidence interval on `noise_band`, or checks its
stability across different null-feature RNG seeds. Given F1, `min_snr =
2.0` was presumably tuned/validated against the inflated `snr` statistic;
once F1 is fixed, the interaction between a re-derived `snr` and the
existing `min_snr=2.0` threshold should be re-examined together, not
independently.

**Recommendation.** Report a bootstrap CI (or at least a second
`noise_band` estimate from a different null-feature seed) alongside the
point estimate in the manifest, and re-validate `min_snr=2.0` once F1 is
fixed, since the two thresholds were implicitly tuned as a pair against
the current (biased) `snr`.

### F9 — LOW-MEDIUM: reproducibility framing overstates what multi-seed repetition buys, and multi-seed compute is currently wasted

**Evidence.** `experiments/ieee_cis/README.md:56` ("Runs are repeated
across seeds because a single run's accepted set is itself a random
variable") and `cli.py:115` (`HarnessConfig(n_seeds=args.n_seeds,
seed_base=args.seed)`) both frame seeds as buying independent replicate
information. Given F1, under the shipped LightGBM config, `n_seeds=3`
triples model-fit compute (`n_fits` in `harness.py:238`) for zero
additional statistical information about model-fit variance — the only
genuine source of run-to-run variance under the current setup is *which
candidates the planner happens to sample*, not the model fit itself. This
is worth being explicit about in the README rather than implying seed
repetition addresses fit-level noise.

**Recommendation.** Either fix seeding to actually vary the fit (see F1),
in which case the current framing becomes accurate, or — if the paired,
zero-fit-noise design is intentional — drop the redundant `n_seeds` axis
entirely (relying on `n_folds` for fit-level averaging) and reinvest that
3x compute budget into more evaluations, which is the actually scarce
resource per `architecture.md:95-105`.

---

## Assessment of Q1 (evaluation methodology), directly

- **Pairing**: correctly implemented — identical seed, row order, and fold
  indices between baseline and treatment fits (`harness.py:274-307`,
  `396-420`). This part is genuinely well done.
- **Purge gap**: the 1-day gap and the reasoning for it
  (`protocol.py:1-23`, `144-151`) are sound and match the stated goal of
  exceeding every windowed op's horizon (`time_since_prev_by` etc. only
  look one event back, so a day is generous). Not independently
  re-derived here, but the logic is internally consistent.
- **Single-use holdout guard**: genuinely enforced in code
  (`protocol.py:109-125`, `HoldoutExhausted`), not just documented — a
  concrete point in the framework's favour. But see F2: the guard prevents
  *reuse*, not the full-data-aggregation optimism that also applies to the
  one permitted use.
- **`noise_band`**: measured empirically per run against the same folds
  and config the candidates see (`harness.py:488-517`), which is the right
  idea and better than a fixed threshold. See F8 for its own uncertainty
  being unreported.
- **`snr > 2` / STRONG-vs-WEAK rule**: this is where the methodology
  breaks — see F1. The rule as specified is *not* statistically defensible
  under the shipped default configuration, because the effective sample
  size feeding `delta_std` is `n_folds`, not `n_folds * n_seeds`, and the
  code does not know this.

## Prioritised next actions

1. **Fix `snr`/`delta_std` to use the true number of independent
   observations** (fold-level, not fold×seed) — or make seeds actually
   vary the fit. (F1) This should block any further claims about accepted
   features until re-run.
2. **Re-run the reference IEEE-CIS accept** (`sub(log1p(V140), V83)`,
   `runs/memory-ieee-template-s0-20260729-050743`) under the corrected
   variance estimator and report whether it still clears STRONG. (F1)
3. **Fix or document holdout leakage parity with validation** — recompute
   grouped features causally for holdout scoring, or at minimum attach
   `future_information_test` results to the holdout report. (F2, F3)
4. **Test the screening-sample-size hypothesis for the zero-acceptance
   control-arm run** by re-running with `execute_sample_rows` raised to
   match the harness frame, and report the CONSTANT-rejection delta. (F4)
5. **Close the LLM-arm proposal-count leak** in `orchestrator._propose`
   before drawing any further control-vs-treatment conclusions — the
   comparison is not currently the "identical except the proposer" setup
   the README claims. (F5)
6. **Ship the cheap `abs`-of-non-negative canonicalisation fix** for the
   recovery metric immediately; treat rank-correlation matching as a
   separate, secondary metric with bipartite matching, reported alongside
   (not instead of) the syntactic one. (F6)
7. **Audit and enumerate DSL expressiveness gaps** beyond target encoding
   (rolling windows, string ops, quantile binning) so `architecture.md`'s
   claim doesn't imply completeness it doesn't have. (F7)
8. Lower priority: report noise-band uncertainty (F8), and correct the
   README's framing of what multi-seed repetition currently buys, or stop
   paying for it (F9).
