# Results

All numbers below were produced by runs in this repository on 2026-07-29, on
real IEEE-CIS data and on the synthetic planted-signal oracle. Configuration
for each run is recorded under `runs/<run_id>/manifest.json`.

**Read the caveat in §5 before quoting any snr from §2 or §3.**

---

## 1. Summary

| Question | Answer |
|---|---|
| Does the scorer detect real signal? | **Yes** — validated on both the oracle and real data (§4) |
| Does it reject noise? | **Yes** — null features rate NEUTRAL; small configs accept nothing at all |
| Does the loop discover features on real IEEE-CIS? | **Not yet demonstrated** — its 1 accepted feature is a probable false accept (§3) |
| Does the loop recover *known* planted features? | **Partially** — ~3 of 4 signal families, with caveats (§2) |
| Is the control arm sufficient on its own? | **No** — it is coverage-limited, which is the finding that motivates the LLM arm |

The honest headline: **the loop runs end-to-end and the scorer detects real
signal when handed it, but the control arm has not yet demonstrated a
defensible discovery on real IEEE-CIS.** Its one acceptance was produced under
a variance estimator that was itself broken (§5), and does not clear the bar
once corrected.

That is a genuinely useful state to be in. The framework was built so that this
particular failure — accepting noise and believing it — would be *detectable*
rather than invisible, and it was detected. Nothing here should be published
until §2 and §3 are re-run under the corrected configuration.

---

## 2. Synthetic oracle — can it find features whose answer is known?

Config: 120,000 rows, 3 purged time folds × 3 seeds, 40 evaluations, 5
iterations. 4 ground-truth features planted.

```
noise_band  0.00130      stopped: budget:max_iterations      elapsed 469 s
accepted:   7
```

| delta | snr | expression |
|---:|---:|---|
| +0.03848 | 18.5 | `abs(ratio_to_mean_by(TransactionAmt, card_id))` |
| +0.03263 | 19.3 | `mean_by(TransactionAmt, card_id)` |
| +0.02244 | 39.6 | `time_since_prev_by(TransactionDT, card_id)` |
| +0.00614 | 15.9 | `hour_of(TransactionDT)` |
| +0.00412 | 6.2 | `dow_of(TransactionDT)` |
| +0.00355 | 2.5 | `add(std_by(TransactionAmt, card_id), round_to(time_since_prev_by(TransactionDT, ProductCD), 50))` |
| +0.00308 | 3.8 | `mul(abs(TransactionAmt), time_since_prev_by(TransactionDT, combine(card_id, ProductCD)))` |

Automated `recovery_report`: **precision 0.29, recall 0.50** (2 of 4 planted
found by canonical string match).

**That metric under-credits the loop, and the discrepancy is itself a finding.**
Inspecting the accepted set:

- `abs(ratio_to_mean_by(TransactionAmt, card_id))` **is** the planted
  `ratio_to_mean_by(TransactionAmt, card_id)`. The ratio is non-negative, so
  `abs` is a no-op — but `canonicalize()` cannot know that without value
  information, so it counts as both a miss *and* a false discovery.
- `mean_by(TransactionAmt, card_id)` is the same card-aggregate mechanism as
  the planted ratio feature, reached by a different route.
- `hour_of` and `time_since_prev_by` were recovered exactly.
- `count_by(combine(card_id, addr_id))` was genuinely missed.

Counting *signal families* rather than exact strings, the loop recovered
roughly **3 of 4**. The string-matching recovery metric is too strict; the
column-level fix is noted in §6.

---

## 3. Real IEEE-CIS — the honest test

Data: 150k / 120k contiguous rows of the real 590,540 × 394 dataset,
`isFraud` at 3.499%. Baseline columns: `TransactionAmt`, `C1–C14`, `D1–D15`,
`dist1`, `dist2` (fixed in advance, not selected on the data).

### Run 1 — patience 3, 24 evaluations

```
noise_band 0.00319   stopped: budget:patience   accepted: 0
rejections: no_lift 24, constant 10, duplicate_of_existing 5, disallowed_syntax 3
```

Zero acceptances. The loop halted early on the patience axis.

### Run 2 — patience 7, 48 evaluations

```
noise_band 0.00340   stopped: budget:max_evaluations   elapsed 665 s
accepted: 1
```

| | validation | **holdout** |
|---|---:|---:|
| `sub(log1p(V140), V83)` | +0.00371 (snr 3.9 *as reported*) | **+0.00277** |
| baseline AUC | — | 0.86428 |
| with feature | — | 0.86705 |

The feature was accepted on validation folds and then scored once on a
time-disjoint holdout period it had never touched (`train_end` 1,880,918 s →
`val_start` 1,967,318 s, an 86,400 s purge gap).

> ### ⚠️ This acceptance does not survive scrutiny
>
> An independent review (see [`REVIEW.md`](REVIEW.md)) recomputed the
> uncertainty for this feature after correcting the seed collapse described in
> §5, and found its **true snr ≈ 1.94 — below the `min_snr = 2.0` bar it was
> accepted under.**
>
> The reported snr of 3.9 was inflated by pseudo-replication: with three
> bit-identical seeds per fold, nine pseudo-observations were treated as
> independent, inflating snr by exactly **2×** at the `n_folds=3, n_seeds=3`
> default (the review's figure; my initial estimate of √3 was wrong).
>
> **The framework's single accepted feature on real IEEE-CIS is therefore a
> probable false accept, caused by its own variance estimator.** The holdout
> delta of +0.00277 was likewise measured under the degenerate configuration —
> all three per-seed holdout values were bit-identical — so it carries no valid
> error bar and cannot be called significant.
>
> This is an uncomfortable result and it is the correct one to report. The
> framework was built to make exactly this failure detectable, and it was
> detected — but only after the fix in §5, and only because the acceptance was
> re-examined rather than trusted. Section 3 must be re-run before any claim
> is made from it.

Rejections: `no_lift` 47, `duplicate_of_existing` 15, `constant` 13,
`disallowed_syntax` 4.

---

## 4. Is the scorer trustworthy? — direct validation on real data

The zero-acceptance in Run 1 has two possible causes: a broken scorer, or a
weak searcher. These are distinguished by scoring features already known to
work on IEEE-CIS, bypassing the planner entirely.

Config: 120k rows, 3 folds × 3 seeds, **after** the seed fix in §5.
`noise_band` 0.00122, baseline AUC ≈ 0.869.

| delta | std | snr | verdict | expression |
|---:|---:|---:|:---|---|
| +0.00755 | 0.00334 | 6.8 | **STRONG** | `nunique_by(TransactionAmt, card1)` |
| +0.00561 | 0.00327 | 5.2 | **STRONG** | `mean_by(TransactionAmt, card1)` |
| +0.00388 | 0.00319 | 3.6 | **STRONG** | `count_by(card1)` |

And from the pre-fix sweep, features that did *not* clear the bar:

| delta | verdict | expression |
|---:|:---|---|
| −0.00113 | neutral | `ratio_to_mean_by(TransactionAmt, card1)` |
| +0.00009 | neutral | `zscore_by(TransactionAmt, combine(card1, addr1))` |
| −0.00402 | **harmful** | `time_since_prev_by(TransactionDT, card1)` |

**Conclusion: the scorer works.** It independently rates the card-aggregate
family as STRONG, rates null features NEUTRAL, and is willing to call a
plausible-sounding feature HARMFUL. The Run-1 null result is therefore a
**planner coverage problem** — random type-correct sampling did not reach the
`card1`-aggregate neighbourhood within 24 evaluations — not a measurement
failure.

---

## 5. Bugs found by running the system

Seven defects were found by integration and execution, not by reading code.
The last one is the most consequential.

| # | Defect | Consequence if unfixed |
|---|---|---|
| 1 | Off-by-one in budget checking (`iteration` incremented before the in-loop check) | Final iteration silently processed nothing |
| 2 | Planner compared canonical strings against SHA fingerprints | Within-run dedup could never fire |
| 3 | Memory persisted across runs by default | Re-running a seed rejected everything as duplicate; the 5-seed replicate design was impossible |
| 4 | `execute_candidate` returned a 50k column while `check_leakage` got the 120k frame | Caught by the leakage guard, which refused rather than misaligning silently |
| 5 | Orchestrator never passed `accepted_columns` to the duplicate check | Monotone restatements (`log1p(f)`, `fillna(f,0)`) of accepted features passed as new discoveries |
| 6 | Recovery metric matches canonical strings | Under-credits semantic rediscoveries (§2) — **still open** |
| 7 | **`feature_fraction=1.0` + `bagging_fraction=1.0` + `deterministic=True`** | **See below** |

### The seed collapse (#7)

With both sampling fractions at 1.0 and `deterministic=True`, LightGBM is a
pure function of its input: the RNG seed has no effect. Every seed returned a
**bit-identical** AUC, confirmed in the Run-2 holdout output where all three
per-seed baselines were `0.8642772481786418`.

`n_seeds=3` was therefore producing three *copies* of each measurement.
Duplicates contribute zero variance while still counting toward *n*, so
`delta_std` was understated and **snr inflated by exactly 2×** at the
`n_folds=3, n_seeds=3` default (figure from the independent review; my first
estimate of √3 was wrong). The framework was systematically overstating its own
confidence — the precise failure it was built to prevent — and §3's single
acceptance is a casualty of it.

The fix is not simply to enable subsampling. The harness deliberately disabled
both fractions to keep the comparison exactly paired, and that reasoning is
**correct for `feature_fraction`**: appending an inert column perturbs which
columns each tree draws, so a provably worthless feature moves the metric.

It is **not** correct for `bagging_fraction`. Which *rows* are drawn does not
depend on the column count, so row subsampling restores genuine seed variation
while leaving pairing exact. Final configuration: `feature_fraction` stays
1.0, `bagging_fraction` 0.8 with `bagging_freq` 1.

After the fix: 9 distinct baseline AUCs across 9 (fold, seed) pairs, with
seed-to-seed spread up to **0.0079** — larger than most genuine feature
effects, which is exactly why multi-seed averaging is necessary. Corrected snr
for the known-good features fell from 27.7 → 5.2 and 39.0 → 6.8. **The verdicts
did not change**, so §4's conclusion holds; only the stated confidence was
wrong.

> **Caveat:** §2 and §3 were run *before* this fix. Their deltas and verdicts
> are unaffected in direction, but their snr values are inflated by ≈√3 and
> their noise bands were measured under the degenerate configuration. They
> should be re-run before publication.

---

## 6. What to do next, in priority order

1. **Re-run §2 and §3 under the corrected seed configuration.** Everything
   else is downstream of trustworthy uncertainty estimates.
2. **Fix the recovery metric** to compare *materialised columns* by rank
   correlation instead of canonical strings, so `abs(f)` and `f` are correctly
   scored as one discovery.
3. **Diagnose control-arm coverage.** 13 `constant` rejections suggest the
   sampler wastes budget on near-unique group keys. Adding a cardinality-aware
   prior over group keys would be a fair improvement, since it is domain-free
   and available to both arms.
4. **Run the LLM arm** and compare against the control arm at equal
   evaluation budget, 5 seeds each. This is the actual experiment; everything
   so far is the apparatus.
5. **Integrate external baselines** (OpenFE, AutoFeat, featuretools, CAAFE,
   LLM-FE). Without them the work is internally valid but not comparable to
   the literature.

See [`REVIEW.md`](REVIEW.md) for an independent critical review of the
methodology.
