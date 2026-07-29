# Experiment: IEEE-CIS Fraud Detection

## Data

Kaggle competition *IEEE-CIS Fraud Detection* (Vesta Corporation). Only the
labelled training split is used, since the competition test labels are not
public.

| | |
|---|---|
| Rows | 590,540 |
| Columns | 394 (+41 in `train_identity`, joined on `TransactionID`) |
| Target | `isFraud`, 3.499% positive |
| Time column | `TransactionDT`, seconds from an unspecified epoch |
| Span | 86,400 → 15,811,131 s (≈182 days) |

`TransactionDT` is an offset, not a timestamp, so calendar operations are
arithmetic (`hour_of` is `(t/3600) % 24`). The absolute epoch is unknown and
does not matter; only relative ordering and periodicity are used.

Column families: `V1..V339` anonymised numerics, `C1..C14` counts, `D1..D15`
timedeltas, `M1..M9` match flags, and the categorical-ish
`card1..card6 / addr1..addr2 / ProductCD / P_emaildomain / R_emaildomain`.

## The question

> Does LLM-guided feature proposal beat random type-correct sampling from the
> same operation registry, under an equal evaluation budget?

Stated negatively, because that is the version that can fail: if the LLM arm
does not beat the control arm, this framework has produced an expensive random
search and should say so.

Note what is *not* being asked. "Does the loop improve AUC over the raw
columns?" is nearly free on this dataset — grouped aggregations over card and
address keys are known to help, and a random sampler will find some. An
improvement over baseline is therefore not evidence that the agentic part
works.

## Design

Two arms, identical in everything except the proposer:

| | Control | Treatment |
|---|---|---|
| Proposer | `TemplatePlanner` (typed random sampling) | `LLMPlanner` |
| Operation registry | identical | identical |
| Validator, harness, protocol | identical | identical |
| Evaluation budget | identical (`Budget.max_evaluations`) | identical |
| Seeds | 5 independent runs | 5 independent runs |

The budget is denominated in **model fits, not tokens**. Model fits are the
scarce resource and the only cost both arms share; equalising on wall-clock or
tokens would advantage one arm arbitrarily.

Runs are repeated across seeds because a single run's accepted set is itself a
random variable — a comparison of one control run against one LLM run measures
mostly noise.

## Protocol

- **Folds**: purged forward-chaining on `TransactionDT`. Fold *k* trains on
  `t < t_k`, validates on `[t_k, t_k + w)`, with an 86,400 s purge gap so that
  backward-looking window features cannot straddle the boundary.
- **Holdout**: final ~20% of the time span, scored exactly once per run.
  `TemporalProtocol` raises on a second use.
- **Metric**: ROC AUC. Reported as a delta against a cached baseline fitted on
  identical folds and seeds.
- **Acceptance**: `delta_mean > noise_band` **and** `snr > 2`, where
  `noise_band` is measured per-run by scoring deliberately worthless features
  (`calibrate_noise`) on the same folds.

Why time-based rather than random folds: transactions in this dataset are not
exchangeable. Random K-fold puts a card's later transactions in train and its
earlier ones in validation, which inflates every group-aggregation feature and
produces validation AUCs that do not transfer.

## What gets reported

Per arm, across seeds:

1. **Holdout delta** — the honest number. Mean and spread across seeds.
2. **Validation delta** — reported alongside, explicitly labelled as an upper
   bound, to quantify how much the loop overfits its own search.
3. **Acceptance precision** — of features accepted on validation, the fraction
   that survive on the holdout. This is the metric that exposes a loop that
   accepts noise.
4. **Evaluations consumed** per accepted feature.
5. **Diversity** — operation and column concentration among accepted features
   (`summarize.diversity_report`), to detect mode collapse.
6. **Rejection breakdown** by `RejectReason`.

## Sanity gate: run the oracle first

Before either arm is run on IEEE-CIS, both are run on `afd/data/synthetic.py`,
a generated dataset with the same shape and a **known** set of planted
features. On real data nobody knows the right answer, so a loop that is
subtly broken looks identical to one that works. On the oracle,
`recovery_report()` gives precision and recall of discovery directly.

A run that cannot recover planted features from synthetic data is not ready to
be pointed at IEEE-CIS, no matter what its validation AUC says.

## External baselines

For the framework to be positioned against prior work rather than only against
itself:

- **OpenFE** — non-LLM automated feature generation with pruning.
- **AutoFeat** — classical polynomial/ratio search.
- **featuretools (Deep Feature Synthesis)** — the standard relational baseline.
- **CAAFE** (Hollmann, Müller & Hutter, 2023) — the closest prior work: LLM
  feature engineering from dataset descriptions.
- **LLM-FE** (TMLR 2026) — more recent LLM-based automated feature engineering.

These are not yet integrated. They are listed so the omission is explicit
rather than implied: absent them, results here are internally valid (control
vs treatment) but not comparable to the literature.

## Known threats to validity

- **Full-data aggregations.** Grouped statistics such as `mean_by(amt, card1)`
  are computed over the whole frame, including rows that fall after a given
  validation row. This is conventional practice on IEEE-CIS and is what public
  solutions do, but it is optimistic relative to a live deployment where the
  group statistic could only use the past. `leakage.py` surfaces this as a
  visible warning per feature rather than silently allowing it, and
  `cum_count_by` exists as the causal alternative.
- **Single dataset.** Conclusions transfer to other tabular fraud problems only
  by assumption. The framework is dataset-agnostic; the result is not.
- **Multiple comparisons.** The loop tests many hypotheses against the same
  validation folds. The holdout is the mitigation, and it is why the holdout
  guard is enforced in code rather than by convention.
- **LLM contamination.** IEEE-CIS is a well-known public competition and strong
  solutions are widely published, so an LLM planner may be reciting known-good
  features rather than reasoning about the schema. This inflates the treatment
  arm in a way the control arm cannot benefit from. The synthetic oracle is not
  contaminated and is the cleaner comparison; contamination should be treated
  as a live confound on IEEE-CIS results, not a footnote.
