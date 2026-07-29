# Agentic Automatic Feature Discovery

A research framework for automatic feature generation on tabular data, built
around one constraint: **the loop must not be able to fool itself.**

Automated feature discovery is easy to build and hard to trust. A loop that
generates features, scores them on validation folds, keeps the winners, and
generates more like them will always report progress — including when every
"discovery" is noise it has selected for. Most of the design here exists to
make that failure mode detectable rather than invisible.

## Quick start

The synthetic dataset is the default because it is the only configuration where
the correct answer is known:

```bash
python -m afd.cli --dataset synthetic --rows 120000 --iterations 5 --evaluations 40
```

Against real IEEE-CIS data (see *Data* below for how to obtain it):

```bash
python -m afd.cli --dataset ieee --sample-rows 150000 --base-cols ieee-core --evaluations 48
```

Requires Python 3.11+, `polars`, `numpy`, `lightgbm`, `scikit-learn`. No
language model or API key is needed — the default planner is the LLM-free
control arm.

## How it works

Eight stages, defined once in [`DESIGN.md`](DESIGN.md) and implemented
under `afd/`:

```
Observe → Propose → Screen → Execute → Guard → Measure → Reflect → Remember ↺
                                                                       │
                                            (budget spent) ────────────┴──▶ Holdout ×1
```

Stages are ordered by cost — microseconds, milliseconds, then tens of seconds —
so the expensive stage only sees candidates that survived the cheap ones.
[`DESIGN.md`](DESIGN.md) explains the module boundaries.

## The four design decisions that matter

**1. A feature is a restricted expression, not code.** `afd/dsl.py` defines 36
typed operations. The validator checks against that registry, the compiler
executes from it, and the planner samples from it — one source of truth, so the
three cannot drift apart. This buys static checking (reject a bad feature in
microseconds, not one model fit), canonicalisation (`a+b`, `b + a` and
`add(a,b)` are one memory record), and a safety boundary by construction rather
than by blocklist.

A deliberate consequence: **no operation takes the target as an argument**, so
the language cannot express target encoding. The most common way an automated
loop fools itself is unavailable rather than merely discouraged.

Operations are also flagged causal or not. 26 of 36 are causal — their value
for a row uses only rows at or before it. The other 10 are whole-frame grouped
aggregates, which no live system can compute because it does not know a card's
future. Each has a causal twin (`mean_by` → `cmean_by`, an expanding mean over
the key's earlier rows), and `--ops causal` restricts the search to the
deployable subset:

```bash
python -m afd.cli --dataset ieee --ops causal --sample-rows 120000
```

**2. Acceptance is measured against noise, not a threshold.** Before proposing
anything, the harness scores deliberately worthless features — shuffled
columns, random normals, group means over shuffled keys — on the same folds and
seeds, and takes a high quantile of the observed |delta| as the `noise_band`. A
candidate must clear that measured band *and* reach snr > 2.

This is not a detail. On IEEE-CIS at 3.5% positive rate, reseeding LightGBM
moves validation AUC about as much as a mediocre feature does. A fixed
threshold like `+0.001` accepts noise, then refines that noise into a family of
correlated noise, and reports a number that does not survive the holdout.

Concretely, the measured band moved from **0.0087** (40k rows, 2 folds × 2
seeds) to **0.0013** (120k rows, 3 × 3). At the small configuration nothing
could ever be accepted — correctly.

**3. The holdout is enforced in code.** `TemporalProtocol` counts uses and
raises on the second. The loop optimises against its validation folds by
construction, so those scores are selection statistics, not results. Only the
holdout number means anything, and convention is not enough to protect it.

**4. There is a control arm.** `TemplatePlanner` samples type-correct
expressions with no language model and no domain knowledge. The only defensible
claim this framework can support is *"LLM planning beats random type-correct
sampling under an equal evaluation budget"* — and that claim is unfalsifiable
without the baseline. IEEE-CIS is generous; evaluate enough random group
aggregations and some will work.

The control arm is also tuned to be a *fair* opponent: operations are sampled
with weight `1/sqrt(cost)` rather than `1/cost`, because the stronger weighting
starved the grouped-aggregation family that the best hand-built IEEE-CIS
features belong to. Crippling the baseline is the quietest way to manufacture a
positive result.

## Does it work?

Measured, not asserted. See [`DESIGN.md`](DESIGN.md) for the full runs.

**The scorer is validated.** On real IEEE-CIS it independently rates
`nunique_by(TransactionAmt, card1)` (+0.0076, snr 6.8),
`mean_by(TransactionAmt, card1)` (+0.0056, snr 5.2) and `count_by(card1)`
(+0.0039, snr 3.6) as STRONG against a 0.869 baseline, rates null features
NEUTRAL, and calls `time_since_prev_by(TransactionDT, card1)` HARMFUL.

**The loop discovers features.** On real IEEE-CIS, 40 evaluations, measured on
a time-disjoint holdout period it never touched:

| | `--ops all` | `--ops causal` |
|---|---:|---:|
| Features accepted | 8 | 6 |
| **Holdout AUC gain** | **+0.0079** | **+0.0057** |
| Contaminated features | 4 of 8 | **0 of 6** |

`--ops all` matches the convention in published IEEE-CIS work, which aggregates
over the whole frame. `--ops causal` restricts the search to operations a live
system can actually compute. **+0.0057 is the number that ships.** The 28% gap
is not a modelling gain — it is the estimator having seen the future.

Four of the six causal features use `cratio_to_mean_by`: "this transaction is
unusual for this entity", the mechanism fraud teams build by hand. The loop was
not told about it.

Validation overstated the holdout by roughly 2× in both runs. That gap is the
selection effect, and it is why validation numbers are never quoted as results.

An earlier run accepted one feature at a reported snr of 3.89 that a corrected
variance estimator puts at 1.94 — a false accept. The framework was built so
that failure would be *detectable* rather than invisible. It was detected, the
cause was fixed, and the run was repeated.

## Data

IEEE-CIS Fraud Detection (Vesta Corporation), 590,540 rows × 394 columns,
`isFraud` at 3.499% positive, spanning ~182 days of `TransactionDT`.

The dataset originates from a Kaggle competition and is not redistributed here;
`data/` is gitignored. `afd/data/ieee.py` reads parquet from
`data/raw/`. Obtain the files from the competition page and convert, or point
the loader at your own copy.

`afd/data/synthetic.py` needs no download and generates an IEEE-CIS-shaped
dataset with **known** planted features, which is what makes
`recovery_report()` — precision and recall of discovery — possible at all.

## Layout

```
afd/
  contracts.py      shared dataclasses; the only vocabulary agents exchange
  dsl.py            expression language, compiler, canonicaliser
  data/             schema inference, IEEE-CIS loader, planted-signal oracle
  validate/         AST allowlist, sandboxed execution, leakage detection
  evaluation/       purged time folds, single-use holdout, noise-calibrated scorer
  memory/           append-only JSONL, canonical dedup, anti-collapse digest
  agents/           planner (control + LLM), rule-based critic
  orchestrator.py   the loop; the only component that spends budget
  cli.py            entry point
```

Every run writes `runs/<run_id>/manifest.json` (configuration, seeds, protocol,
budget) and `report.json` (accepted features, deltas, rejections, holdout). A
run whose configuration is not recorded cannot be defended afterwards.

## Honest limitations

- Grouped aggregations are computed over the full frame, including rows later
  in time than the row being scored. This is conventional on IEEE-CIS but
  optimistic versus live deployment. `leakage.py` surfaces it as a visible
  warning per feature, and `cum_count_by` is the causal alternative.
- External baselines (OpenFE, AutoFeat, featuretools/DFS, CAAFE, LLM-FE) are
  **not** integrated. Results are internally valid — control vs treatment — but
  not yet comparable to the literature.
- IEEE-CIS is a well-known public competition, so an LLM planner may be
  reciting published solutions rather than reasoning from the schema. The
  synthetic oracle is uncontaminated and is the cleaner comparison.
- Single dataset. The framework is dataset-agnostic; the result is not.

[`DESIGN.md`](DESIGN.md) holds the workflow, the results and the open-problem
list. [`experiments/ieee_cis/README.md`](experiments/ieee_cis/README.md) holds
the experimental design.
