# CLAUDE.md

Read this first. It is loaded automatically into every session, and it exists
so that a session with no memory of this project can continue the work without
re-deriving it.

## What this is

A loop that invents features for transaction fraud data and refuses to believe
its own results without proof. The whole design serves one constraint: **the
loop must not be able to fool itself.**

Read `agentic_feature_discovery_framework/DESIGN.md` next. It holds the
workflow, the measured results, and the open-problem list. **Part 4 of that
file is the roadmap** — items are struck through as they are finished, so it is
always the answer to "what should I do next".

## Setup on a fresh machine

```bash
pip install -r requirements.txt
python scripts/fetch_data.py          # no-op if data/raw/*.parquet is present
cd agentic_feature_discovery_framework
python -m pytest tests/ -q -p no:faulthandler    # expect 54 passed
```

**If this folder arrived as a zip, the data is already in it.** Check
`data/raw/` for `train_transaction.parquet` (73 MB, 590,540 × 394) and
`train_identity.parquet` (2.5 MB, 144,233 × 41). Those two files are all the
code reads. Do not re-download.

The original CSVs were deleted on purpose: they are ten times larger and are
only an intermediate step to the parquet. `fetch_data.py` knows this and skips
the download when the parquet exists.

The IEEE-CIS data is not in git. It is a Kaggle competition dataset and is not
ours to redistribute, so a `git clone` gives code without data and
`fetch_data.py` pulls it from a public mirror. Everything under `data/` and
`runs/` is gitignored; the processed cache under `data/processed/` rebuilds
itself on first load.

## Running it

```bash
# The oracle. Run this first after any change to the harness or validator --
# it is the only configuration where the correct answer is known.
python -m afd.cli --dataset synthetic --rows 120000 --iterations 5 --evaluations 40

# Real data, deployable operations only. This is the number that ships.
python -m afd.cli --dataset ieee --sample-rows 120000 --base-cols ieee-core \
    --ops causal --iterations 6 --evaluations 40 --patience 6
```

A full IEEE run takes 9-15 minutes. Every run writes
`runs/<run_id>/report.json` and `manifest.json`.

## Invariants — do not break these without reading why

Each of these was a bug at some point. The comment in the code explains the
reasoning; this is the index.

1. **Never quote a validation delta as a result.** The loop optimises against
   validation folds, so those are selection statistics. Only the holdout number
   counts, and `TemporalProtocol` raises if you score it twice. Validation
   overstated the holdout by ~2× in both real runs.

2. **`bagging_fraction` must stay below 1.0; `feature_fraction` must stay at
   1.0.** With both at 1.0 plus `deterministic=True`, LightGBM becomes a pure
   function of its input and every seed returns a bit-identical fit — which
   silently inflated snr by 2× and produced a false accept. Row subsampling
   restores seed variation; column subsampling would break exact pairing,
   because appending an inert column changes which columns each tree draws.
   See the comment in `afd/evaluation/harness.py`.

3. **The frame must be sorted ascending by time.** Every temporal and causal
   op depends on it. `load_ieee` enforces this.

4. **The planner must never see target-conditioned statistics.** No per-column
   correlations with the target in `DatasetSpec`, because that spec goes into
   an LLM prompt. Leaking target association through the prompt would
   invalidate the entire result. See the comment in `afd/data/schema.py`.

5. **`afd/dsl.py` is the single source of truth for operations.** Validator,
   compiler and planner all read that one registry. Adding an op is one entry
   there and nothing else.

6. **No op may take the target as an argument.** This is what makes target
   encoding unexpressible rather than merely discouraged.

7. **Memory defaults to an isolated store per run.** Cross-run dedup is correct
   for a continuing programme but fatal for replicate runs, since the second
   run of a seed would reject everything the first tried. Use `--memory-dir`
   to share deliberately.

8. **Causal ops return null for the first row of each key.** There is no
   earlier row to aggregate. Filling it with a group statistic puts the leak
   straight back.

## Where things are

```
afd/
  contracts.py     shared dataclasses; the only vocabulary agents exchange
  dsl.py           36 typed ops (26 causal), compiler, canonicaliser
  data/            schema inference, IEEE loader, planted-signal oracle
  validate/        AST allowlist, sandboxed execution, leakage detection
  evaluation/      purged time folds, single-use holdout, paired scorer
  memory/          append-only JSONL, canonical dedup
  agents/          planner (control + LLM), rule critic
  orchestrator.py  the loop; the only component that spends budget
legacy/            the original skeleton, kept for reference. Do not extend.
```

## State of play

**Working and measured.** On IEEE-CIS with `--ops causal`, 6 features accepted,
holdout AUC +0.00568 with zero contaminated features. With `--ops all`
(the convention in published work) +0.00794, but 4 of 8 features saw the
holdout period.

**Not yet run: the LLM arm.** `LLMPlanner` is written and wired but has never
executed. It needs `pip install anthropic` and an API key. The control arm
(`TemplatePlanner`, no LLM) is what produced every number so far, and it exists
so the only defensible claim — *LLM planning beats random type-correct sampling
at equal evaluation budget* — stays falsifiable.

**Recommended next step**, per the project owner's direction: change the metric
from AUC to precision at a fixed review capacity. At a 3.5% positive rate no
fraud team reviews every alert, so AUC rewards features that do not help. Do
this *before* running the LLM arm, because it changes which features look good.

## Direction

The owner wants this specialised for **transaction fraud**, not kept general.
Domain knowledge in the op set and planner prompt is wanted. The line to hold:

- Allowed: "aggregations over an entity key matter in fraud" — domain knowledge.
- Not allowed: "use `card1 + addr1 + D1n` as the key" — the answer to one
  dataset. IEEE-CIS solutions are public, so hard-coding known-good features
  turns discovery into recitation and destroys the research claim.

A second fraud dataset (PaySim, Sparkov) is on the list for the same reason:
without one, this risks being an IEEE-CIS script that calls itself a fraud
framework.

## Working style the owner has asked for

- Write in ASD-STE100 Simplified Technical English: short sentences, active
  voice, simple words.
- Prefer running experiments over building more scaffolding.
- Avoid over-engineering. Cut dead code rather than keeping it "just in case".
- Report failures plainly. Several results in `DESIGN.md` are negative and are
  stated as such; keep it that way.
