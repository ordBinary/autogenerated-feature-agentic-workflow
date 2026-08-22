# CLAUDE.md

Read this first. It is loaded automatically into every session, and it exists
so that a session with no memory of this project can continue the work without
re-deriving it.

## Your role

**You are the outer loop.** This repository contains a feature-discovery
framework. Your job is to improve it, not to run it for its own sake. A run is
evidence about a change you made; it is not the work.

- The framework's own loop — planner → harness → critic — is the **inner
  loop**. It defends itself in code: the holdout is scored once and
  `TemporalProtocol` raises on the second attempt, acceptance is judged against
  a noise band measured per run, and the DSL cannot express target encoding
  because no operation accepts the target as an argument.
- **You** changing the framework and reading the results is the **outer loop**.
  Nothing in the code constrains it. Running variants until one wins is
  selection against the holdout, one level up, and no test will catch it —
  every individual run was clean, which is exactly what makes it invisible.

**`PROTOCOL.md` is the only guard on the outer loop. Read it before changing
anything. It is not optional.**

The uncomfortable part, stated here because it is easy to forget when the work
is going well: outer-loop failures look like progress. A tuned experiment
produces a pass. A well-chosen seed produces a headline number. Nothing looks
wrong.

## Where things live

The folder layout does not separate the two loops — it grew, it was not
designed. The split is by purpose, and you have to know it:

| Path | Loop | What it is |
|---|---|---|
| `CLAUDE.md`, `PROTOCOL.md` (root) | outer | your orientation, and the rules you work under |
| `agentic_feature_discovery_framework/DECISIONS.md` | outer | why decisions were made, and what was rejected |
| `agentic_feature_discovery_framework/afd/` | **inner** | the framework itself — the thing being improved |
| `agentic_feature_discovery_framework/tests/` | **inner** | tests of the framework |
| `agentic_feature_discovery_framework/experiments/` | outer | your measurement work and its pre-registrations |
| `agentic_feature_discovery_framework/DESIGN.md` | outer | your record of what those measurements found |

**`experiments/` and `DESIGN.md` are outer-loop work sitting inside the
framework folder. That is historical, not logical.** They are deliberately not
moved: the experiments import `afd` by relative path and pytest is run from
that directory, so relocating them breaks working code to buy a tidiness that
fixes no actual problem. Know the split; do not reorganise for it.

`PROTOCOL.md` sits at the root beside this file rather than in the framework
folder, because it governs whoever changes the framework, not the framework.
`DECISIONS.md` is the one inconsistency — it is outer-loop work at the
framework level. Same reasoning as above: not worth a move.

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
python -m pytest tests/ -q -p no:faulthandler    # expect 64 passed
```

Run pytest from `agentic_feature_discovery_framework/`, not the repo root:
collection fails from the root on import paths.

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

9. **Never quote a single run as a result.** A run's holdout delta is a draw
   from a wide distribution: the oracle spreads 5-24× across seeds, and the
   IEEE deployable gain has a standard deviation equal to its mean. What
   decides a run is mostly whether the planner happens to find the group key
   the signal lives in — measured at r = 0.91. Replicate across seeds and
   report mean, sd and the sign count. Invariant 1 stops the loop fooling
   itself; this one stops *you* fooling yourself one level up. See DESIGN.md
   Part 3, "How stable is a single run?".

## Inside the framework (the inner loop)

Paths below are relative to `agentic_feature_discovery_framework/`.

```
afd/
  contracts.py     shared dataclasses; the only vocabulary agents exchange
  dsl.py           41 typed ops (31 causal), compiler, canonicaliser
                   5 of them are the bounded-lookback family, registered but
                   WITHHELD from the default op set -- see item 9
  data/            schema inference, IEEE loader, planted-signal oracle
  validate/        AST allowlist, sandboxed execution, leakage detection
  evaluation/      purged time folds, single-use holdout, paired scorer
  memory/          append-only JSONL, canonical dedup
  agents/          planner (control + LLM), rule critic
  orchestrator.py  the loop; the only component that spends budget
legacy/            the original skeleton, kept for reference. Do not extend.
```

## State of play

**THE ACCEPT GATE CHANGED ON 2026-08-07.** `noise_estimator` moved from
`quantile` to `mean_plus_3sd`. The bar now admits 1 worthless feature in 32
instead of 1 in 7, at a cost of 4.6% of expected recall on the oracle. Use
`noise_estimator="quantile"` to reproduce a pre-change run; never mix the two
in one comparison.

**Current headline numbers, re-measured under the new gate (item 15):**

| | Mean | sd | Positive | Accepted/run |
|---|---:|---:|---:|---:|
| IEEE causal, n=5 | **+0.00537** | 0.00549 | 4 / 5 | 3.40 |
| Oracle plain, n=26 | **+0.03299** | 0.01642 | 26 / 26 | 5.96 |

Zero contaminated features in both arms. **One of the five IEEE runs now accepts
nothing** — that is a real outcome under the stricter bar and is counted as
delta 0.0, not dropped. Neither arm differs resolvably from its pre-change value
(t = 0.27 and −0.73), so the gate change did not measurably move the end-to-end
result in either direction; what it clearly did was halve the accepted set on
IEEE, 30 features to 17.

**Working and measured, over five seeds.** On IEEE-CIS with `--ops causal`, the
holdout AUC gain is **+0.00451 ± 0.00208**, positive in 5 of 5 runs (sign test
p = 0.031) with **zero contaminated features in all five**. The direction is
established; the magnitude is not — the sd equals the mean. The +0.00568 quoted
before was one run, near the 80th percentile of that sample. With `--ops all`
+0.00794, but 4 of 8 features saw the holdout period; that figure is also a
single run and its variance is unmeasured.

**Not yet run: the LLM arm.** `LLMPlanner` is written and wired but has never
executed. It needs `pip install anthropic` and an API key. The control arm
(`TemplatePlanner`, no LLM) is what produced every number so far, and it exists
so the only defensible claim — *LLM planning beats random type-correct sampling
at equal evaluation budget* — stays falsifiable.

**Done and rejected: precision at a fixed review capacity.** It is measured on
every fit at 0.5/1/2% and reported beside AUC, and `--metric precision` works.
It cannot drive the accept gate: its noise band is wider than the effects it
judges, on the oracle and on IEEE-CIS both. The gate stays on AUC. The question
behind the idea — does AUC credit ranking no one acts on? — is still open,
because the measurement is not precise enough to answer it.

**Item 12: two named fixes dead on arithmetic, the third survives a free audit
as a small effect.** An expected-cost function at a fixed cut is an affine map of
precision@k, so snr is identical for every benefit/cost pair (deviation
1.3e-13). "Raise n_seeds for the precision reading only, since scoring is free"
is false: scoring is free, `n_seeds` buys fits. **The third — averaging precision
over capacities — was expected to die the same way (nested prefixes → high
correlation → inert) and did NOT** (`experiments/precision_averaging_audit.py`,
free, 3902 recorded oracle features). The gate reads the capacity *deltas*, which
correlate at only rho=0.20, so averaging cuts the per-fold sd 32%. But it lifts
signal snr +22% and near-null +15%, a net separation gain of only **~6%** —
real, not inert, but small against a band wider than the effect. Whether 6%
suffices needs a pre-registered band measurement on null fits (bar first); not
run. **Do not substitute repairs for the dead two** — the obvious ones were
thought of after seeing which the arithmetic killed, so they need their own
pre-registration. The question under item 12 — does AUC credit ranking no one
acts on? — survives all three.

**Done and unresolved: item 8, a cardinality-aware prior over group keys.**
Built, pre-registered, run at 26 seeds per arm against decoy keys. sd ratio
0.829 against a bar of 0.67 (p = 0.18) — no pass, and not a refutation either.
The prior finds the *class* of useful keys but moves budget onto decoys of the
same cardinality, so it dilutes rather than concentrates. `--key-prior` is in
the code, off by default. It was not re-tuned: one shot per pre-registration.

Two results outlive it. The r = 0.91 key-selection model made a correct advance
prediction (0.801 predicted, 0.829 observed), so it survives intervention and
not just observation — future sampler changes can be costed from a free
proposal-level measurement before spending any runs. And the oracle variance is
now measured at n = 26 rather than n = 5.

**Done 2026-08-15: item 8 successor (within-key-structure prior) — built,
free-costed, KILLED, no fits spent.** The successor ranks keys by shape plus a
target-free within-key structure statistic (null-adjusted ICC — raw ICC is
cardinality-confounded and was corrected mid-build, see DESIGN.md). It is in the
planner as `key_structure` + `structure_beta=4.0`, off by default, control path
bit-for-bit unchanged, 4 new tests. The free proposal-level costing (the same
predictor that costed item 8) at β=4.0: the prior **concentrates budget on
`card_id`** (mentions 7.28→13.44) and **cuts decoys** (20.38→12.00) — the
discrimination item 8 lacked — but **raises** the between-seed sd (4.23→6.00),
predicted holdout sd ratio **1.356** against the ≤0.67 bar. A multiplicative
reweight lifts mean and variance together, so it fails item 8's sd endpoint.
Free kill, decided by the written-first bar, second free-costing win this session
after item 11 IEEE. Cost of the additive form measured: near-unique share worse
than cardinality-only (0.146 vs 0.093). No successor named.

**Done 2026-08-07: items 5, 6 and 7 — and all three had a false premise.** The
pattern is worth knowing before you pick up the next item, because it recurred
three times in one session:

- **Item 6, recovery metric.** Fixed properly (rank correlation, one-to-one
  bipartite matching) and it changes no number: value and string matching agree
  on all four recorded runs. The stated reason for the item — that `mean_by`
  and `ratio_to_mean_by` on the same key are "the same mechanism" — is false at
  |rho| = 0.001.
- **Item 5, screening on 50k vs evaluating on 120k.** Real and negligible:
  1.5% of `CONSTANT` rejections on the oracle, a *net* one candidate in 881 on
  IEEE. A full-size screen costs +9% wall-clock. On IEEE the item's stated
  mechanism is also wrong — the affected features are `round_to(V…)` terms
  caught by non-stationarity in a time-contiguous slice, not group keys.
  `execute_sample_rows` stays at 50k.
- **Item 7, the noise band.** The one with real content. The bar has CV 0.21
  and **admits 14.6% of held-out nulls** — "0.95 quantile" names the estimator,
  not the false-accept rate. The band now reports its own interval; the
  estimator was deliberately *not* changed, because the numbers that would
  justify changing it were measured on the oracle and have been read. That is
  item 13.

**Done 2026-08-08: the fold count, and a near miss on the outer loop.** More
folds lower the bar (0.782×) and raise oracle recall 0.792 → 0.890 at 2× the
fits (item 17), but the gain is not free — the null distribution gets
heavier-tailed and the false-accept rate rises 0.0448 → 0.0580 (item 18).
`n_folds` **stays at 3**.

Then item 19 was opened to "re-decide with a relative rule and more seeds". Item
18 had pre-registered two constraints; the absolute one failed and **the
relative one passed**. So that successor was the failed rule dropped and the
passing one kept, with the verdict fixed before any seed was spent. **It is
deferred, not costed** — see item 19 and PROTOCOL.md Rule 7. Do not run it
without owner sign-off or an endpoint chosen before the result.

**Done 2026-08-08: item 9, bounded-lookback ops — built, measured, withheld.**
Five rolling-window ops are in `afd/dsl.py` and are kept OUT of the default op
set by `exclude_ops=WINDOW_OPS` in the CLI; adopting them is deleting one line.
At proposal level over 60 seeds the five-signal hit rate moved 0.357 → 0.383,
t = 1.05 against a bar of 2 — unresolved. Dilution of the existing signals is
undetectable (ratio 0.972); what binds is that 14% of proposals reach the
family and scatter over 27.9 distinct forms per run, because each op carries a
four-value window size. **n = 60 was chosen because proposals are free, not
from a power calculation; the effect needs 218.** Cheap does not mean
sufficient.

**Done 2026-08-22: the n=218 successor — pre-registered, RUN, STILL UNRESOLVED;
the n=60 pilot was optimistic.** `window_ops_218_prereg.md` fixed n=218 (the
number above) before running, read once. Five-signal hit rate A 0.357 / B 0.368,
paired **+0.011, t = 0.84** — the gap *shrank* from the pilot's +0.026 (arm A
identical; arm B fell 0.383 → 0.368 under the extra 158 seeds). VETO passes (ratio
0.943). So "+0.027 needs 218" was a projection off an underpowered pilot; the true
proposal-level effect is small and unresolved at power. **Window ops stay
withheld, now on a powered basis.** Textbook underpowered-pilot regression — a
reminder for the next "just run more seeds" temptation.

**Done 2026-08-15: item 9's other half — `qbin` (quantile binning) built,
measured, withheld; string ops deferred.** `qbin(x, k)` buckets a numeric into k
quantile bands and returns a CATEGORICAL, so a continuous column can be a group
key at last. In `WITHHELD_OPS` beside the window family; two k-values [4, 10] not
four (the window scatter lesson). The oracle can only measure harm, not value —
none of its four planted signals needs binning — so the free 60-seed dilution
check is one-sided: ratio 0.991 (t = −0.30, veto bar 0.85), reachable at 8.5%,
**safe to carry withheld, value not oracle-measurable**. String ops deferred:
the datasets' categoricals are integer-coded, so no domain-free string primitive
has a column to bite on. **The planner-PROMPT domain knowledge the owner wants is
NOT mine to write** — I know the oracle answer key verbatim, so I cannot author
fraud guidance and certify it is not reciting it (same conflict that forced the
agentic LLM arm). Left for the owner / an uncontaminated agent; see DESIGN.md
item 9.

**Done 2026-08-16: domain-knowledge prompt — built + pre-registered via an
uncontaminated agent, NOT run (owner starts it).** `LLMPlanner.domain_guidance`
splices a domain block into the prompt; empty by default gives a BYTE-IDENTICAL
prompt to item 10's arm (gated by `tests/test_domain_prompt.py`). The text
(`experiments/domain_guidance_v1.txt`) was written by a cold sub-agent with 0 tool
uses that never saw `synthetic.py` — general fraud principles, no dataset/column,
placed verbatim; that provenance is the validity claim. `domain_arm.py` +
`domain_arm_prereg.md`: generic vs domain, oracle, fresh seeds 300–311, paired
`domain − generic`, losing condition |t|<2. **Reversal recorded: oracle-ONLY, not
"real data" as I first said** — two bullets name PaySim's own mechanisms, so this
text is disqualified from refereeing PaySim (and IEEE is out for training-data
contamination). Owner reviews the pre-reg, then starts the 12-seed × 2-arm run.

**RESULT 2026-08-16, RETRACTED 2026-08-17: the domain-arm run was CONFOUNDED.**
It measured generic +0.05562 vs domain +0.03928 (t = −16.55) and was first written
up as "domain guidance hurts". **That is withdrawn.** `_accepted_exprs` built the
memory store from a per-seed token SHARED across both arms, so generic (which ran
first) populated the "do NOT propose again" list and the domain arm was forbidden
from re-proposing generic's accepts — including the plain planted-signal winners.
Arithmetic on `domain_arm.json`: 22 of the domain arm's 31 recovery misses are
signals generic had already claimed; domain never out-recovers generic. So the
domain<generic gap is substantially an arm-order artifact, not a guidance effect;
the verdict is withdrawn (neither supported nor refuted). **Item 10 and matched-k
use the same code but their first arm is the control `TemplatePlanner`, which
IGNORES memory — so their LLM wins are only made more conservative, not inflated;
those stand, this is a note on them.** Fix landed: `_accepted_exprs(..., arm=...)`
gives each arm its own store (regression test `tests/test_arm_isolation.py`); a
corrected re-run needs owner sign-off. Also corrected: the earlier "prompt hashing
is not stable / set-iteration ordering" claim was FALSE (rendering is
byte-identical across processes; verified), and seed 303's re-run re-issued the
DOMAIN arm's prompts, not the generic arm's. See DESIGN.md item 9 result.

**CORRECTED v2 2026-08-17 (owner ran it): domain guidance is NEUTRAL — UNRESOLVED,
as pre-registered.** Fresh seeds 312–323, per-arm stores (`domain_arm_v2.json`,
`domain_arm_v2_prereg.md`). generic +0.05682, domain +0.05680, paired **−0.00001,
t = −0.05, 5/12**; recovery generic 0.771 / domain 0.812 (level, not the confounded
0.35). The fix was verified live: the domain arm's first prompt showed 0 candidates
on record. So the v1 "domain hurts, t=−16.55" was 100% a shared-store artifact; the
"over-elaboration" and "oracle poor referee for breadth" interpretations are also
withdrawn. **Honest answer to the owner's question: on the oracle, general fraud
guidance in the prompt neither helps nor hurts the strong LLM planner at equal
budget.** Generalization to richer real data stays unmeasurable (IEEE/PaySim out).

**Done 2026-08-08: item 11, the first external baseline — OpenFE, both venues.**
OpenFE is installed and runs; featuretools, AutoFeat, CAAFE and LLM-FE are each
blocked for a different reason (see item 11 for the matrix). The holdout now
serves a **declared arm set** — `take_holdout_for(arms)` plus `confirm_arms` —
because the old guard did not stop the real failure: score afd, read the number,
then add OpenFE with a fresh protocol object. **Oracle** (pre-reg `453e94b`): afd
+0.03199 (12/12) vs OpenFE −0.00175 (1/12), t = 6.17 — but a weak win, because
OpenFE builds nothing from `TransactionDT` and treats `card_id` as a number, so
two of the four planted terms are outside what it can express; the oracle does
not referee it fairly. **IEEE fork B** (pre-reg `8a49a4a`, owner chose it): afd
−0.00036 vs OpenFE +0.00022, t = −0.75 — **unresolved, both at zero.** The
finding is that afd (clears its band only near 120k) and OpenFE (OOMs at 120k
under the memory cap) **have no overlapping working row count** — a real venue
needs a bigger box or a base set that shrinks OpenFE's frame. One shot each; see
DESIGN.md item 11 and Part 3.

**Read the items sceptically.** Several were written from a plausible mechanism
rather than a measurement, and the cheap check usually costs minutes. Measure
the premise before building the fix.

**Done 2026-08-10: item 10, the agentic LLM arm — and it needs no API key.**
The owner directed it and identified that the LLM planner was always meant to be
an **agent in the loop**, not an `anthropic` API client. `AgentBridgeClient`
wires the agent as the `client` LLMPlanner already accepts: the framework writes
each prompt to a file and blocks, a cold sub-agent fulfils it from the file
alone, the orchestrating session routes without ever reading a prompt or a
proposal. Six oracle seeds (100-105), both arms at equal budget:

| | Mean | sd | Recovery | Positive |
|---|---:|---:|---:|---:|
| control (random) | +0.01359 | 0.01470 | 0.208 | — |
| **llm (agentic)** | **+0.05321** | 0.00765 | 0.750 | **6/6** |

Paired +0.03962, se 0.00630, **t = 6.29 → LLM beats control**, resolved at n=6
because the effect is large. Says nothing about IEEE (training-data
contamination) or a deployment budget. The within-arm observation stands:
control's gain correlates 0.89 with its feature count, the LLM's does not.

**Done 2026-08-15: item 10 matched-k follow-up — the advantage is per-feature
quality, not count.** Pre-registered (`experiments/matched_k_holdout_prereg.md`,
runner committed before any number), fresh seeds 200–211, config identical to
item 10, four arms on one holdout per seed, matched by construction
(`accepted_llm[:k_control]` in acceptance order). **At equal k the LLM still
wins: paired `llm_matched − control` +0.02574, se 0.00664, t = 3.88, 11/12** —
so the item-10 edge is NOT explained by feature count. The sharpest number:
`llm_matched` +0.05053 at k̄ 4.83 vs `llm_full` +0.05353 at k̄ 20.83 — **the
LLM's first ~5 accepts carry ~94% of its gain**; the other 16 add +0.003. This
does not retract the 0.89 within-arm observation (it stands); it resolves the
matched contrast the dev-fold test could not. A side observation, recorded not
acted on: control's holdout gain (sd 0.017, 2× the LLM's) collapses on low-k
seeds — gate-admitted, validation-overfit features delivering ~0 on the holdout,
seen end-to-end for the first time. **Seeds 200–211's holdout is now spent.** The
LLM-arm pre-reg `5b90654` was still Claude-written, not owner-reviewed — worth
the owner's eyes.

## Direction

The owner wants this specialised for **transaction fraud**, not kept general.
Domain knowledge in the op set and planner prompt is wanted. The line to hold:

- Allowed: "aggregations over an entity key matter in fraud" — domain knowledge.
- Not allowed: "use `card1 + addr1 + D1n` as the key" — the answer to one
  dataset. IEEE-CIS solutions are public, so hard-coding known-good features
  turns discovery into recitation and destroys the research claim.

**Done 2026-08-10: PaySim is the second fraud dataset.** `--dataset paysim`
loads it through `afd/data/paysim.py`; the 471 MB CSV is gitignored under
`data/raw/` and caches to parquet on first load. It is deliberately unlike
IEEE — mobile-money transfers, not card purchases; the signal is balance
errors, not card-history aggregation; fraud is ~0.13% and only in TRANSFER and
CASH_OUT. Two things it forced into the framework, both general improvements:
`--purge-seconds` (PaySim's time grain is 1 hour, so the 1-day default purge is
wrong for it), and the discovery that its dense early steps need a ~1M-row
sample for the temporal folds to have enough distinct time values. See
DESIGN.md "PaySim". A third fraud dataset (Sparkov) would still add value, but
the single-dataset threat is now lifted.

**Done 2026-08-15: PaySim feasibility, no holdout spent — a discovery study is
premature.** `--no-holdout` was added (suppresses final scoring; reports the
band, wall-clock and gate throughput) so a dataset can be probed without seeing
a holdout delta that a later study could be tuned to flatter. On PaySim at 1.06M
rows the band is **0.00385** (tighter than IEEE's ~0.005, so resolution is fine)
and a run costs ~18.5 min, but **0 of 72 causal proposals cleared the gate**:
the best reachable feature is +0.00216, 56% of the band. The signal is real
(21/26 evaluated features positive) but too weak, because the mule aggregation on
`nameDest` is starved at the 50k screen and the balance-error arithmetic is
redundant with the raw balances in `paysim-core`. The fix is a study-design
change (screen the aggregations on more rows, or a base set without the raw
balances), argued in a pre-registration — not a knob turned until PaySim
accepts. See DESIGN.md "PaySim feasibility check".

**Done 2026-08-21: PaySim discovery study — H1 SUPPORTED, the loop rediscovers
the balance-error signal.** The feasibility fix, pre-registered and owner-run.
New CLI base `paysim-core-nobalance` = `[step, type, amount]` (= `PAYSIM_CORE[:3]`,
balances dropped from the base but kept in the frame); `--ops causal`, 1.06M rows,
five fresh seeds (0–4), one holdout each. **Mean holdout gain +0.10188, positive
5/5, a balance-derived feature accepted every seed (23.6 avg), zero contamination**
(`any_non_causal` false, all `severity ok`, `holdout_uses 1`). Two framings the
result forces, both from the advisor: **(1) the +0.10 is a saturation artifact** —
AUC hits a ~1.0 ceiling because PaySim's balance-error signature is
near-deterministic, so the tight 5-seed spread is a shared ceiling, NOT an
invariant-9 precision estimate; the study answers a yes/no discovery question,
not a magnitude. **(2) the base is strong, not gutted** — `[step, type, amount]`
already scores 0.897 AUC (`type` carries most; PaySim fraud is TRANSFER/CASH_OUT),
so the finding is that a 0.897 baseline still leaves the balance-error signal
undiscovered and the control sampler finds it unaided. Feasibility's "redundant
with the raw balances" is now confirmed BY INTERVENTION: removing those four
columns flipped the gate 0 → 22–29 accepts. **Discovery-capability claim only, not
deployment value** (a deployed model keeps balances and gets this for free). See
DESIGN.md "PaySim discovery study".

**Done 2026-08-22: PaySim LLM arm — pre-registered, stage 1 RUN, FAILED; closed on
PaySim, no holdout spent.** Tests whether item 10's oracle LLM-beats-random edge
transfers to PaySim. The design used `paysim-core` (balances IN, so balance-error
is redundant → reciting PaySim's public signal is worthless), leaving the
`nameDest` mule aggregation as the only reachable route (general domain reasoning,
not recitation). Stage 1 (free) scored the family's unscreened ceiling — 8
pre-specified well-specified destination aggregations, `score_feature` on the full
1.06M frame — against the per-seed band: **best clears on 0/3 seeds (8/12/28 % of
band)**. Most of the family is *negative* (destination aggregation hurts on
`paysim-core`, the balance redundancy again), and the one non-negative member
aggregates a balance, not a velocity — there was no separate mule story. So **both
PaySim venues fail in opposite directions**: `paysim-core` sub-band,
`paysim-core-nobalance` saturates random 5/5. PaySim cannot host an LLM-vs-control
contrast; the item-10 oracle result stands alone. No third venue proposed (a base
tuned between the two is the search the design avoids). See
`experiments/paysim_llm_arm_prereg.md` (status FAILED).

## Working style the owner has asked for

- Write in ASD-STE100 Simplified Technical English: short sentences, active
  voice, simple words.
- Prefer running experiments over building more scaffolding.
- Avoid over-engineering. Cut dead code rather than keeping it "just in case".
- Report failures plainly. Several results in `DESIGN.md` are negative and are
  stated as such; keep it that way.
