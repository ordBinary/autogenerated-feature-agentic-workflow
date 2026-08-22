# DECISIONS.md

Why things are the way they are. `DESIGN.md` records what was measured and what
is still open; `git log` records what changed. Neither records what was
*considered and dropped*, and neither records decisions that were settled
mid-session and never became a commit of their own. That is what this file is
for. It is an additive layer: where DESIGN.md or a commit body already carries
the reasoning, the entry points at it instead of restating it.

> Entries marked `recalled` come from a conversation with no surviving
> transcript. They are one participant's recollection, written after the fact,
> and cannot be checked against any artifact. Treat them as weaker evidence
> than the git-backed entries — if a recalled entry contradicts a commit, the
> commit wins.

**69 entries: 55 git-backed, 14 recalled.** Entries are
chronological; recalled ones sit in the same sequence, flagged only by
`Source:`.

A note on attribution before you read. Almost every decision here was made by
Claude working unattended, and most of the corrections to Claude's own work
were caught by Claude rather than by review. **Fourteen came from the owner**, all
marked `owner instruction` in `Trigger:` — four on 2026-08-06 (cutting the
sampling prior back after challenging its size, moving the endpoint from the
mean to the spread, stopping at UNRESOLVED without re-tuning, leaving the LLM
arm unrun), five on 2026-08-07 (moving the rules into the repository,
correcting the refuted-explanation count, adding PROTOCOL.md §5 over Claude's
objection, stating the reader's role in CLAUDE.md, and adding the consistency
checker), two on 2026-08-10 (directing the agentic LLM arm to run and
identifying that the API key was never required; and adding PaySim as the
second fraud dataset), two on 2026-08-21 (directing the pre-registered
PaySim discovery study to run, spending its holdout; and directing stage 1 of
the keys-out-of-base test), and one on 2026-08-22 (directing stage 1 of the
PaySim LLM arm). Do not read this file as a
record of a directed project.

---

## 2026-07-29 — Features are restricted expressions, not generated code

**Context:** The loop needs to propose features an LLM can write and a machine
can execute. The obvious approach is to let the planner emit Python.
**Chose:** A typed expression language (`afd/dsl.py`). A feature is one
expression, no imports, no assignment, no attribute access.
**Rejected:** Generated Python, rejected because it makes target encoding
expressible. With a DSL where no op accepts the target as an argument, target
encoding is *unexpressible* rather than merely discouraged — the single most
common way an automated loop fools itself is removed by construction rather
than by a rule someone has to enforce.
**Trigger:** Design reasoning, not measurement.
**Reversible?:** No, in practice. The validator, compiler, planner, canonical
dedup and the safety boundary all assume it. Reversing means rewriting
`validate/`, `dsl.py` and both planners.
**Source:** `dc9dcd0`

## 2026-07-29 — One op registry, read by validator, compiler and planner alike

**Context:** Three components need to agree on what operations exist.
**Chose:** A single registry in `afd/dsl.py`. Adding an op is one entry there
and nothing else.
**Rejected:** not recorded. The commit states the choice and its benefit ("so
the three cannot drift") but no alternative is named.
**Trigger:** Design reasoning.
**Reversible?:** Cheap to reverse but pointless; this is invariant 5.
**Source:** `dc9dcd0`

## 2026-07-29 — Acceptance is judged against a per-run noise band, not a fixed threshold

**Context:** Something has to decide whether a measured gain is real.
**Chose:** Score deliberately worthless features on the same folds each run,
and use their spread as the bar.
**Rejected:** A fixed threshold, rejected on measurement — on IEEE-CIS,
reseeding moves AUC about as much as a mediocre feature does, so any constant
bar is either permanently too loose or too tight depending on the dataset.
**Trigger:** Measurement.
**Reversible?:** Yes, but it would reintroduce the failure it was built for.
Note the band has its own measured weakness (DESIGN.md item 7): at n_null=8 it
has CV 0.21 and admits 14.6% of held-out nulls.
**Source:** `dc9dcd0`

## 2026-07-29 — The holdout guard is enforced in code, not by convention

**Context:** The whole result rests on the holdout being scored once.
**Chose:** `TemporalProtocol` counts uses and raises on the second.
**Rejected:** Documenting the rule and trusting callers. Rejected because the
component being protected against is the loop itself, which optimises against
whatever it is scored on.
**Trigger:** Design reasoning.
**Reversible?:** Trivially, and it should not be. This is invariant 1.
**Source:** `dc9dcd0`

## 2026-07-29 — A control arm exists so the research claim stays falsifiable

**Context:** "LLM planning discovers good features" is unfalsifiable on a
generous dataset — 200 random features on IEEE-CIS will also find some.
**Chose:** `TemplatePlanner`, type-correct random sampling with no LLM, as the
arm the LLM must beat at equal evaluation budget.
**Rejected:** Reporting LLM-arm results alone, which is what most published
AutoFE work does and is precisely why it is hard to trust.
**Trigger:** Design reasoning.
**Reversible?:** No. Removing it removes the only defensible claim the
framework can make.
**Source:** `dc9dcd0`, and the module docstring of `afd/agents/planner.py`

## 2026-07-29 — `bagging_fraction` below 1.0, `feature_fraction` pinned at 1.0

**Context:** With both fractions at 1.0 plus `deterministic=True`, LightGBM
became a pure function of its input: every seed returned a bit-identical fit,
so nine pseudo-observations were treated as independent and snr was inflated
2×. That produced a false accept.
**Chose:** Re-enable row subsampling only.
**Rejected:** Re-enabling both. Rejected because appending an inert column
changes which columns each tree draws, so a worthless feature would move the
metric and exact pairing would break. Which *rows* are drawn does not depend on
column count, so row bagging restores seed variation with pairing intact.
**Trigger:** Measurement — the bug was found by running the system, not reading
it, and it was one of seven such defects.
**Reversible?:** No. This is invariant 2 and reversing it silently corrupts
every snr in the project.
**Source:** `dc9dcd0`

## 2026-07-29 — Memory defaults to an isolated store per run

**Context:** Cross-run dedup is correct for a continuing programme and fatal
for replicate runs, where the second run of a seed would reject everything the
first tried.
**Chose:** Isolated by default, `--memory-dir` to share deliberately.
**Rejected:** Persisting memory across runs by default — one of the seven
integration defects.
**Trigger:** Measurement.
**Reversible?:** Yes, per-run via the flag; that is the point.
**Source:** `dc9dcd0`, CLAUDE.md invariant 7

## 2026-07-29 — The original skeleton is kept under `legacy/`, not deleted

**Context:** The rewrite replaced essentially everything.
**Chose:** Preserve the skeleton in `legacy/`, marked "do not extend".
**Rejected:** not recorded. In tension with the owner's later stated
preference for cutting dead code rather than keeping it "just in case", and
nothing records why this case was treated as an exception.
**Trigger:** not recorded.
**Reversible?:** Trivially — delete the directory.
**Source:** `dc9dcd0`

## 2026-07-29 — Four documents merged into one DESIGN.md

**Context:** `workflow.md` and `architecture.md` described the loop in two
vocabularies that did not map onto each other; `REVIEW.md` ran 469 lines for a
project with one result.
**Chose:** One file, 907 lines down to 200.
**Rejected:** Keeping them separate. Rejected because overlapping documents
drift, and the volume was out of proportion to the evidence behind it.
**Trigger:** Owner's stated working style (prefer experiments over
scaffolding), applied by Claude without being asked in this instance.
**Reversible?:** Yes, but the merged history is in git only.
**Source:** `0b4010a`

## 2026-07-29 — Budget axes cut 7→4, critic rules 5→2

**Context:** Surface area was growing faster than results.
**Chose:** Remove `max_candidates`, `max_accepted`, `max_llm_calls`; remove the
stall detector, the verdict summariser and the diversity rule; drop
`TemplatePlanner.op_bias` and `bias_strength`.
**Rejected:** Keeping them. Rejected on evidence: the three budget axes never
stopped a run because `max_evaluations` always bound first, the stall detector
duplicated `Budget.patience_iterations`, the summariser restated the report,
and the diversity rule stayed silent on every run.
**Trigger:** Measurement — each was checked against actual run behaviour rather
than judged by reading.
**Reversible?:** Yes, from git history.
**Source:** `0b4010a`

## 2026-07-29 — All 30 DSL ops kept, after a count refuted the estimate that half were redundant

**Context:** The same simplification pass expected to cut the op set roughly in
half.
**Chose:** Keep all 30.
**Rejected:** Cutting the op set — rejected by its own evidence. Counting op
use across 306 recorded candidates showed every operation was exercised, from
`day_offset` (37 uses) to `delta_prev_by` (3).
**Trigger:** Measurement, and worth flagging as the earliest instance of the
pattern that recurs throughout this file: a plausible plan was checked before
being executed and turned out to be wrong.
**Reversible?:** Yes.
**Source:** `0b4010a`

## 2026-07-29 — The holdout causality audit reuses `future_information_test`

**Context:** The holdout needed a causality check. The framework already had a
leakage detector applied everywhere *except* the holdout — the one number the
reader is asked to trust.
**Chose:** Reuse the existing detector.
**Rejected:** Defining a second notion of causality specific to the holdout,
"since two definitions eventually disagree". This is the one commit in the
history that records an explicit rejection with its reason.
**Trigger:** Design reasoning.
**Reversible?:** Yes, and it should not be.
**Source:** `0701827`

## 2026-07-29 — Causal grouped operations added; `--ops causal` restricts to the deployable subset

**Context:** Grouped aggregations used the whole frame including future rows —
conventional on IEEE-CIS, but not something a live system can compute.
**Chose:** Six expanding-window ops over a key's *earlier* rows, a `causal`
flag on every Op (26 of 36 qualify), and a CLI switch.
**Rejected:** Filling the first row of each key with a group statistic.
Rejected because it puts the leak straight back; the first row of each key
returns null instead. That is now invariant 8.
**Trigger:** Design reasoning, verified by measurement — every causal op
reports `max_frac_changed` 0.0000 against `mean_by`'s 0.9334.
**Reversible?:** The ops could be removed, but `--ops causal` is the only
configuration that produces a deployable number.
**Source:** `7ce5260`

## 2026-07-31 — Data paths derive from the package location, with `AFD_DATA_DIR` to override

**Context:** `afd/data/ieee.py` resolved paths from a hardcoded `D:/` path, so
the repository ran only on the machine it was written on.
**Chose:** Derive from package location; environment variable to override for
machines storing the 710 MB dataset outside the checkout.
**Rejected:** A config file, or requiring the env var always. Rejected
implicitly — the commit records the chosen mechanism and its verification (a
clone to a separate directory) but names no alternative.
**Trigger:** A defect.
**Reversible?:** Yes, cheaply.
**Source:** `2d17a4b`

## 2026-07-31 — CLAUDE.md is the auto-loaded context file, holding the invariants

**Context:** A new session had to re-derive the project's context from the code.
**Chose:** One file loaded into every session: setup, run commands, state of
play, recommended next step, and the invariants that were each a bug at some
point.
**Rejected:** not recorded.
**Trigger:** Design reasoning.
**Reversible?:** Yes, but it is the entry point every session depends on.
**Source:** `2d17a4b`

## 2026-07-31 — The IEEE-CIS data stays out of git

**Context:** 710 MB of Kaggle competition data.
**Chose:** Gitignore it; `scripts/fetch_data.py` pulls from a public mirror.
**Rejected:** Committing it or using git-lfs. Rejected on licensing — "it is a
Kaggle competition dataset and is not ours to redistribute" — not on size.
**Trigger:** Design reasoning.
**Reversible?:** Yes, and should not be.
**Source:** `2d17a4b`

## 2026-07-31 — The CSVs are deleted and the download skipped when the parquet exists

**Context:** The CSVs are an intermediate step and ten times the size of the
parquet the code actually reads.
**Chose:** `fetch_data.py` becomes a no-op when the parquet is present; the
CSVs are deleted. Working folder 826 MB → 75 MB.
**Rejected:** Keeping the CSVs as a safety copy. Rejected because they are
reproducible from the mirror.
**Trigger:** Measurement (the size figures).
**Reversible?:** Yes — re-run the fetch script.
**Source:** `134406c`

## 2026-08-05 — Every fit is scored on all metrics, from one set of fits

**Context:** The question was whether precision at a review capacity should
replace AUC as the accept gate. AUC integrates over thresholds no fraud team
operates at.
**Chose:** Score each fit on every metric; read the gate off one of them.
**Rejected:** A second run per metric. Rejected because two runs differ by seed
noise as well as by metric, so the comparison would not be paired — and model
fits are the scarce resource.
**Trigger:** Design reasoning.
**Reversible?:** Yes, cheaply. The baseline cache stays valid when the gate
metric changes, because the metric changes how a fit is read, not how it is
made.
**Source:** `9507ac2`

## 2026-08-05 — The gate stays on AUC after the pre-registered condition failed

**Context:** `experiments/gate_metric_check.py` pre-registered the losing
condition before any number was seen: fails if the precision noise band does
not separate planted features from null columns.
**Chose:** Keep AUC; report precision at 0.5/1/2% beside it; keep
`--metric precision` working but not default.
**Rejected:** Switching the gate to precision@1pct. Rejected on the
pre-registered measurement — precision is step-valued, null columns move
precision@1pct by up to 0.021, more than any planted feature does, and the
strongest planted feature drops from snr 15.65 on AUC to 3.12.
**Trigger:** Measurement, against a condition written in advance.
**Reversible?:** The flag exists, but DESIGN.md item 12 says no result should
be quoted from it until one of three untried fixes passes the oracle.
**Source:** `186e809`, `experiments/gate_metric_check.py`

## 2026-08-05 — The `count_by` "helps ranking, not the queue" reading is retracted

**Context:** The precision write-up claimed `count_by(combine(card_id,
addr_id))` gains AUC and not precision, i.e. it helps ranking away from the
review queue — exactly the exposure the metric change was built to find.
**Chose:** Retract it. The effect is 27× smaller than the noise band at 1pct.
**Rejected:** Keeping the inference. Rejected because "the measurement cannot
resolve the feature at any capacity, and a measurement that cannot resolve an
effect is not evidence about where the effect lives" — the same diagnosis that
disqualified the gate disqualifies the inference drawn from it.
**Trigger:** Self-review, no new measurement. The number had not changed; the
reading of it had.
**Reversible?:** Only by a measurement precise enough to resolve the effect.
**Source:** `b7b46fd`

## 2026-08-06 — Item 10 is declared blocked rather than run underpowered

**Context:** Ten oracle runs put the between-seed sd at 0.0182 against a mean
run gain of 0.0270. At 5 seeds per arm the planned LLM-vs-control design
resolves 0.0405 — it cannot detect its own effect even if the LLM arm were
perfect and the control found nothing.
**Chose:** Block item 10.
**Rejected:** Running it as specified. Rejected because "a null result that
means nothing is worse than no result, because it reads like evidence".
**Trigger:** Calculation from measurement.
**Reversible?:** It was reversed, on 2026-08-06, when the variance was
re-measured at n=26. See the last entries in this file.
**Source:** `5fe0037`

## 2026-08-06 — Pairing is rejected for item 10, on a measured correlation

**Context:** `make_synthetic(n_rows, seed)` gives both arms the same data at
the same seed, so item 10 is a paired design and should be costed as one.
**Chose:** Cost it unpaired.
**Rejected:** Pairing. Rejected on measurement: across seeds the arms correlate
at **−0.48**, so the paired sd of the difference is *larger* than the unpaired
and the paired design resolves 0.0488 rather than 0.0405. Pairing is worse than
useless here.
**Trigger:** Measurement. The same commit also retracts "the arms do not
differ" as a null reported at a quarter of the resolvable effect — the document
was making the inference it warns about one paragraph later.
**Reversible?:** With n=5 that correlation is itself barely determined, so it
is a bound on how much pairing could help, not a mechanism. A better estimate
could reopen it.
**Source:** `b55641d`

## 2026-08-06 — Invariant 9 added: never quote a single run

**Context:** Every number in DESIGN.md Part 3 was a single run quoted as a
point estimate, and the variance measurement had just shown those draws span
5–24×.
**Chose:** Make it an invariant in CLAUDE.md.
**Rejected:** not recorded.
**Trigger:** Measurement. The framing is worth keeping: invariant 1 stops the
loop fooling itself against validation folds; invariant 9 stops the same thing
happening one level up, where nothing in the code can catch it.
**Reversible?:** No reason to.
**Source:** `473552c`

## 2026-08-06 — Item 8's premise is corrected rather than quietly restated

**Context:** Item 8 said "the sampler wastes budget on near-unique group keys",
generalising from IEEE. Measured over 200 planner seeds on both datasets: no
bare categorical column is near-unique anywhere, max c/n = 0.069.
**Chose:** Record the premise as false in DESIGN.md, then build a two-sided
prior — each side motivated by a defect measured on a *different* dataset. On
the oracle 15% of proposed keys are near-unique and all are keys the sampler
built; on IEEE only 1.4% are and the real waste is the reverse, uniform picking
over 46 categoricals of which most are 3-level flags.
**Rejected:** A leaf-only coverage prior penalising near-unique keys, which was
the first design and which the measurement showed would be inert at the leaves
and would miss the IEEE failure mode entirely.
**Trigger:** Measurement, run before writing the fix.
**Reversible?:** Yes — `--key-prior` is off by default.
**Source:** `45738a2`

## 2026-08-06 — The prior-off path must consume the rng identically

**Context:** Adding a prior to the CAT branch of the generator risked changing
the random draw sequence even when the prior was disabled, which would make
every previously measured oracle number non-reproducible and destroy the
control arm.
**Chose:** Split `_gen` into a dispatcher plus `_gen_raw`, so the disabled path
takes the pre-existing code path and draws in the same order. Verified against
`HEAD~1`: identical proposals and identical generated frame.
**Rejected:** Threading an `apply_prior: bool` parameter through the recursion.
Rejected as harder to verify — a flag has to be correct at every call site,
whereas a separate function is correct by construction.
**Trigger:** Claude's own risk assessment, prompted by an advisor consult.
**Reversible?:** Yes, but the verification would have to be redone.
**Source:** conversation 2026-08-06/07, recalled — no artifact. The
verification itself is recorded in `45738a2`; the design choice behind it is not.

## 2026-08-06 — Key cardinality is counted exactly, on the full evaluation frame

**Context:** The prior needs each candidate key's distinct-value count.
Counting on a subsample would be much cheaper.
**Chose:** Exact counts on the same frame the run evaluates on, memoised.
**Rejected:** A 20k-row subsample. Rejected because `c/n` would be biased
upward — card1's 8290/120k = 0.069 becomes roughly 0.18 on 20k — and the
`(1 - c/n)` term would then penalise the very keys the prior is meant to find.
That is DESIGN.md item 5's bug ("a key that looks near-unique in a 50k slice is
not near-unique in 150k") reappearing *inside the fix for item 8*. A run
proposes on the order of a hundred distinct keys, so exact counting is
affordable.
**Trigger:** Advisor consult, before any code was written.
**Reversible?:** Yes, and should not be.
**Source:** conversation 2026-08-06/07, recalled — no artifact. The reasoning
survives in the `frame_key_cardinality` docstring in `afd/agents/planner.py`.

## 2026-08-06 — Best-of-N weighted choice replaces rejection sampling with a reference scale

**Context:** The first implementation drew keys and accepted each with
probability `w/w_ref`, where `w_ref` was the best weight among bare categorical
columns — about 15 lines including a helper whose only job was to justify the
acceptance scale.
**Chose:** Draw `_KEY_TRIES` keys from the unchanged generator and pick one
with `rng.choices(drawn, weights=...)`. Same soft-prior semantics, no reference
scale to defend.
**Rejected:** The rejection-sampling version, dropped as unnecessary machinery
around an arbitrary constant.
**Trigger:** Owner instruction — the owner asked whether 139 lines was the
minimal version of a sampling prior or whether a generator refactor had come
along with it. It had, and part of it was avoidable.
**Reversible?:** Yes, from git history of `27a0c7c`'s parent.
**Source:** conversation 2026-08-06/07, recalled — no artifact.

## 2026-08-06 — The pre-registered endpoint moves from the mean to the spread

**Context:** The losing condition tested whether the prior raised the mean
holdout delta. But item 8 exists to cut the between-seed variance that blocks
item 10.
**Chose:** Primary endpoint is the sd of the holdout delta, failing unless it
falls by at least a third. The mean survives only as a veto — buying variance
reduction by making every run mediocre is not progress.
**Rejected:** The mean as primary. Rejected because a prior that lifts the mean
and leaves sd at 0.0182 would pass and unblock nothing.
**Trigger:** **Owner instruction.** Claude had written the mean endpoint and
was ready to run it.
**Reversible?:** No — reverting would reinstate a test that cannot answer the
question.
**Source:** `bc08a9a`, `experiments/key_prior_check.py`

## 2026-08-06 — The one-shot rule is read as binding the experiment, not the code

**Context:** Before the pre-registered run started, the weight function was
found to be broken. The owner's instruction was "do not adjust the prior and
re-run — one shot per pre-registration". Fixing it looked like it might violate
that.
**Chose:** Fix it, re-issue as v2, and record in DESIGN.md that v1 was
falsified *analytically before its one shot was taken*, in those words.
**Rejected:** Two alternatives. (a) Running v1 unchanged for four hours to
produce a result about a function already known to be broken. (b) Stopping and
reporting, which would have cost the night. The discriminator: the trigger was
the *peak of the weight function*, computable with zero runs and zero data, so
no outcome was consulted and the endpoint remained unmeasured.
**Trigger:** Claude's judgment, taken to an advisor first because the owner was
asleep and had given an explicit instruction that could be read either way.
**Reversible?:** The reasoning is auditable in `27a0c7c`'s body; if the owner
disagrees, the honest remedy is to discard the item 8 result entirely, not to
re-run it.
**Source:** conversation 2026-08-06/07, recalled — no artifact. The conclusion
is in `27a0c7c`; the deliberation is not.

## 2026-08-06 — The prior's decay term is replaced before the experiment runs

**Context:** v1 was `log2(c) * (1 - c/n)`. Both terms are the right quantities
— `(1 - c/n)` is exactly the non-null fraction of a causal expanding statistic
— but it decays linearly while `log2(c)` grows, so the product peaks at
**c/n = 0.098**. It rated a key grouping ten rows above `card_id`, and a key at
c/n = 0.5 above `addr_id`: it promoted the waste it was written to suppress.
**Chose:** v2, the shrinkage weight `m/(m+k)` with `m = n/c`, which decays like
1/c.
**Rejected:** Keeping `(1 - c/n)`; and a hard cardinality filter, rejected
because it would bar whole neighbourhoods of the search space — the same
failure the `_weight` cost comment already warns about, where a control arm
structurally barred from the good neighbourhood rigs the comparison.
**Trigger:** Calculation, confirmed by a diagnostic. The defect was catchable
in thirty seconds by tabulating the weight across c/n, and was not — it
surfaced in a diagnostic the pre-registration had filed under "cannot fail".
`tests/test_key_prior.py` now makes that tabulation a gate.
**Reversible?:** Yes, but the gate tests would fail.
**Source:** `27a0c7c`

## 2026-08-06 — A test asserting `card1` outranks `addr1` is deleted, not satisfied

**Context:** A gate test was written requiring the prior to rank card1 (8290
levels) above addr1 (266). Under v2 at k=10 it does not, because 8290 levels in
120k rows is 14 rows each and an expanding statistic over ~7 earlier rows is
thin.
**Chose:** Delete the assertion. The prior may rank two entity keys either way;
what it may not do is rate a 3-level flag above them.
**Rejected:** Tuning k until card1 won, and keeping the assertion. Rejected as
the IEEE-CIS answer key smuggled into a gate — CLAUDE.md's line between
"aggregations over an entity key matter in fraud" (allowed) and "use card1"
(not allowed, because IEEE-CIS solutions are public and hard-coding them turns
discovery into recitation).
**Trigger:** Claude's judgment, on re-reading its own test.
**Reversible?:** It should not be. If the ranking costs the prior the
experiment, that is a result.
**Source:** `27a0c7c`

## 2026-08-06 — `k = 10` is declared as a choice, not presented as inert

**Context:** A comment claimed any k from 5 to 30 left the key ranking
unchanged. The parametrised test falsified it.
**Chose:** State plainly what is and is not k-sensitive. Across k=5..30 the two
defects the prior exists to fix stay fixed; which *entity* key ranks top does
change.
**Rejected:** Leaving the "inconsequential constant" claim in place, and
tuning k. Both rejected — an undeclared free parameter that happens to be 10 is
a tuned parameter nobody is auditing.
**Trigger:** Measurement, by a test written to check a claim Claude had made.
**Reversible?:** k is a module constant; changing it needs the sensitivity
re-measured and re-declared.
**Source:** `27a0c7c`, `tests/test_key_prior.py`

## 2026-08-06 — Seed count raised 16 → 26 after timing a run

**Context:** n=16 was set assuming ~7 min per run, carried over from an IEEE
timing. A synthetic run with distractors was then timed at 2:43.
**Chose:** n=26 per arm, resolving an sd ratio of 0.60 at 80% power.
**Rejected:** Staying at 16. Rejected because the wall-clock measurement freed
budget that buys resolution.
**Trigger:** Measurement — and specifically *not* an outcome. The amendment was
recorded before any run of the experiment and before any holdout number from it
was seen; the endpoint and the bar did not move.
**Reversible?:** Not meaningfully; the runs are done.
**Source:** `e860c7d`

## 2026-08-06 — n = 26 rather than 30, for schedule margin

**Context:** At 2:43 per run, n=30 across three arms was also affordable
(~4 hours) and would have resolved a slightly smaller sd ratio.
**Chose:** 26.
**Rejected:** 30, rejected only to leave margin in an unattended overnight
window of unknown length. No statistical reason.
**Trigger:** Guess. This is the weakest-justified number in the item 8 work and
is recorded here because nothing else records it.
**Reversible?:** Only by re-running, which the one-shot rule forbids for this
pre-registration.
**Source:** conversation 2026-08-06/07, recalled — no artifact.

## 2026-08-06 — The prediction is logged before the run, and the run happens anyway

**Context:** The free proposal-level diagnostic predicted a holdout sd ratio of
0.801 against a pass bar of 0.67 — i.e. it predicted the experiment would not
pass. Four hours of runs would confirm a known answer.
**Chose:** Log the prediction to `experiments/key_prior_prediction.txt` first,
then run all arms.
**Rejected:** Cancelling the run and reporting the prediction as the result.
Rejected because r = 0.91 is *observational* across seeds and need not survive
an intervention on the sampler — so the run tests that model as well as the
prior, which is worth more than either alone. At 2:43 a run, the interventional
answer was affordable.
**Trigger:** Advisor consult raised cancelling; Claude decided against it.
**Reversible?:** N/A — and the prediction proved close (0.801 predicted, 0.829
observed), which is now the most valuable result of that session.
**Source:** `e24eda7`

## 2026-08-06 — A third arm is added, outside the pre-registered test

**Context:** The pre-registered comparison runs both arms *with* decoy keys.
But the seed count item 10 needs must come from the configuration item 10 will
actually run — the plain oracle.
**Chose:** Arm A, plain oracle, no prior and no decoys, explicitly marked as
not part of the pre-registered test.
**Rejected:** Reusing the 0.01819 figure from DESIGN.md. Rejected because it is
an n=5 estimate whose own CI is 0.60×–2.87×, too loose to size an experiment
with. Also rejected: deriving item 10's seed count from arm B, whose extra
decoy columns change the dataset.
**Trigger:** Claude's judgment, to answer the owner's actual question rather
than only the pre-registered one.
**Reversible?:** N/A. It produced +0.03622 ± 0.01562 at n=26.
**Source:** `e24eda7`, `2acd6de`

## 2026-08-06 — Item 8 is reported UNRESOLVED and not re-tuned

**Context:** sd ratio 0.829 against a pre-registered bar of 0.67, p = 0.18. The
design resolves 0.60, so the observation is neither a pass nor a refutation.
**Chose:** Report "unresolved" as a third outcome, record it in DESIGN.md, and
stop.
**Rejected:** Adjusting the prior and re-running — which was tempting, because
the mechanism was by then well understood and a fix was visible. Rejected on
the owner's instruction and on the pre-registration, which had already said in
advance that unresolved must be reported as unresolved, not as failure and not
as success.
**Trigger:** **Owner instruction**, reinforcing a rule written in advance.
**Reversible?:** A new pre-registration would be needed for any further
attempt; this one is spent.
**Source:** `2acd6de`

## 2026-08-06 — Item 10 stays unrun even though the same session unblocked it

**Context:** Arm A put the oracle at +0.03622 ± 0.01562 over 26 seeds, which
makes item 10 costable at 23 seeds per arm — the block that had stood since
`5fe0037` was gone. The machinery to start it was `pip install anthropic` and
an API key away.
**Chose:** Do not install the SDK, do not run the LLM arm. Report the seed
count and stop.
**Rejected:** Starting item 10 the same night on the grounds that it was now
unblocked and the budget existed. Rejected because the owner had ruled it out
in advance, and because item 10 needs its own pre-registration written before
any run — the same rule that governed item 8.
**Trigger:** **Owner instruction**, given before the result that would
otherwise have justified proceeding.
**Reversible?:** Yes, and it is the recommended next step in CLAUDE.md. It
needs the SDK, a key, and a pre-registration first.
**Source:** `2acd6de`, CLAUDE.md "state of play"

## 2026-08-06 — `--key-prior` stays in the code after the unresolved result

**Context:** The prior did not pass. Leaving unused machinery in the codebase
runs against the owner's stated preference for cutting dead code.
**Chose:** Keep it, off by default, documented as unresolved.
**Rejected:** Removing it. The reasoning at the time was that deleting it also
deletes the apparatus behind a recorded negative result, making that result
uncheckable — but this was never written down in the commit, and it is a
judgment the owner may disagree with.
**Trigger:** Claude's judgment.
**Reversible?:** Trivially. Deleting `--key-prior`, `key_prior_weight`,
`frame_key_cardinality` and `tests/test_key_prior.py` would remove it; the
DESIGN.md write-up would then reference code that no longer exists.
**Source:** conversation 2026-08-06/07, recalled — no artifact.

## 2026-08-07 — The outer-loop rules move into the repository as PROTOCOL.md

**Context:** The rules lived in a machine-local memory store outside the
repository. A clone on another machine, or a lost memory directory, got the
code without the rules that keep its results honest — and unlike a file, memory
cannot be reviewed in a diff or argued with in a pull request.
**Chose:** `PROTOCOL.md` at the repository root, beside CLAUDE.md and outside
`agentic_feature_discovery_framework/`, because the rules govern whoever
changes the framework rather than the framework itself. The memory entry is
reduced to a pointer holding no rules of its own, and the file states that it
wins any disagreement with memory.
**Rejected:** Three alternatives. (a) Leaving the rules in memory — rejected as
machine-bound and unreviewable. (b) Putting them inside
`agentic_feature_discovery_framework/`, rejected because it would file
outer-loop rules alongside the thing they constrain. (c) Keeping memory as a
second copy of the rules, rejected because two copies drift and neither is
then authoritative — the same reasoning that merged four documents into
DESIGN.md on 2026-07-29.
**Trigger:** Owner instruction.
**Reversible?:** Cheaply, but the memory copy would have to be restored as the
source of truth and would become machine-bound again.
**Source:** conversation 2026-08-07, recalled — no artifact beyond the commit
that adds `PROTOCOL.md`.

## 2026-08-07 — DESIGN.md's refuted-explanation count corrected from two to three

**Context:** `b55641d` retracted "the arms do not differ" on 2026-08-06, but
only in the analysis section. The Part 3 summary paragraph still said "two
wrong explanations" and still carried the retracted sentence as its conclusion,
five lines after the retraction. Writing `PROTOCOL.md` from that paragraph is
what exposed it.
**Chose:** Correct the count to three, list the three as an enumerated list,
and state what distinguishes the third: the first two were refuted by
replication, the third needed no new data — it was refuted by computing what
the design could resolve. Noted in the text that the third is the subtler error
because it looks like the cautious reading.
**Rejected:** Two alternatives. (a) Leaving it as found, which is what was done
one commit earlier on the grounds that a protocol document should not edit the
evidence it cites — reversed on the owner's instruction, and the reasoning was
weak anyway, since leaving a known error in place to protect the neutrality of
a different file serves nobody. (b) Deleting the retracted sentence without
raising the count, which would have hidden the third failure instead of
recording it, in breach of protocol rule 2.
**Trigger:** Owner instruction.
**Reversible?:** Trivially, from git.
**Source:** conversation 2026-08-07, recalled — no artifact beyond the commit
that makes the correction.

## 2026-08-07 — "Write from it to find out it is stale" added to PROTOCOL.md as §5

**Context:** The DESIGN.md miscount survived the commit that caused it and a
day of the document being read and cited, then surfaced within minutes of
PROTOCOL.md being drafted from the same paragraph. Claude reported the pattern
but declined to add it, on the grounds that one instance is not evidence a
technique generalises.
**Chose:** Add it, with the evidence level stated in the section itself: one
instance, found by accident, never deliberately tested, and an explicit
instruction to delete the section if it catches nothing over the next several
documents. The mechanism is stated plainly rather than dressed up — a sentence
can be read past but cannot be restated without being parsed.
**Rejected:** Two alternatives. (a) Leaving it out, which was Claude's own
position and was overruled; the counter-argument is that the technique costs
nothing because the second document is being written anyway, so the usual bar
for adopting a method does not apply. (b) Stating it as an established
practice, rejected because n=1 and because a protocol file that overstates its
own evidence is committing the error it exists to prevent.
**Trigger:** Owner instruction, reversing Claude's stated judgment.
**Reversible?:** Trivially, and the section says under what condition it should
be removed — which is more than most rules here specify about their own
retirement.
**Source:** conversation 2026-08-07, recalled — no artifact beyond the commit
that adds the section.

## 2026-08-07 — CLAUDE.md states the reader's role, and the layout split is documented rather than fixed

**Context:** CLAUDE.md gave setup, conventions and the next step, but never
said what Claude's role in the project is — every session had to infer it. The
inner/outer loop distinction the whole project rests on appeared nowhere in the
file loaded into every session. Separately, the folder layout does not track
that distinction: `experiments/` and `DESIGN.md` are outer-loop work sitting
inside the framework folder.
**Chose:** Two new sections at the top of CLAUDE.md — "Your role" (you are the
outer loop; the inner loop defends itself in code; nothing defends the outer
loop; PROTOCOL.md is not optional) and "Where things live" (a table mapping
each path to a loop). The layout is **documented, not changed**.
**Rejected:** Moving `experiments/` and `DESIGN.md` to the root so the folders
match the concepts. Rejected because the experiments import `afd` by relative
path and pytest is run from the framework directory, so the move breaks working
code to buy tidiness that fixes no actual problem. Recorded here because it is
the kind of cleanup a future session will otherwise propose again, and the
answer should not have to be re-derived. Also rejected: leaving the existing
"Where things are" heading in place, which would have sat next to a new "Where
things live" and confused both — renamed to "Inside the framework (the inner
loop)", content unchanged.
**Trigger:** Owner instruction.
**Reversible?:** The sections, trivially. The layout decision holds until
someone is willing to fix the import and test paths in the same change.
**Source:** conversation 2026-08-07, recalled — no artifact beyond the commit
that adds the sections.

## 2026-08-07 — DECISIONS.md gets a consistency checker, deliberately narrow

**Context:** The header counts in this file were wrong four times in a row.
Every time the cause was the same — an entry was added and the header was not
updated — every one was found by hand afterwards, and one survived a commit.
Claude reported the error rate and declined to build anything, on the grounds
that it had not been asked for.
**Chose:** `scripts/check_decisions.py`, at the repository root beside
`fetch_data.py`. It checks entry count, evidence-class split, owner-decision
count, six fields exactly once per entry, chronological order, commit hashes
resolving, and the recalled-evidence warning being present and unreworded.
Verified by breaking the file five ways and confirming each is caught.
**Rejected:** Three alternatives. (a) A pytest case in
`agentic_feature_discovery_framework/tests/`, which would have run with the
existing 74 for free — rejected because those are inner-loop tests of the
framework, and CLAUDE.md had just documented that split; a doc-consistency
test there would contradict it one commit later. (b) A git pre-commit hook,
which would make it automatic — not taken, because hooks are local and
uncommitted, so it would enforce nothing for anyone else and would hide the
fact that the rule is still voluntary. (c) Checking more, such as whether a
`Rejected:` field is *substantive* rather than present — rejected as
unmeasurable; a checker that guesses at quality gives false confidence.
**Trigger:** Owner instruction, after Claude raised the error rate and did not
act on it.
**Reversible?:** Trivially — delete the script and one paragraph of
PROTOCOL.md section 6.
**Source:** `scripts/check_decisions.py`, and PROTOCOL.md section 6

## 2026-08-07 — Recovery matching moves to rank correlation; the reason for doing it was false

**Context:** DESIGN.md item 6 said the recovery metric was broken: it compared
canonical strings, so a planted mechanism found under a different expression
scored as a miss. The evidence given was a run that accepted
`mean_by(TransactionAmt, card_id)`, described as "the same card-aggregate
mechanism" as the planted `ratio_to_mean_by(TransactionAmt, card_id)`.
**Chose:** Build the fix — materialise both sides, pair by absolute Spearman
rank correlation, assign one-to-one with
`scipy.optimize.linear_sum_assignment` — then **measure it against the four
recorded oracle runs before writing it up**. It changes none of them. The stated
reason for the item is also false: the two expressions rank the rows at
|rho| = 0.001, sharing a group key and nothing else. Kept anyway, because the
fragility is real (`zscore_by` sits at |rho| = 0.994 against the planted ratio
and string matching calls it a miss), and closed as a correctness improvement
with **no measured effect** rather than as recovered credit.
**Rejected:** Four alternatives. (a) Shipping it with the write-up the item
implied — rejected because the four-run comparison had not been run, and that
is protocol rule 4, the rule this project has now broken four times. (b) Greedy
per-feature matching, rejected on `[review]`'s warning and confirmed: three of
the four planted features are `card_id` aggregates, so one discovery can claim
two. (c) Signed rather than absolute correlation, rejected because `sub(0, x)`
carries the same information as `x` and a tree cannot tell them apart. (d)
Deleting the string mode, rejected so the function still works with no frame.
**Trigger:** Measurement — and the measurement contradicted the item that
prompted it, which is why this entry exists.
**Reversible?:** Yes. `_MATCH_RHO` is a declared constant with a sensitivity
test; string mode is still there and is used when no frame is passed.
**Source:** conversation 2026-08-07, recalled — no artifact beyond the commit
that makes the change, plus `tests/test_recovery.py`

## 2026-08-07 — Screening stays at 50k rows; item 5 measured and closed unfixed

**Context:** Item 5 said screening on 50k while evaluating on 120k must be
discarding good features, because a group key that looks near-unique in a slice
is not near-unique in the whole frame, and named it a testable cause of the
`CONSTANT` rejections and a zero-acceptance run.
**Chose:** Measure before building. Every `CONSTANT`-rejected expression across
27 recorded oracle seeds, recomputed at both row counts on its own seed's
frame: 7 of 457 flip (1.53%), six of them near-unique composite keys that item
8 already measured as waste. On IEEE, 881 freshly sampled proposals: 5 of 156
rescued, but 4 pass the 50k screen and are degenerate at full size, so the net
is one candidate in 881. Priced the fix at +9% wall-clock from 4029 recorded
screening executions. **Left `execute_sample_rows` at 50k** and closed the item
as measured-and-not-worth-fixing rather than done.
**Rejected:** Two alternatives. (a) Raising the screen to the full frame, which
is the fix the item implies — rejected on the ratio: 9% of every run forever
against a net gain near zero, concentrated on the worst-ranked part of the
search space. (b) A middle screen size, say 80k — rejected because it has the
same cost shape and no measurement supports a specific value; picking one would
be choosing a number because it feels moderate.
**Trigger:** Measurement, again contradicting the item that prompted it. On
IEEE the item's stated *mechanism* is also wrong: the rescued features are
`round_to(V…)` terms, constant in the leading slice because IEEE's V-columns
are non-stationary and the screen slice is time-contiguous by construction.
Not group keys at all.
**Reversible?:** One constant in `OrchestratorConfig`. The measurement is
retained as `experiments/screen_rows_check.py` and
`experiments/screen_rows_check_ieee.py` so it can be redone if the row counts
or the dataset change.
**Source:** conversation 2026-08-07, recalled — no artifact beyond the commit,
plus the two scripts in `experiments/`

## 2026-08-07 — The noise band reports its uncertainty; the estimator is left alone

**Context:** Item 7 said the accept bar is a quantile of 8 points with no
uncertainty of its own. Measured against a 48-null pool: CV = 0.21, a 95%
interval spanning 2.5×, and — the real finding — it admits **14.6% of held-out
null features**. With 8 draws the sample 0.95 quantile sits near the population's
88th percentile, so "0.95 quantile" names the estimator and not the
false-accept rate. Separately, numpy's interpolation at n=8 puts the bar between
the 7th and 8th largest, so exactly one null is above it in every run ever made.
**Chose:** Report a bootstrap interval beside the band (`noise_band_ci`), pin
the interpolation artefact in a test so it cannot be rediscovered as a finding,
and **leave the estimator and therefore the gate exactly as they are.**
**Rejected:** Adopting `mean + 3 sd`, which cuts the false-accept rate from
14.6% to 2.0% at identical cost and identical CV. Rejected even though it looks
strictly better, for two reasons. The numbers were measured on the oracle and
have already been read, so choosing the rule that wins on them is selection
against the oracle one level up — the exact failure PROTOCOL exists to prevent,
and the gate is the worst place to commit it. And the table understates the
cost: at `mean + 3 sd` the weakest planted feature (0.00278) sits barely above
the interval's upper end (0.00272), so a cleaner gate is bought by making
genuine weak discoveries marginal. Also rejected: raising `n_null` tonight,
priced at 15 for CV 0.15 and 41 for CV 0.10, for the same
already-seen-the-numbers reason. Both become item 13, with a pre-registration
and a held-out configuration.
**Trigger:** Measurement. The restraint is Claude's own, not an instruction.
**Reversible?:** The reporting is additive and changes no decision. The
estimator was not touched, so there is nothing to revert.
**Source:** conversation 2026-08-07, recalled — no artifact beyond the commit,
plus `experiments/noise_band_check.py` and its JSON output

## 2026-08-07 — Item 13's pre-registered rule returns KEEP, and the rule was the defect

**Context:** Item 7 showed `mean + 3 sd` cuts the noise band's false-accept rate
from 14.6% to 2.0% at identical cost, on oracle numbers that had already been
read. Item 13 was created to decide the estimator on held-out data instead.
**Chose:** Pre-register at `e7a8092` before any number existed — constraint
first (every planted feature survives a bar at the 97.5th percentile of its own
bootstrap distribution, on every held-out oracle seed), then lowest IEEE
false-accept rate among survivors, ties to the incumbent. Ran once. Verdict:
**KEEP `quantile_0.95`**, because no candidate satisfied the constraint,
the incumbent included. Recorded and not re-run.
**Rejected:** Re-running with a looser constraint, which is what the result
invites and what the pre-registration explicitly forbade ("a badly specified
rule stands as a finding about the rule"). Also rejected: reporting this as
"the current estimator wins", which is what the verdict string says and is not
what happened — the incumbent failed the same constraint as everything else,
and only survived by being the default.
**Trigger:** Measurement, under a rule fixed in advance.
**Reversible?:** Nothing changed, so nothing to revert. Item 14 carries the
corrected rule: constrain relative to the incumbent, and report recall cost
beside false-accept gain rather than as a gate.
**Source:** `e7a8092` (pre-registration), `experiments/band_estimator_check.py`

## 2026-08-07 — Section heading dropped from DESIGN.md and restored

**Context:** The item 7 write-up replaced the "How stable is a single run?"
heading and did not re-add it, so that section ran on from item 7's text for
two commits.
**Chose:** Restore it in the next commit that touched the file.
**Rejected:** Silently fixing it. Recorded because it is the second time in two
days that an edit to DESIGN.md damaged a neighbouring passage — the first was
the retracted "arms do not differ" sentence surviving `b55641d` — and twice is
a pattern worth a check rather than a resolution to be careful.
**Trigger:** Noticed while editing, not by any check.
**Reversible?:** N/A.
**Source:** conversation 2026-08-07, recalled — no artifact beyond the commit

## 2026-08-07 — The accept gate moves to mean+3sd, against my own prediction

**Context:** Item 13's rule was unsatisfiable and returned KEEP without
deciding anything. Item 14 rebuilt it: constrain relative to the incumbent, and
hinge the free parameter on expected recall — the one quantity that had not
been read — because the IEEE false-accept rates were already known and any
threshold on those would pick the winner deterministically.
**Chose:** Follow the rule. It returned ADOPT, so `mean_plus_3sd` is now the
default estimator: IEEE false-accept 0.146 -> 0.031, expected recall
0.829 -> 0.790 over ten held-out oracle seeds, against a pre-registered 10%
allowance. The old rule stays reachable as `noise_estimator="quantile"` so
pre-change runs remain reproducible.
**Rejected:** Declining to adopt because the prediction was wrong. My
pre-registration expected `mean_plus_3sd` to fail, and overriding a
pre-registered rule because the outcome surprised me is the mirror image of the
failure the rule exists to prevent — it would make every future
pre-registration theatre. Also rejected: adopting `mean_plus_2sd` as a
compromise, which no rule selected and which would have been a preference
applied after seeing the frontier.
**Trigger:** Measurement, under a rule fixed in advance and committed at
`37de0c1`.

The prediction failed for a reason worth keeping. I argued that losing
`count_by(combine(...))` costs 0.25 of recall against a 0.10 allowance. The
arithmetic was right and the premise was not: the incumbent's expected recall
is 0.829, not 1.0, and on four of ten seeds every estimator floors at exactly
0.750. That feature sits at the noise floor — delta 0.000291 to 0.002921
against null medians 0.000307 to 0.000938 — and was already mostly lost. The
trade was never "precision against that feature" but "precision against a
feature nobody was reliably finding".

**Reversible?:** One config field. But every number in DESIGN.md predating
2026-08-07 was measured under the old bar and is not comparable to anything
measured after, which is why item 15 exists.
**Source:** `37de0c1` (pre-registration), `experiments/band_recall_check.py`

## 2026-08-07 — Item 16's remedy was aimed at the wrong quantity; folds, not seeds

**Context:** Item 16 said "raise `n_null`, or otherwise lower the noise floor",
written after item 14 measured expected recall at 0.79. Checked against
per-(fold, seed) deltas already in the run memory stores — 2384 near-null
candidates, no new fits.
**Chose:** Close item 16 as analysis rather than build anything. `n_null`
cannot lower the bar: the bar measures a spread that more nulls estimate more
precisely rather than shrink. Only more fits lower it, and the variance splits
53% fold-systematic / 47% seed, so seeds asymptote at 0.88x for unbounded
compute while 6 folds x 3 seeds predicts 0.71x at 2x the fits. Recorded as a
prediction, not a result.
**Rejected:** Three things. (a) Raising `n_null`, the item's own remedy —
it buys a steadier bar, which item 7 had already priced and mislabelled as
attacking the floor. (b) Raising `n_seeds`, the obvious second guess, which
cannot touch half the variance however much is spent. (c) Changing `n_folds`
now on the strength of the extrapolation: the model assumes exchangeable fold
effects, and more purged forward-chaining folds means shorter training windows
over different periods rather than more draws from one distribution. That is
item 17 and needs its own pre-registration.
**Trigger:** Measurement, free, from data already on disk. This is the third
item in a row (5, 6, 16) whose stated remedy was aimed at the wrong quantity
and whose premise was checkable without a single new model fit.
**Reversible?:** Nothing was changed.
**Source:** `experiments/noise_floor_decomposition.py`

## 2026-08-07 — Item 15 re-measures the headline; the gate change is unresolved either way

**Context:** The gate changed in item 14, so neither headline number described
the loop. Re-ran both on the original seeds under `mean_plus_3sd`.
**Chose:** Report both arms as unresolved. IEEE +0.00537 ± 0.00549 against
+0.00451 (t = 0.27); oracle +0.03299 ± 0.01642 against +0.03622 (t = −0.73).
The gate moved the result up on one dataset and down on the other, both well
inside noise, so the honest statement is that it did not measurably move the
end-to-end result. Also fixed the runner to count zero-acceptance runs as
delta 0.0 rather than crash on them, and re-costed item 10 at 17 seeds per arm.
**Rejected:** Three readings, all tempting and all unsupported. (a) "The gate
change helped" — the IEEE arm rose and t = 0.27 is a quarter of the resolvable
effect, which is precisely the error that produced this project's third refuted
explanation. (b) "The gate change hurt" — same argument on the oracle at
t = −0.73. (c) Dropping the zero-acceptance run from the IEEE mean, which the
crash made tempting because that run has no holdout to score; it would have
conditioned the mean on runs that found something and overstated the deployable
number by about 25% on this sample.
**Trigger:** Measurement, under a rule fixed before the runs.
**Reversible?:** N/A, measurement only. The pre-registration ruled out acting
on the outcome and nothing was acted on.

One defect of mine on the way: the runner's PRIOR table carried the IEEE
standard error (0.00208) where it wanted the sd (0.00464), taken from CLAUDE.md
where the figure is quoted as mean ± se. That understated the comparison's
noise and made the change look better determined than it is. Corrected; t moved
0.33 -> 0.27, which does not change the reading but would have if the numbers
had been closer.

**Source:** `experiments/regate_headline.py`, `experiments/regate_headline.tsv`

## 2026-08-07 — More folds beat the whole estimator argument; item 16 confirmed but not explained

**Context:** Item 16 predicted from a variance decomposition that 6 folds x 3
seeds would give 0.707x the bar. Writing item 17's pre-registration found that
model incomplete — `TemporalProtocol` splits the development period into
n_folds+1 blocks, so more folds shrinks every validation block and should
inflate within-fold variance by ~1.75x, giving a second prediction of 0.765x.
Both were committed before the run.
**Chose:** Report the result as confirming the direction and NOT the mechanism.
Observed bar ratio 0.782 (B closer, and its within-fold assumption nearly exact
at 1.71x against 1.75x). Recall 0.792 -> 0.890. Item 16's losing condition
(ratio > 0.95) not met, so the decomposition stays in DESIGN.md as a guide.
**Rejected:** Reading the 2% agreement as validation. Between-fold variance
also rose 1.80x, which neither model predicted, and feeding the observed
components back through the model gives 0.944 rather than the observed 0.782 —
so it predicted the right number while failing to reproduce that number from
its own inputs. Two errors partly cancelled. Also rejected: extrapolating to 9
or 12 folds on the strength of the agreement, and adopting 6 folds now, which
needs the false-accept rate first.
**Trigger:** Measurement, against two predictions fixed in advance.

Two things this exposed that outlive it. **The gate estimator was the wrong knob
to spend effort on** — items 13 and 14 cost two pre-registrations to argue over
a 4.6% recall trade, and doubling the folds returns 12% in the other direction.
It was the visible knob, not the important one. And **`n_folds` does not move
the holdout boundary**, contrary to what I wrote when opening item 17;
`_dev_boundary` depends only on `holdout_frac`. Adoption is therefore much
cheaper than that item claimed, since holdout numbers stay comparable across
fold counts.

**Reversible?:** Nothing was changed.
**Source:** `27db14f` (pre-registration), `experiments/fold_count_check.py`

## 2026-08-08 — Fold count stays at 3; the recall gain is not free, and my rule could not tell

**Context:** Item 17 measured recall 0.792 -> 0.890 at 6 folds but did not
measure the false-accept rate, so it was unknown whether a lower bar was buying
recall or just admitting junk. Item 18 measured it, storing the null pools that
item 17's script had thrown away.
**Chose:** Follow the pre-registered rule, which returned KEEP `n_folds=3`.
False-accept 0.0448 -> 0.0580 against an absolute constraint of 0.05. Nothing
changed, and it was not re-run.
**Rejected:** Two things. Re-running with a looser threshold or more seeds,
which is what the result invites and what "one shot" forbids. And reporting the
verdict as though the question were settled — the reading is *unresolved*, for
the reason below.
**Trigger:** Measurement, under a rule fixed in advance.

The mechanism question is genuinely answered: the recall gain is **not free**.
Null skew rose from +0.882 to +1.060, so the distribution is heavier-tailed at
6 folds and a mean-plus-sd bar sits relatively lower in it. The
scale-equivariance argument that motivated expecting a free gain is refuted.

The decision is not answered. The 0.05 threshold sits inside the 6-fold
estimate's 95% CI (0.0439-0.0722), so the measurement cannot say which side of
its own bar the true rate falls on. **I set an absolute threshold without
checking the design could resolve it** — the same class of error as item 13's
unsatisfiable constraint, and now two failures out of the three rules written
for this area. The one that worked, item 14, was relative to the incumbent. A
relative constraint cannot be unsatisfiable and cannot straddle its own noise;
that is the transferable lesson, narrower than "check your power".

**Reversible?:** Nothing was changed. Item 19 carries the properly costed
re-decision: 23 seeds to resolve 0.058 against 0.05, 13 for the 3-vs-6
difference.
**Source:** `94aabcc` (pre-registration),
`experiments/fold_false_accept_check.py`

---

## 2026-08-08 — Item 19 deferred: the successor I wrote was the failed rule dropped

**Context:** Item 18 pre-registered two constraints on the 6-fold false-accept
rate: absolute (<= 0.05) and relative (<= 1.5x the 3-fold rate). The absolute
one failed at 0.0580; **the relative one passed**, 0.0580 against 0.0672. Hours
later I opened item 19 as "re-decide the fold count with a relative rule and
enough seeds", costed at 23 seeds, and did not notice what I had written.
**Chose:** Defer item 19 and record the reason as a finding. Add the pattern to
PROTOCOL.md Rule 7 as "the disguised re-run". `n_folds` stays at 3.
**Rejected:** Running it at 23 seeds. The proposal keeps only the constraint the
data already satisfied, and more seeds tighten the observed ratio of 1.29
*under* the 1.5 bar rather than over it, so the verdict is close to determined
before the first fit. That is choosing the rule after seeing which rule passes.
Also rejected: deleting item 19 quietly, which would have removed the evidence
that this nearly happened.
**Trigger:** Review of my own roadmap entry, prompted by consulting the advisor
before starting work on it. Not a measurement — nothing new was run.

What makes this worth an entry is that it does not look like tuning. It has a
new item number, its own pre-registration, a power calculation, and a larger
design than the experiment it follows. Every visible signal says "doing it
properly". The rule that catches it is mechanical: **before opening a successor
to a failed experiment, write down which constraint failed and which passed; if
the successor keeps only the ones that passed, it is a re-run.**

One consequence for the write-up: the lesson recorded the previous day — that
relative constraints work and absolute ones failed 2 of 3 — is itself partly a
selection effect, since item 18's relative rule "worked" in the sense that it
passed. Item 14 is the only clean support. DESIGN.md Part 3 now says so.

**Reversible?:** Yes and cheaply — the deferral is a paragraph, and the owner
can authorise the run. The prize is real: 12 points of oracle recall. What
cannot be undone is running it first and arguing about it afterwards.
**Source:** `4b5f95d` — DESIGN.md item 19, PROTOCOL.md Rule 7

## 2026-08-08 — Window ops built and withheld; n = 60 was picked because it was free

**Context:** Item 9 listed "no rolling windows" as a DSL gap. The language has
expanding causal aggregates but no bounded lookback, which in fraud is the
difference between a card's lifetime average and its last ninety seconds.
**Chose:** Build the five ops, plant a window-only oracle term behind a
default-off `window_weight`, and judge them at proposal level before spending
any model fits. The pre-registered rule returned UNRESOLVED, so they are
registered but withheld by `exclude_ops=WINDOW_OPS` in the CLI.
**Rejected:** Adding them straight to the default op set, which would have
silently changed every future run and invalidated the headline without a
decision. Also rejected: time-bounded windows ("this card's last 24 hours"),
which need a group-by-rolling join the `over()` compiler cannot emit;
`wspan_by` recovers most of what they offer from the other side.
**Trigger:** Roadmap item 9, with the measurement design taken from advisor
guidance to cost the change at proposal level before building on it.

**The failure worth keeping.** The pre-registration said n = 60 with "no power
calculation to get wrong", because proposals cost milliseconds. Resolving the
observed +0.027 at t = 2 needs 218 seeds. The error is new in kind: items 13 and
18 wrote bad thresholds, this one wrote a defensible rule and then chose n from
the price of the resource instead of from an effect size. **Cheap does not mean
sufficient**, and the reasoning that produced it sounded like diligence.

The substantive finding is that dilution was the wrong worry. Crowding out the
four original signals is undetectable (ratio 0.972, t = −0.45). What binds is
that a four-value window size on each of five ops makes the new neighbourhood
about 20x larger, so the sampler reaches the planted window signal in 11 runs of
60. Adding ops to a random sampler hurts mainly by making the new ops hard to
find, not by displacing the old ones.

**Reversible?:** Adoption is deleting one line in `afd/cli.py`; withholding is
where they sit now. The oracle's new term is off by default, so no earlier
number moved. One `afd/dsl.py` change does affect everything: CONST arguments
now reach op builders as plain numbers rather than `pl.lit`, because
`rolling_mean` will not take an Expr. `round_to` and `fillna` are covered by
tests through the same path.
**Source:** `974b076` (pre-registration),
`experiments/window_ops_check.py`, DESIGN.md Part 3

## 2026-08-08 — Item 12 audited before it was built; two of three fixes died on arithmetic

**Context:** Precision at review capacity is measured on every fit but cannot
drive the accept gate, because its noise band is wider than the effects it
judges. Item 12 named three candidate fixes and none had been tried.
**Chose:** Audit the three premises before building any of them. Two are
refuted with no model fits: an expected-cost function at a fixed cut is an
affine map of precision@k, so snr is identical for every benefit/cost pair
(deviation 1.3e-13); and "raise n_seeds for the precision reading only, since
scoring is free once the fit exists" is false, because n_seeds buys fits, not
readings. Only averaging over a range of capacities survives, untried.
**Rejected:** Building all three and measuring them, which is what the item
invited and would have spent hundreds of fits to learn one of them cannot move
the number by construction. Also rejected, and this is the one that mattered:
**substituting my own repairs for the two refuted fixes** — a cost function
that chooses its own cut, and precision averaged over resampled validation rows
— and presenting the result as "item 12's three fixes tested". Both repairs
were thought of after seeing which candidates the arithmetic killed.
**Trigger:** Roadmap item 12. The substitution risk was named by the advisor
before the pre-registration was written, not after.

This is the fourth roadmap item whose stated remedy was aimed at the wrong
quantity — items 5, 6 and 16 were the others, and item 16's failed the same
way, being unable to move the bar at all. The rate is high enough to treat as
the default expectation: **audit the premise before building the fix, because
the check usually costs minutes and the build usually costs hours.**

**Reversible?:** Nothing was changed. The gate stays on AUC, `--metric
precision` still works, and the two refutations are arithmetic, so no future
run can overturn them.
**Source:** `experiments/gate_metric_premises.py`, DESIGN.md Part 3 and item 12

## 2026-08-08 — Item 11 split by blocker; the arm set must be declared before the holdout is served

**Context:** Item 11 named five external baselines as one job. Four of the five
cannot run in this environment, for three unrelated reasons, and none of that
was known before checking.
**Chose:** Install the one that works (OpenFE, with matplotlib, which it
imports without declaring), record the other four with their specific
blockers, and build the holdout guard any comparison needs first:
`take_holdout_for(arms)` pins the arm names before the fold is served and
`confirm_arms` refuses to report a different set.
**Rejected:** Downgrading setuptools to below 81 for featuretools, and
downgrading numpy below 2 and pandas below 3 for AutoFeat. The second would
move every measured number in the project; neither is a thing to do unattended
for a baseline. Also rejected: giving each arm its own protocol object, which
passes the existing single-use guard and is exactly the loophole — score afd,
read the number, then decide to add OpenFE.
**Trigger:** Roadmap item 11.

**Two premises of my own were wrong before any of this was written down.** I
reported the install channel as blocked on a 90-second `pip download` timeout;
the network is merely slow, and the same command finished in about 200s. And I
asserted that featuretools pins `pandas<3`; its metadata says `pandas>=2.0.0`
with no upper bound, and the real blocker is an entirely different one
(`pkg_resources`). Both were stated with enough confidence to act on. The
correction cost two curl calls.

Package metadata is also not enough on its own: openfe's undeclared matplotlib
import and featuretools' `pkg_resources` are both invisible until you import
the module. Feasibility claims about a dependency need an import, not a
requires_dist.

**Reversible?:** `pip uninstall openfe matplotlib` and the protocol methods are
additive — `take_holdout` is unchanged, `declared_arms` is None for every
single-arm CLI run, and a test asserts that. The install changed no existing
package version; verified by `pip install --dry-run` before running it.
**Source:** `afd/evaluation/protocol.py`, `tests/test_arm_declaration.py`,
DESIGN.md item 11

## 2026-08-09 — The OpenFE win is reported as a benchmark artefact, not a win

**Context:** Item 11's pre-registered comparison returned afd +0.03199 against
OpenFE −0.00175, paired t = 6.17. The bar was t > 2, so the verdict is a win.
OpenFE was also negative on 11 of 12 seeds, which is not how a well-regarded
tool behaves against its own baseline.
**Chose:** Report the verdict as pre-registered and spend three further checks
on why the losing arm lost, then write the answer beside the result. The cause
is structural: OpenFE never builds a feature from `TransactionDT`, so two of
the four planted terms are outside what it can express, and it does arithmetic
on `card_id` as if a 3000-level identifier were a number. The oracle is a
fraud-shaped benchmark and does not referee this fairly.
**Rejected:** Quoting "+0.03374, t = 6.17, beats OpenFE" and stopping there.
Every number in that sentence is correct and the sentence is misleading. Also
rejected: re-running the comparison under a rule that would treat OpenFE more
kindly, which is the mirror image of tuning until you win.
**Trigger:** The losing arm's implausibility. A baseline that cannot clear its
own base is evidence about the harness before it is evidence about the tool.

**Why post-hoc checks were allowed here at all.** Each of the three could only
weaken my own claim — starvation by the budget rule, row misalignment, and an
operator-set limitation all make the margin less impressive or less meaningful.
Choosing an analysis because it helps you is selection; an analysis whose
outcomes are neutral or damaging is not, and that asymmetry is the entire
justification. It is not a licence to keep measuring after an endpoint in
general. The checks ran on **fresh seeds**, because seeds 0-11 had spent their
holdout and `take_holdout_for` guards one process, not my judgement.

The result that survives is narrower and more useful than the headline: this
framework's advantage on the oracle is partly the oracle's shape, and the
comparison worth running is IEEE-CIS, where nobody planted the signal.

**Reversible?:** Nothing in `afd/` changed. The verdict stands as
pre-registered; only the confidence attached to it moved.
**Source:** `636648d`, `experiments/baseline_compare.py`,
`experiments/openfe_budget_check.py`, DESIGN.md Part 3

## 2026-08-09 — A fulfilment sub-agent ran rm -rf; capability restriction, not instruction, fixed it

**Context:** The item 10 agent-bridge spawns a cold sub-agent per prompt. One
mistyped `...-workflow` as `...-framework`, and — being a general-purpose agent
with Bash — `rm -rf`'d the phantom tree it had just created to "clean up".
**Chose:** Verify blast radius independently (git status, phantom-tree search,
real-HEAD check — it was zero, self-created junk only), then harden: restrict
fulfilment agents to Read+Write with no Bash, and hand them short symlinked
paths (`/tmp/llmio`). Discard and re-run the seed whose fulfilment misbehaved.
**Rejected:** Trusting the agent's own account of what it deleted without
independent verification; and fixing it by instruction alone, which failed —
the typo recurred on the next seed and only the capability restriction stopped
the deletion.
**Trigger:** A harness security warning on the `rm -rf`, then measurement of the
blast radius.
**Reversible?:** No lasting damage; the fix is now PROTOCOL.md Rule 9.
**Source:** `PROTOCOL.md` Rule 9, DESIGN.md item 10

## 2026-08-10 — Item 10 ran as an agent in the loop, beat control at t=6.29, no API key

**Context:** The LLM planner arm had never executed. It was thought blocked on
"money plus hardware". The owner said it was designed as an agentic workflow —
the planner is meant to be an agent in the loop, not an API client.
**Chose:** Wire `AgentBridgeClient` as the `client` LLMPlanner already accepts:
the framework writes each prompt to a file and blocks, a cold sub-agent fulfils
it from the file alone, the orchestrating session routes without reading a
prompt or a proposal. Six oracle seeds, both arms at equal budget. Result: llm
+0.05321 vs control +0.01359, paired t = 6.29, 6/6 — LLM beats control.
**Rejected:** (a) an API client — no longer required; (b) the orchestrating
session proposing features itself, which is contaminated because it has read
the oracle answer key; (c) keeping recovery as the primary endpoint, which
would flatter the arm on the axis it wins — holdout AUC stayed primary per the
advisor; (d) rescuing the strong result by re-scoring the spent holdout for a
matched-feature-count check — that check is left unresolved for fresh seeds
instead.
**Trigger:** Owner instruction — they directed the run and identified that the
API key was never required. **The pre-registration was written and committed by
Claude minutes before the run, not reviewed by the owner**; they asked to be
consulted on this item and should see the pre-registration now that a headline
number came from it.

Two honesty notes were added under advisor review, both narrowing the claim:
the LLM's edge is substantially "it fills the budget with gate-passing features
while random sampling emits junk" (control gain correlates 0.89 with its own
feature count; the LLM's does not, −0.07), not per-feature reasoning; and the
control here (+0.01359 at iterations=2) sits below its shipped headline
(+0.03299 at iterations=5). The claim is directional-and-large on the oracle,
and says nothing about IEEE (training-data contamination) or a deployment budget.

**Reversible?:** Nothing in `afd/` changed — `AgentBridgeClient` and the runner
live in `experiments/`. The result is durable and auditable: the .prompt and
.response files are the trail. See [[llm-arm-is-agentic-not-api]].
**Source:** `5b90654` (pre-registration), `01dd086` (result),
`experiments/llm_arm.py`, DESIGN.md Part 3

## 2026-08-10 — PaySim added as the second fraud dataset; imbalance and time grain were the work

**Context:** The owner directed adding a second fraud dataset (they named
PaySim) to lift the single-dataset validity threat — without it the framework
risks being an IEEE-CIS script.
**Chose:** `afd/data/paysim.py` + `--dataset paysim`. PaySim is structurally
unlike IEEE on purpose: mobile-money transfers, balance-error signal, ~0.13%
fraud only in TRANSFER/CASH_OUT. `isFlaggedFraud` dropped (a prior rule's
output, not a raw input). Near-unique account ids kept as group keys with
`auto_detect_id=False` so they are not stripped as identifiers.
**Rejected:** Filtering to the two fraud-bearing types in the loader — it uses
label knowledge and edges toward leakage; left to a future experiment to decide
with a pre-registration. Also rejected: quoting any discovery result from the
smoke run as a headline — the loader running is not the loop discovering.
**Trigger:** Owner instruction (download authorised explicitly; 471 MB CSV from
HuggingFace `theman10/paysim`, gitignored).

Two changes PaySim forced were general framework gaps, not PaySim quirks:
`--purge-seconds` (the 1-day purge is wrong for hour-grain data; you cannot
purge finer than the grain), and the finding that coarse dense time needs a
~1M-row sample for the quantile fold-split to balance. Both improve the
framework for any future coarse-time dataset.

**Reversible?:** The loader and CLI wiring are additive; existing datasets are
untouched (`--purge-seconds` defaults to 86400). The data is gitignored, so a
fresh clone has code without the 471 MB file, same as IEEE. 126 tests pass (9
new PaySim tests, on a tiny in-memory fixture — no big-data dependency).
**Source:** `afd/data/paysim.py`, `tests/test_paysim.py`, DESIGN.md "PaySim"

## 2026-08-17 — The domain-arm result is retracted: the two comparison arms shared one memory store

**Context:** The domain-prompt experiment (DESIGN.md item 9), run and merged as
"domain guidance hurts, t = −16.55, H1 refuted", compared two LLM arms —
`generic` and `domain` — on the oracle. Both arms were built by
`experiments/llm_arm.py::_accepted_exprs`, which set the `MemoryStore` path from
a token computed once per seed and shared across arms. The store is the planner's
"do NOT propose again" list, and both arms read it (unlike the control arm in
item 10, a `TemplatePlanner` that ignores memory). So the domain arm ran second,
forbidden from re-proposing the generic arm's accepts — including the plain
planted-signal winners. The comparison was not between independent arms.
**Chose:** Retract the verdict. Arithmetic on `domain_arm.json`: 22 of the domain
arm's 31 recovery misses are signals the generic arm had already claimed, and the
domain arm never out-recovers generic on any seed, so the domain<generic gap is
substantially an arm-order artifact. Fixed the cause: `_accepted_exprs` now takes
a required `arm=` and gives each arm its own store (`mem_{seed}_{arm}`), with a
regression test. Item 10 and matched-k, which use the same code but with a
memory-ignoring control as the first arm, are left standing with a recorded note
(the shared store there only makes their LLM win more conservative).
**Rejected:** (a) Caveat rather than retract — rejected because the confound
explains the majority of the effect and no clean guidance signal survives it, so
a caveat would leave a disproven claim readable as a result. (b) Re-running the
corrected comparison immediately — it is a fresh pre-registration plus a
48-prompt agent-bridge marathon and needs owner sign-off (PROTOCOL rule 7); not
run. (c) Retracting item 10 / matched-k too — rejected on the asymmetry that
their control ignores memory, so their wins are conservative, not inflated.
**Trigger:** Measurement. Found while investigating a stale "prompt hashing
unstable" note, which was itself disproved in the same pass (prompt rendering is
byte-identical across processes).
**Reversible?:** The retraction is a records change; the code fix is additive
(new required kwarg, three callers updated, 145 tests pass). A corrected re-run
could re-open the question, but only behind a new pre-registration.
**Source:** `7d5caa8`, DESIGN.md item 9 "RESULT … RETRACTED",
`tests/test_arm_isolation.py`

## 2026-08-18 — Part 4 items 10 and 11 said "blocked"/"open" long after both had run; reconciled, not deleted

**Context:** CLAUDE.md's contract is that Part 4 "is always the answer to 'what
should I do next'." But Part 4 item 10 still read "item 10 stays blocked, and the
block is money plus hardware" (needs an API key) — after the agentic
`AgentBridgeClient` route ran it on 2026-08-10 with no key (t = 6.29, Part 3). And
item 11 still read "still open, and now the only version worth running: IEEE-CIS"
— after the owner's fork-B run (`8a49a4a`) settled it as *unresolved, both arms at
zero, no overlapping working row count*. A cold session reading the roadmap would
either re-derive `AgentBridgeClient` or conclude the LLM arm never ran, and — the
sharper risk — would design a pre-registration for the IEEE comparison that
already has a hash and a recorded result, i.e. a disguised re-run. This is the
same class of defect as the "Two wrong explanations" miscount (b55641d): a result
that reached Part 3 and not the Part 4 summary, found only when the summary was
read as a to-do list.
**Chose:** Reconcile Part 4 against Part 3 and CLAUDE.md as a sweep. Marked the
superseded item-10 text (the "17 seeds", "three routes, two traps", "stays
blocked" close) with a DONE banner and kept it verbatim, the way item 15 keeps its
23-seed figure — the money-plus-hardware analysis was a real design decision the
owner's "agent in the loop" redirect overturned, and deleting it would hide that.
Rewrote item 11's close to the fork-B result plus the one genuinely-open half (a
venue where both tools are healthy at one row count, which the memory cap forbids
here). Updated CLAUDE.md's "In progress: item 11" to the done state. Added
forward-pointers to two dated "NOT run" log lines in the domain-arm timeline so
they cannot be misread out of sequence.
**Rejected:** (a) Delete the blocked-on-API-key analysis outright — rejected: it
erases the record that the agentic route was a design decision with a reason, the
same reason item 15 preserves superseded figures. (b) Leave Part 4 as-is because
Part 3 is correct — rejected: the two documents contradict, and CLAUDE.md points a
fresh session at Part 4, not Part 3, so the stale copy is the one that gets acted
on. (c) Also open the IEEE comparison as new work — rejected as exactly the
disguised re-run this reconciliation exists to prevent; the genuinely-open half
needs a design argued first, not now.
**Trigger:** Measurement/review. Flagged by the advisor while I was taking stock
of open items — I was one move from designing the already-run IEEE comparison.
**Reversible?:** Yes; a records-only change, no code touched, tests unaffected.
**Source:** `d6e3669`, DESIGN.md Part 4 items 10 and 11 (DONE banners),
CLAUDE.md item 11 paragraph.

## 2026-08-21 — Stage 1 of the keys-out-of-base test refuted the base-redundancy hypothesis; item 11 closed

**Context:** The item-11 probe left one hypothesis for why afd finds nothing on
the symmetric 40-column schema: its 8 categorical keys sit in the base, which
splits on them directly, so a causal aggregation over the same key adds no lift —
the redundancy that suppressed PaySim under `paysim-core`. It was pre-registered
(`item11_keys_out_of_base_prereg.md`) as a two-stage test with the provenance
disclosed (the design was chosen after seeing the failing keys-in-base config).
Stage 1 is free — an afd `--band-only` discovery read on the keys-out base, no
holdout — and gates whether stage 2 (a scored run, fresh IEEE seeds 20-24) is
worth the holdout.
**Chose:** Run stage 1 (owner-directed), read the pre-registered gate, and stop.
Result: afd accepts a key-based feature on **1 of 3** throwaway seeds (90 yes, 91
and 92 zero accepts at all), against the bar of ≥ 2 of 3 → **FAIL, hypothesis
refuted, stage 2 not run.** The refutation is firmer than 1/3 suggests: 6 of seed
90's 8 "key-based" accepts are `sub(C_i, card2)` — `card2` as a raw numeric, not a
group key — so the counter's premise ("a key appears only as a group key in this
schema") was wrong and the gate was *generous*, yet it still failed. The PaySim
contrast is the finding: the same intervention flipped PaySim 0 → 22–29 accepts on
5/5 seeds; on IEEE it gave 1/3, mostly not via aggregation. Base-redundancy was
PaySim-specific, not a general law; the reduced schema starves afd regardless of
its base (r = 0.91 planner variance; fork B 60k k_afd≈0). **Item 11's open half is
closed** — reopening needs a bigger box or a lighter baseline, a hardware/tooling
change, not a design one.
**Rejected:** (a) Read seed 90's pass as "the mechanism works, just high variance"
— rejected: most of its hits are not aggregations, and the pre-registered bar is
2/3; calling 1/3 a partial win is the post-hoc softening the bar exists to stop.
(b) Re-run stage 1 at more seeds or run stage 2 anyway — forbidden by the pre-reg's
one-shot clause (a looser gate chosen after a 1/3 result is the outer-loop trap).
(c) Fix the key-counter and re-score — the fix is recorded for the next key-based
gate, but re-scoring this run under a corrected counter after seeing it fail is the
same trap; the FAIL stands on the counter that was fixed in advance.
**Trigger:** owner instruction. The owner directed "run stage 1"; the design and
gate were pre-registered and owner-reviewed first.
**Reversible?:** The refutation is a records change; no holdout was spent (stage 1
is band-only), no code changed. Reopening item 11 needs new hardware or a new
baseline, not a re-run of this test.
**Source:** `experiments/item11_keys_out_of_base_prereg.md` (status FAILED),
`item11_keys_out_stage1_seed{90,91,92}.json`; DESIGN.md Part 4 item 11 close.
## 2026-08-21 — Probed item 11's open half; closed it, and corrected the "OpenFE OOMs at 120k" record

**Context:** Item 11's open half was "a venue where afd and OpenFE both work at
one row count," which fork B (60k) said does not exist and blamed on row count —
afd needs ~120k, OpenFE (whole frame) OOMs there. Fork B named a lever that needs
no bigger box: a reduced schema that makes OpenFE lighter. "Find a config where
both work" is a search over configs, so the admissibility rule and probe points
were fixed in a committed design note (`item11_openfe_120k_probe.md`) before the
binding 120k number existed. No holdout consumed; all measurements are OpenFE cost
or an afd `--no-holdout` band read on throwaway seeds 90/91.
**Chose:** Record the open half as **answered: no venue on this machine**, and
correct two now-wrong sentences in the fork-B writeup. Two measurements did it:
(1) OpenFE **fits** 120k on the symmetric 40-column schema — 6.85 GB at n_jobs=1
(curve: 30k 2.56 / 60k 3.83 / 90k 5.26 GB at n_jobs=2) — so "OpenFE OOMs at 120k"
was true only of the whole frame; (2) afd restricted to those 40 columns accepts
**0 features at 120k** (band ~0.002), matching fork B's own 60k k_afd≈0. So the
missing overlap is in **column space**, not row space: OpenFE holds 40 columns and
afd finds nothing in them, afd needs 431 and OpenFE cannot hold them. A bigger box
therefore no longer obviously reopens item 11.
**Rejected:** (a) Test the "keys-in-base absorb afd's signal" hypothesis by moving
the symmetric keys out of the base and re-checking afd — rejected as the exact
outer-loop trap: one config change chosen after seeing which config failed. It is
left as a hypothesis (the PaySim redundancy mechanism again) for the owner, behind
its own pre-registration. (b) Frame the symmetric schema as unfair to afd —
rejected: equal ground was fork B's deliberate choice (the feasibility note argues
for it); the honest reading is that equal ground is a venue where *neither* tool
performs. (c) Re-measure 120k@n_jobs=2 for the true peak — not needed; it OOM'd at
a 6 GB cap (a lower bound), and n_jobs=1 at 6.85 GB already clears the 10 GB
admissibility ceiling. The j1>j2-extrapolation inversion is noted, unresolved.
**Trigger:** Measurement. Claude-initiated under the owner's general "keep working"
mandate, advisor-endorsed; not a specific directive, so not counted in the owner
attribution above.
**Reversible?:** Yes; records-only plus tracked probe artifacts. No holdout spent,
no code changed (the CLI `paysim-core-nobalance` work is a separate commit). The
open half can be reopened only behind a new pre-registration for the base-redundancy
hypothesis.
**Source:** `experiments/item11_openfe_120k_probe.md`, `ieee_openfe_feasibility_
{60k_j2,90k_j2,120k_j1}.json`, `item11_afd_band_120k.json`; DESIGN.md Part 4 item
11 and Part 3 "Fork B" correction.
## 2026-08-21 — Ran the PaySim discovery study; H1 supported, the loop rediscovers the balance-error signal

**Context:** The 2026-08-15 feasibility check (no holdout spent) found 0 of 72
proposals cleared the gate on PaySim and diagnosed why: the balance-error signal
is redundant with the raw balances already in `paysim-core`, so a feature that
reconstructs it has no lift to add. It named the fix — a base set without the raw
balances — and pre-registered it (`paysim_discovery_prereg.md`), ranked optional.
The owner directed the run. To express the pre-reg's `base_columns = [step, type,
amount]` I added a CLI base preset `paysim-core-nobalance` = `PAYSIM_CORE[:3]`
(balances dropped from the base, kept in the frame), gated by a test asserting
both halves of the mechanism.
**Chose:** Run it, but gate the holdout behind a free `--no-holdout` dry run
first (advisor's call): the dry run flipped feasibility's 0 accepts to 29, all
balance-derived, confirming the wiring and that the gate would not halt empty —
so the five scored seeds would actually decide the question, not waste the
holdout. Result over seeds 0–4, one holdout each: mean gain +0.10188, positive
5/5, a balance-derived feature every seed, zero contamination, `holdout_uses = 1`.
**H1 supported.** Recorded with two framings the raw number would otherwise
mislead on: the +0.10 is a saturation artifact (AUC hits a ~1.0 ceiling, so the
tight seed spread is not a precision estimate and is not quoted as one), and the
base is strong not gutted (0.897 AUC from `type` alone), which makes the finding
sharper — a strong baseline still left the signal undiscovered and the sampler
found it.
**Rejected:** (a) Run the five scored seeds without the dry run — rejected: the
pre-reg was never validated against the code (it named a base preset that did not
exist), so a blind run risked spending holdout on a config that halts empty like
feasibility. (b) Quote the between-seed sd as the invariant-9 precision reading —
rejected: the endpoint saturated, so that sd measures a shared ceiling, not
sampler reliability. (c) Read the +0.10 as deployment value — rejected and
caveated everywhere: a deployed model keeps the raw balances; this base is
weakened only to make discovery the variable. (d) Change the seed range after
seeing the dry run's seed-0 dev accepts — rejected: the design was frozen and the
holdout untouched, so deviating would itself be an unregistered post-hoc choice.
**Trigger:** owner instruction. "ทำเลย / ทำต่อเลย" directed the run; the owner
declined a clarifying question, which resolved the pre-reg's "decide it is worth
the fits" gate.
**Reversible?:** The holdout spend is not — PaySim seeds 0–4 are now used
(`holdout_uses = 1` each). The code (CLI preset, test, scorer) is additive; 146
tests pass. A different base or seed range would be a new pre-registration, not a
re-run of this one.
**Source:** DESIGN.md "PaySim discovery study", `experiments/paysim_discovery_
prereg.md` (status RUN), `experiments/paysim_discovery.json`, runs
`0e740fea230d b8882cf68394 0e466055fa70 99177073de64 39ef737cb588`.

## 2026-08-22 — Window-ops proposal check, re-run at powered n=218; still unresolved, and the n=60 pilot was optimistic

**Context:** Item 9's window-ops proposal-level check was unresolved at n=60
(five-signal hit rate +0.026, t=1.05, bar t>2). DESIGN said "+0.027 needs 218"
seeds and flagged "more seeds" as a successor that "must state its change before
running. Not re-run." So a naive re-run was forbidden; a pre-registered successor
was the compliant route.
**Chose:** Pre-register the "more seeds" successor first
(`window_ops_218_prereg.md`) — n fixed at 218 (the item's own number, from the
n=60 pilot effect size), everything else identical, read once, no optional
stopping — then run it (free: proposals only, no fits, no holdout). Result: five-
signal hit rate A 0.357 / B 0.368, paired **+0.011, t = 0.84** → still UNRESOLVED;
VETO passes (four-signal ratio 0.943, matching the 0.92 dilution prediction). The
gap *shrank* from the pilot's +0.026 (arm A identical at 0.357; arm B fell 0.383 →
0.368 as the extra 158 seeds pulled it down), so the pilot was optimistic and the
proposal-level effect is small and unresolved at proper power. **Window ops stay
withheld — now on a powered basis, not a noisy null.**
**Rejected:** (a) Naive re-run at 218 seeds without a fresh pre-registration —
rejected as the "Not re-run" trap the item named. (b) Read the pilot's +0.026 as
evidence toward adoption — rejected: it did not survive powering, a textbook
underpowered-pilot regression. (c) Open the "fewer window sizes" branch in the
same breath — rejected: a different successor needing its own pre-registration.
**Trigger:** Measurement. Claude-initiated under the owner's general "keep working"
mandate; not a specific directive, so not counted in the owner attribution above.
**Reversible?:** Records-only; proposals only, no holdout, no framework code
changed. The ops remain in `afd/dsl.py` withheld, adoption still gated on an
owner-approved end-to-end headline re-measurement.
**Source:** `experiments/window_ops_218_prereg.md` (status RUN, UNRESOLVED),
`experiments/window_ops_check_n218.json`; DESIGN.md item 9.
## 2026-08-22 — Stage 1 of the PaySim LLM arm failed; the LLM arm is closed on PaySim, no holdout spent

**Context:** Item 10 showed the agentic LLM planner beats random on the oracle
(t = 6.29). The PaySim LLM arm was pre-registered to test whether that transfers
to a second, interpretable fraud dataset. The design's venue — `paysim-core` base,
so the memorizable balance-error signal is redundant and only the mule/velocity
aggregation over `nameDest` is a reachable route — was chosen to neutralise
recitation. Stage 1 (free, no holdout) gates whether that mule signal is real: it
hand-builds 8 pre-specified well-specified destination aggregations and scores
them at full rows against the per-seed band.
**Chose:** Run stage 1 (owner-directed) and stop at its gate. The best mule
feature clears the band on **0 of 3** seeds (93/94/95; best 8/12/28 % of band) →
**FAIL, Stage 2 not run, the PaySim LLM arm is closed.** Four findings sharpen it:
the run measures the family's *unscreened ceiling* (`score_feature` evaluates on
the full frame; `execute_sample_rows` gates only the planner pre-filter,
`orchestrator.py:180`), so no screen fix could rescue it; most of the family is
*negative*, i.e. destination aggregation hurts on top of `paysim-core` (the
balance-column redundancy again); the one non-negative member
(`cmax_by(newbalanceOrig, nameDest)`) aggregates a *balance*, not a velocity, so
there was no separate mule story; and the band is seed-variable (0.0056–0.0063 vs
feasibility's single-seed 0.00385), so the recorded "56 % of band" was optimistic.
Both PaySim venues now fail in opposite directions — `paysim-core` sub-band,
`paysim-core-nobalance` saturates random 5/5 — so PaySim cannot host the contrast.
**Rejected:** (a) Propose a third venue, a base tuned between the two until the
contrast appears — rejected as the exact search the two-stage design exists to
prevent. (b) Raise `execute_sample_rows` and re-run — rejected: a direct
`score_feature` is already unscreened, so the screen was never the constraint; the
ceiling is intrinsically sub-band. (c) Read seed 95's 28 % as "close" — rejected:
28 % of the narrowest measured band, family mostly negative, bar is 100 %.
**Trigger:** owner instruction. The owner directed "run stage 1" after reviewing
the pre-registration (merged as PR #10).
**Reversible?:** The refutation is records-only; stage 1 spent no holdout and
changed no framework code (the stage-1 script is a new experiment file). Reopening
the PaySim LLM arm needs a genuinely new venue argued in a fresh pre-registration,
not a tuned base.
**Source:** `experiments/paysim_llm_arm_prereg.md` (status FAILED),
`experiments/paysim_llm_arm_stage1.py`, `paysim_llm_arm_stage1.json`.

## Known gaps in this log

Things known to be missing that could not be recovered.

- **No surviving transcript for the 2026-07-29, 07-31, 08-05 or 08-06
  sessions.** Rejected alternatives for nearly every pre-08-05 decision are
  unrecoverable; those entries carry `not recorded` and that is the honest
  state, not an oversight in writing this file.
- **Why LightGBM, why polars, why IEEE-CIS.** Three foundational choices that
  shape everything downstream. No commit, document or docstring records that
  any alternative was considered.
- **The two wrong explanations published on 2026-08-06** — "the causal-ops
  commit cost discovery" and "key-sampling dilution" — are recorded in
  DESIGN.md as having happened and having been refuted. What is gone is the
  reasoning that made each convincing at the time, which is exactly the
  reasoning worth having, since the failure mode was reasoning ahead of data.
- **Per-run artifacts behind the early numbers.** `runs/` and the memory stores
  are gitignored, so the reports behind the 07-29 and 08-05 figures no longer
  exist. Only the summaries in DESIGN.md remain.
- **Alternatives weighed when precision-at-capacity was proposed.** Three
  candidate fixes appear later as DESIGN.md item 12 (average precision over a
  range, more seeds for the precision reading only, an expected-cost function),
  but as future work — nothing records whether they were considered and dropped
  at the time or simply not thought of.
- **The boundary of "direction-changing".** This file records decisions Claude
  judged significant. Decisions judged routine were never written down and are
  now indistinguishable from decisions never made.
- **Entry-level dating is coarse.** Git dates are used throughout. The
  2026-08-06 session ran past midnight into 08-07, so recalled entries labelled
  08-06 may have been decided on 08-07.
