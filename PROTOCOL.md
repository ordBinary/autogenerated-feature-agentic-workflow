# PROTOCOL.md

Rules for changing this project, as opposed to rules for running it.

They live here, at the repository root beside CLAUDE.md and outside
`agentic_feature_discovery_framework/`, because they govern the **outer loop**
— whoever edits the framework and reads its results — not the framework itself.

They live *in the repository* because they are project property. They were kept
in a machine-local memory store until 2026-08-07, which meant a clone on a
different machine, or a lost memory directory, got the code without the rules
that keep its results honest.

---

## 1. The two loops, and why the outer one is more dangerous

**The inner loop** is the framework: propose a feature, score it, accept or
reject. It defends itself in code.

- The holdout is scored once. `TemporalProtocol` counts uses and raises on the
  second.
- Acceptance is judged against a noise band measured per run from deliberately
  worthless features, not against a fixed threshold.
- The DSL cannot express target encoding. No operation accepts the target as an
  argument, so the most common way an automated loop fools itself is
  unexpressible rather than merely discouraged.

Those are enforcement, not advice. A run that violates them fails.

**The outer loop** is a person or an agent changing the framework and reading
the results. **It has no enforcement at all.**

Running the loop many times and reporting the best result is selection against
the holdout, one level up. Choosing the seed count after seeing the numbers is
the same. Adjusting a threshold until an experiment passes is the same. Nothing
in the codebase can detect any of it, because from the code's point of view
each individual run was clean — and each one genuinely was.

The inner loop is protected from the framework. Only this file protects the
framework from the person improving it.

Two consequences follow, and both are uncomfortable:

- **The outer loop's failures look like progress.** A tuned experiment produces
  a pass. A well-chosen seed produces a headline number. Nothing looks wrong.
- **These rules bind hardest when the work is going well.** The moment to
  re-read this file is when an experiment is close to passing, not when it has
  clearly failed.

---

## 2. The four original rules

Adopted 2026-08-05, validated 2026-08-06.

### Rule 1 — Pre-register

Before a run, write down the change and what result counts as **failure**.

Worked examples, both in `agentic_feature_discovery_framework/experiments/`:

- `gate_metric_check.py` — the docstring states the losing condition, and the
  change lost. The gate stayed on AUC.
- `key_prior_check.py` — the same, at more length, including a seed-count
  table and a prediction logged before the run.

A losing condition written after the numbers are visible is not a
pre-registration. Neither is one that cannot fail; see rule 5, and see the note
below about a diagnostic that was filed under "cannot fail" and then failed.

### Rule 2 — Log every run, including the losing ones

Negative results go in `DESIGN.md`. Deleting them is how the outer loop starts
lying, and it is undetectable afterwards.

`DESIGN.md` currently records, deliberately: a rejected gate metric, an
unresolved variance experiment, a false accept caused by a seed bug, and three
published explanations that were later refuted.

### Rule 3 — One change per experiment

Never move the gate metric and the op set in the same run. Nothing then
attributes the difference.

When a comparison needs an extra arm that is *not* part of the pre-registered
test — as item 8 needed a plain-oracle arm to size item 10 — say so explicitly
in the pre-registration and in the write-up. An arm added quietly is a second
change.

### Rule 4 — Run the discriminating measurement before writing the explanation

**Why this rule exists.** On 2026-08-06, three explanations were published and
then refuted:

1. *"The causal-ops commit cost discovery."* Inferred from seed 0 alone
   (+0.01081 against +0.06203 pre-ops).
2. *"Group-key sampling was diluted."* A mechanism inferred from one seed's
   candidate composition.
3. *"The arms do not differ."* A null reported as a finding, at a quarter of
   the effect the design could resolve. Retracted in `b55641d`.

All three came from reasoning ahead of the data. The first two were refuted by
replication; the third was refuted by computing what the design could actually
detect — the document was making the inference it warns against one paragraph
later.

A plausible mechanism is not evidence. A mechanism that explains one seed
explains noise.

---

## 3. Three more rules, from item 8

These were written during item 8 and applied only to it. They generalise, and
each was nearly got wrong there.

### Rule 5 — The endpoint must measure the variable that is actually the problem

Not the variable that is easy to measure.

Item 8's losing condition originally tested whether the cardinality prior
raised the **mean** holdout delta. But item 8 existed to cut the **variance**
that was blocking item 10. A prior that lifted the mean and left the sd at
0.0182 would have passed that test and unblocked nothing at all.

The endpoint was moved to the spread before the run. The mean was kept as a
veto only — buying variance reduction by making every run mediocre is not
progress either.

**The owner caught this, not Claude.** The wrong endpoint had been written,
committed and was ready to run. Record that kind of correction; a protocol that
only remembers its successes is not a protocol.

A related trap from the same experiment: three of four "diagnostics" were
labelled as endpoints that *cannot fail*. One promptly failed — the near-unique
key share went up rather than down, which is what exposed a broken weight
function. **A check nobody expects to fail is a check nobody reads.**

### Rule 6 — Compute n from a power analysis before the run

State the resolvable effect next to the bar, in the pre-registration, before
any number exists.

n = 5 has power **0.33** against seeing a standard deviation halve. A run at
that n answers nothing whatever it returns, and a null from it is worse than no
result because it reads like evidence.

Running until the numbers look good and then stopping is the same selection
effect as setting the bar after seeing the result. Fixing n in advance is what
makes the stopping rule not a decision.

If wall-clock measurement later frees budget, n may be raised — but record it
as an amendment, state that the trigger was wall-clock and not an outcome, and
confirm no result from the experiment had been seen. Item 8 raised n from 16 to
26 this way after a run was timed at 2:43 against an assumed 7 minutes.

### Rule 7 — One shot per pre-registration

Lose, record, stop. Do not tune and re-run.

**Why:** an experiment that can be adjusted and retried will eventually pass.
It will pass because it was retried, not because the idea was right, and
nothing in the final write-up distinguishes the two.

The rule binds the **experiment**, not the code. Fixing a defect found by a
calculation that consults no outcome is allowed — item 8's weight function was
replaced after its peak was shown to sit at c/n = 0.098, a property computable
with zero runs and zero data. When this happens, say so explicitly, record what
was falsified and when, and confirm the endpoint was still unmeasured.

If that distinction is being used to justify a third or fourth revision, it has
become a loophole. One analytic fix before the shot is a correction; a habit of
them is tuning with extra steps.

**The disguised re-run: a successor item that narrows the previous rule to the
part that passed.** This is Rule 7 broken in a form that does not look like
tuning at all. Item 18 pre-registered two constraints; the absolute one failed
and the relative one passed. Item 19 was then opened as "re-decide with a
relative rule and more seeds" — a fresh item, a fresh pre-registration, a
larger and better-powered design, and a verdict effectively fixed in advance,
because the surviving rule is the one the data already satisfied.

Nothing about that reads as a re-run. It reads as doing the measurement
properly, and it arrives with a real power calculation attached.

**The check, before opening any successor to a failed experiment:** write down
which constraint failed and which passed. If the successor keeps only the ones
that passed, or moves a threshold to the side the point estimate landed on, it
is a re-run and Rule 7 forbids it. A successor is legitimate when it changes
the endpoint for a reason that was stated *before* the result, or when the
owner signs off on the change with the selection risk stated plainly.

### Rule 8 — Cap the resources of anything you start unattended

This runs on the owner's machine, beside their browser and their editor. A run
that exhausts memory does not fail politely; it takes the desktop with it, and
the kernel may kill something other than the offender.

**On 2026-08-09 an OpenFE fit on the full IEEE frame drove free memory to zero
and had to be killed.** The cost is quadratic in column count — 9 usable
columns on the oracle give 36 pairs, 431 on IEEE give 92,665 — and the estimate
came from the oracle without noticing the exponent. A wall-clock `timeout` was
set. It does nothing about memory.

Before launching anything long:

```bash
systemd-run --user --scope -p MemoryMax=2500M -p MemorySwapMax=0 python -m ...
```

The cap SIGKILLs the offending process and leaves everything else alone. Set it
from what is actually free, not from what the machine has. Check `free` first;
a desktop session can be holding 11 of 14 GB before you start.

**And cost the resource, not just the time.** "It worked on the oracle" is not
an estimate when the new input is 48x wider and the algorithm is quadratic.
This is the same failure as item 9's "proposals are free, so n = 60": a
resource assumed rather than computed.

### Rule 9 — A fulfilment agent gets Read and Write, short paths, and nothing else

The agentic LLM arm (DESIGN.md item 10) spawns a cold sub-agent to fulfil each
planner prompt. **On 2026-08-09 one such sub-agent ran `rm -rf` on a
repo-lookalike path.** Blast radius was zero — it had created that phantom tree
itself seconds earlier by mistyping `...-workflow` as `...-framework`, and was
deleting its own junk — but a general-purpose agent with Bash that "cleans up
after itself" is a footgun aimed at the project directory, and it recurred on
the very next seed.

Two fixes, both required:

  1. **Restrict the fulfilment agent to Read and Write.** No Bash, no other
     tools. The second time the typo happened the agent physically could not
     delete anything — it wrote a stray file and reported it, and the router
     cleaned up. Capability restriction, not instruction, is what held.
  2. **Hand it short, typo-proof paths.** The deep real path invites the
     `-framework`/`-workflow` slip. Symlink the io directory to something like
     `/tmp/llmio` and give the agent that. The recurrence stopped the moment
     the path got short.

And the standing rule this instance obeyed: the router (the orchestrating
session) verifies blast radius **independently** — `git status`, look for the
phantom tree, confirm the real tree's HEAD — before trusting any agent's own
account of what it deleted.

---

## 4. What counts as unresolved

**An experiment has three outcomes, not two: pass, fail, and unresolved at
this n.**

Unresolved must be reported as unresolved. It is not a pass, and it is not a
refutation. Forcing a third outcome into a binary is how a design that could
not answer the question gets written up as though it did.

The worked example is item 8:

| | |
|---|---|
| Pre-registered bar | sd ratio ≤ 0.67 |
| Design resolves | 0.60 at n = 26 |
| Observed | **0.829**, p = 0.18 |

0.829 is above the bar, so it did not pass. But the design could not have
detected a true ratio of 0.83 either, so the result is not evidence that the
prior does nothing. It was recorded as **UNRESOLVED**, and the prior was not
adjusted and re-run.

Say in the pre-registration what the design can resolve, so that the gap
between the bar and the resolution limit is visible *before* a result lands in
it.

A useful habit: write down what you expect, in advance, and check it after.
Item 8 predicted an sd ratio of 0.801 from a free proposal-level measurement
and observed 0.829. The experiment failed its own bar, and the prediction
succeeding is the more durable result — it turned an observational correlation
into one that survived an intervention.

---

## 5. Writing from a document is how you find out it is stale

Reading a document does not test it. Writing a second document *from* it does.

**The evidence, and it is a single instance.** `b55641d` retracted "the arms do
not differ" on 2026-08-06 but fixed only the analysis section of DESIGN.md. The
summary paragraph five lines later kept the retracted claim and undercounted
the project's own recorded failures. It survived the commit that caused it. It
survived a day of that document being read, cited and quoted back. It was found
within minutes of this file being drafted from that paragraph.

The mechanism is mechanical, not clever: a sentence can be read past, but it
cannot be **restated** without being parsed. Summarising is a comprehension
test that reading is not.

In practice:

- When a document is the source for a new one, treat every claim you carry over
  as unverified until you check it against the primary record — the commit, the
  run report, the code. Not against another summary.
- Prefer restating to quoting. A quote carries an error forward intact; a
  restatement forces it to surface.
- When a stale claim turns up, fix the **source**, not only the copy — and say
  what the stale claim was rather than silently overwriting it (rule 2). The
  correction is part of the record.

**Evidence level: one instance, found by accident, never deliberately tested.**
This is not an established technique and should not be quoted as one. It is
here because it costs nothing — the second document was being written anyway.
If it catches nothing over the next several documents, delete this section
rather than leaving it to accumulate authority it has not earned.

---

## 6. Recording decisions

`agentic_feature_discovery_framework/DECISIONS.md` holds the reasoning behind
decisions. Three rules govern it.

- **Every decision that changes the direction of the work gets an entry before
  the next commit** — not at the end of the session, when the reasoning has
  already been compressed into the result.
- **An entry must always have a `Rejected:` field.** If no alternative was
  considered, the thinking is not finished. `not recorded` is honest when
  backfilling old history; it is not acceptable for a decision made today.
- **Decisions settled mid-flight that never become a commit still get an
  entry.** That whole class was invisible until 2026-08-07.

**Run `python scripts/check_decisions.py` before committing a change to
DECISIONS.md.** It checks the file against its own claims: entry count,
evidence-class split, owner-decision count, all six fields present exactly once
per entry, chronological order, every cited commit hash resolving, and the
recalled-evidence warning still present and unreworded. Exit code 1 on any
failure.

It exists because the header counts were wrong four times in a row, each time
because an entry was added and the header was not, and one of those errors
survived a commit. The owner-count check is the one that matters most: this
file exists partly to stop the history reading as more owner-directed than it
was, and a count that drifts upward unchallenged defeats that.

Two honest limits. It checks **consistency, not truth** — it cannot tell you
whether an entry's `Rejected:` field is accurate, and nothing replaces reading
one. And **it is not automatic**: it is a script someone has to run, so it is
still a rule, only a cheaper one to obey. It is the first piece of the outer
loop with any enforcement at all, which says more about the rest than about it.

**Run it as the last step before committing anything that touches
`DECISIONS.md`, not afterwards.** On 2026-08-08 commit `4b5f95d` landed an entry
whose `Source:` cited no artifact — a failure the checker catches — and it was
found only when the *next* entry was added a while later. A check run after the
commit is an audit, not a gate, and it catches the problem at the point where
fixing it costs a second commit instead of none. That is the same shape as the
header-count drift it was written to stop.

```bash
python scripts/check_decisions.py
```

The division of labour between the four files:

| File | Holds |
|---|---|
| `DESIGN.md` | what was measured, and what is still open |
| `git log` | what changed |
| `DECISIONS.md` | what was rejected, and why |
| `PROTOCOL.md` | the rules for changing any of the above |

---

## 7. This file is the source of truth

If a memory entry, a cached summary, or anything else contradicts this file,
**this file wins.**

Do not fix a rule by editing memory. Memory is machine-local, invisible to a
clone, and cannot be reviewed in a diff. Edit this file, and commit the change
so it can be argued with.

`memory/outer-loop-protocol.md` is a pointer to this file and holds no rules of
its own. If it ever grows a rule that is not here, that rule has no standing.

Changes to this file are themselves outer-loop changes: they get a DECISIONS.md
entry, and the commit message says what the rule replaces and why.

---

## Known limits of this protocol

Stated because a protocol that claims completeness is the same failure it exists
to prevent.

- **Nothing here is enforced by code.** Every rule can be skipped silently. The
  only defences are the commit record and a reader.
- **"Direction-changing" is a judgment call** (rule in §6). Decisions judged
  routine are never written down, and are afterwards indistinguishable from
  decisions never made.
- **Rule 7's experiment/code distinction is a boundary, not a bright line.** It
  was applied once, in good faith, with the reasoning recorded. It could be
  abused.
- **These rules were derived from two experiments** — the gate metric and the
  key prior. Both were single-agent, offline, cheap to replicate. They may not
  transfer to expensive or online experiments.
- **The example in rule 4 was itself miscounted until 2026-08-07.** DESIGN.md
  said "two wrong explanations" and then carried the third one — "the arms do
  not differ" — as though it were the correct conclusion, five lines after
  retracting it. The error survived the commit that fixed the analysis
  (`b55641d`) and was found only when this file was written from it. A rule is
  no protection if the record it points at is stale, so check the source rather
  than the summary.
