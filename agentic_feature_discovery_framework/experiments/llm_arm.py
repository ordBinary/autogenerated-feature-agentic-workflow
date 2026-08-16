"""Item 10: the agentic LLM planner arm against the random control.

Pre-registration. Written and committed BEFORE any number below was produced.

=============================================================================
WHAT CHANGED, AND WHY THIS NEEDS NO API KEY
=============================================================================

`LLMPlanner` takes `client: Callable[[str], str]` -- any prompt->text function.
`anthropic_client` is one implementation. This file adds another,
`AgentBridgeClient`, backed by an agent in the loop rather than an API call.
The framework was designed as an agentic workflow; the API key was an artifact
of the one client written first, not a property of the idea. So item 10's block
was never "money" -- it was that nobody had wired the agent as a client.

=============================================================================
THE BLINDING RULE, STATED AS A BINDING CONSTRAINT
=============================================================================

This is the part that makes the run valid, and it binds the human/agent driving
it, not just the code.

The orchestrating context (the session running this experiment) has read
`afd/data/synthetic.py` and therefore knows the oracle's four planted
expressions verbatim. If it proposed features, or shaped the prompts, or chose
when to retry, that knowledge would leak into the arm. So:

  1. **The framework produces every prompt mechanically** -- `_PROMPT` filled
     from the target-blind `DatasetSpec` (invariant 4), the op registry, and
     the real `MemoryStore` digest. The orchestrator does this; no human hand
     is in it.

  2. **`AgentBridgeClient` writes each prompt to a file and BLOCKS** until a
     sibling response file appears. The orchestrator therefore runs once, start
     to finish, pausing at each planner call.

  3. **A COLD agent fulfils each pending prompt.** It is spawned fresh -- it
     inherits none of the orchestrating context -- and receives ONLY the prompt
     file. The fixed spawn template it is given carries file paths and nothing
     else:

         "Read {prompt_path}. Do exactly what it asks. Write your JSON array
          answer to {response_path}. Reply only 'done' -- do not report the
          contents."

  4. **The orchestrating context is a router.** It detects a pending prompt and
     spawns an agent at it. It does NOT read the prompt, does NOT read the
     response, does NOT summarise or comment on proposals, does NOT decide
     retries (there are none -- malformed JSON is dropped by
     `parse_llm_features`, exactly as the API arm drops it). Its only decisions
     are control-flow: is a prompt pending? is the run done?

If that line cannot be held mechanically, the honest outcome is "wired,
blinding not enforceable from a contaminated orchestrator, needs a fresh
session" -- a real result, not a failure. The `.prompt` and `.response` files
are the audit trail: anyone can check the responses answer the prompts and that
no side information entered.

=============================================================================
THE COMPARISON
=============================================================================

Fresh oracle seeds 100-105 (n = 6), disjoint from every seed used elsewhere --
0-11 spent their holdout in the OpenFE comparison. Two arms, identical budget:

    control   TemplatePlanner, random type-correct sampling (ignores memory)
    llm       LLMPlanner via AgentBridgeClient (uses the memory digest -- that
              the control ignores it is the documented asymmetry and the whole
              point of the control; giving the LLM memory is fair, not a favour)

Both at iterations=2, proposals=20, evaluations=40. Both accepted sets are
scored on ONE holdout per seed via `take_holdout_for(("control","llm"))`, so the
two arms share the single holdout look and the arm set is fixed before any
score is read.

=============================================================================
ENDPOINT AND RULE (pre-registered)
=============================================================================

**PRIMARY: holdout AUC gain over base, paired by seed, llm - control.** This is
the claim CLAUDE.md and DESIGN.md both state -- "LLM planning beats random
type-correct sampling at equal evaluation budget." It is NOT swapped for
recovery, which would be the lower-variance metric on exactly the axis the LLM
is expected to win (reasoning to the group key); choosing it would be picking
the endpoint that flatters the arm.

**SECONDARY, reported not decisive: planted-signal recovery** (fraction of 4,
by value via `recovery_report`), and features accepted per arm.

**POWER, AND THE HONEST LABEL.** Oracle holdout sd is 0.01642 (n=26, and at a
DIFFERENT config -- iterations=5 -- so it is borrowed, not measured for this
budget). Paired difference sd is bounded by sqrt(2)x that = 0.0232. At n=6 the
resolvable paired difference is 2*0.0232/sqrt(6) = **0.0189**, more than half a
whole run's gain. **This run is underpowered by design and is expected to be
unresolved unless the effect is very large.** Its primary purpose is threefold
and stated plainly so no headline is smuggled out of a small n:

    (a) prove the agentic arm RUNS and produces valid, gate-passing features;
    (b) a first paired directional read;
    (c) measure the LLM arm's OWN between-seed variance, so a properly powered
        run can be costed -- which still needs owner sign-off.

**THE CLAIM THAT MAY BE MADE.** "LLM beats control" only at paired t > 2 on the
primary. "Control beats LLM" reported in those words at t < -2. Otherwise
**unresolved at n = 6**, which is the expected outcome and not a disappointment.

**ONE SHOT.** No re-running with more seeds, a different budget, or a different
endpoint because this one was disliked.

    # headless, per seed -- the control arm and holdout scoring:
    python -m experiments.llm_arm --seed 100 --arm both
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
import warnings
from pathlib import Path

import numpy as np

N_SEEDS = 6
SEED_BASE = 100
ROWS = 120_000
ITERATIONS = 2
PROPOSALS = 20
EVALUATIONS = 40
ARMS = ("control", "llm")
IO_ROOT = Path("runs/llm_arm")


class AgentBridgeClient:
    """A prompt->text client fulfilled by a cold agent, through files.

    __call__ writes the prompt to `{hash}.prompt` and blocks until
    `{hash}.response` appears, then returns its text. The framework never spawns
    the agent -- the orchestrating context does, pointing a fresh agent at the
    prompt file and nothing else. See the module docstring's blinding rule.
    """

    def __init__(self, io_dir: Path, timeout: float = 3600.0, poll: float = 3.0):
        self.io_dir = Path(io_dir)
        self.io_dir.mkdir(parents=True, exist_ok=True)
        self.timeout = timeout
        self.poll = poll
        self.n_calls = 0

    def __call__(self, prompt: str) -> str:
        h = hashlib.sha1(prompt.encode()).hexdigest()[:16]
        pf = self.io_dir / f"{h}.prompt"
        rf = self.io_dir / f"{h}.response"
        if not rf.exists():
            pf.write_text(prompt)  # the pending signal the router watches for
            waited = 0.0
            while not rf.exists():
                time.sleep(self.poll)
                waited += self.poll
                if waited > self.timeout:
                    raise TimeoutError(
                        f"no response for {pf} within {self.timeout}s; "
                        "the router did not fulfil this prompt"
                    )
        self.n_calls += 1
        return rf.read_text()


def _accepted_exprs(frame, spec, y, seed, planner, token, *, arm):
    """Run one arm to its accepted set.

    `arm` is REQUIRED and goes into the memory-store path. Without it, two arms
    of the same seed shared one MemoryStore and the arm that ran second was
    forbidden from re-proposing the first arm's accepts -- a confound that
    invalidated the domain-arm comparison (DESIGN.md item 9 result, retracted).
    Each arm gets its own store, restoring the independence invariant 7 protects.
    """
    from afd.agents.critic import RuleCritic
    from afd.contracts import Budget
    from afd.evaluation.harness import EvalHarness, HarnessConfig
    from afd.evaluation.protocol import TemporalProtocol
    from afd.memory.store import MemoryStore
    from afd.orchestrator import LoopConfig, Orchestrator

    harness = EvalHarness(
        frame=frame, y=y, spec=spec,
        protocol=TemporalProtocol(n_folds=3, seed=seed),
        config=HarnessConfig(n_seeds=3, seed_base=seed),
    )
    orch = Orchestrator(
        frame=frame, spec=spec, harness=harness,
        store=MemoryStore(f"runs/llm_arm/{token}/mem_{seed}_{arm}"),
        planner=planner, critic=RuleCritic(),
        budget=Budget(max_iterations=ITERATIONS, max_evaluations=EVALUATIONS),
        config=LoopConfig(score_holdout=False, runs_dir="runs/llm_arm",
                          proposals_per_iteration=PROPOSALS),
        seed=seed,
    )
    return [c.expr for c in orch.run().accepted]


def run_seed(seed: int, args) -> dict:
    import polars as pl

    from afd.agents.planner import LLMPlanner, TemplatePlanner
    from afd.data.synthetic import make_synthetic, recovery_report
    from afd.dsl import WINDOW_OPS, compile_expr
    from afd.evaluation.harness import _frame_to_matrix
    from afd.evaluation.protocol import TemporalProtocol
    from experiments.baseline_compare import fit_auc

    frame, spec, gt = make_synthetic(n_rows=args.rows, seed=seed)
    y = frame[spec.target].to_numpy().astype(np.int8)
    token = f"{int(time.time())}_{seed}"

    planners = {
        "control": TemplatePlanner(seed=seed, exclude_ops=WINDOW_OPS),
        "llm": LLMPlanner(client=AgentBridgeClient(IO_ROOT / f"seed_{seed}")),
    }
    exprs = {arm: _accepted_exprs(frame, spec, y, seed, planners[arm], token, arm=arm)
             for arm in ARMS}

    proto = TemporalProtocol(n_folds=3, seed=seed)
    t = frame[spec.time_col].to_numpy().astype(np.float64)
    # base is scored too, so it is part of the declared set. It carries no
    # selection risk -- it is the fixed reference, named in the pre-registration
    # before any run -- but confirm_arms rightly insists the declared and scored
    # sets are identical, and it caught this omission.
    hold = proto.take_holdout_for(("base", *ARMS), t, y)
    dev, ho = hold.train_idx, hold.val_idx
    used = np.concatenate([dev, ho])
    i_dev, i_ho = np.arange(dev.size), np.arange(dev.size, used.size)
    y_used = y[used]

    usable = set(spec.usable_columns())
    X_base = _frame_to_matrix(
        frame, [c for c in frame.columns if c in usable]
    ).astype(np.float64)[used]
    cols = set(frame.columns)

    def arm_matrix(es):
        if not es:
            return X_base
        extra = [frame.select(
            compile_expr(e, cols, time_col=spec.time_col).alias("v")
        )["v"].cast(pl.Float64).to_numpy()[used] for e in es]
        return np.column_stack([X_base] + extra)

    base_auc = fit_auc(X_base, y_used, i_dev, i_ho, seed)
    scores = {"base": base_auc}
    for arm in ARMS:
        scores[arm] = fit_auc(arm_matrix(exprs[arm]), y_used, i_dev, i_ho, seed)
    proto.confirm_arms(["base", *ARMS])

    def recov(es):
        rep = recovery_report(es, gt, frame=frame, spec=spec)
        return rep.get("recall", rep.get("recovered_fraction"))

    return {
        "seed": seed, "base": base_auc,
        "control": scores["control"] - base_auc,
        "llm": scores["llm"] - base_auc,
        "k_control": len(exprs["control"]), "k_llm": len(exprs["llm"]),
        "recov_control": recov(exprs["control"]), "recov_llm": recov(exprs["llm"]),
        "exprs_control": exprs["control"], "exprs_llm": exprs["llm"],
    }


def score(rows):
    c = np.array([r["control"] for r in rows])
    l = np.array([r["llm"] for r in rows])
    d = l - c
    se = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else float("nan")
    t = float(d.mean() / se) if se else float("nan")
    print(f"\n{'=' * 70}\nITEM 10 ({len(rows)} seeds, oracle, equal budget)\n{'=' * 70}")
    print(f"  control gain over base   {c.mean():+.5f} +- {c.std(ddof=1):.5f}   "
          f"recovery {np.mean([r['recov_control'] for r in rows]):.3f}")
    print(f"  llm     gain over base   {l.mean():+.5f} +- {l.std(ddof=1):.5f}   "
          f"recovery {np.mean([r['recov_llm'] for r in rows]):.3f}")
    print(f"  paired llm - control     {d.mean():+.5f}, sd {d.std(ddof=1):.5f}, "
          f"se {se:.5f}, t = {t:.2f}")
    verdict = ("LLM beats control" if t > 2 else "CONTROL BEATS LLM" if t < -2
               else f"unresolved at n = {len(rows)} (expected; underpowered)")
    print(f"\n  VERDICT: {verdict}")
    return t, verdict


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rows", type=int, default=ROWS)
    p.add_argument("--seed", type=int, help="run one seed")
    p.add_argument("--out", default="experiments/llm_arm.json")
    p.add_argument("--score-only", action="store_true")
    args = p.parse_args()
    warnings.filterwarnings("ignore")

    try:
        rows = json.load(open(args.out))["rows"]
    except Exception:
        rows = []
    done = {r["seed"] for r in rows}

    if not args.score_only:
        seeds = [args.seed] if args.seed is not None else [
            SEED_BASE + i for i in range(N_SEEDS)]
        for seed in seeds:
            if seed in done:
                continue
            r = run_seed(seed, args)
            rows.append(r)
            json.dump({"rows": rows}, open(args.out, "w"), indent=2)
            print(f"seed {seed}: control {r['control']:+.5f} (k={r['k_control']}) "
                  f"llm {r['llm']:+.5f} (k={r['k_llm']})", flush=True)

    if rows:
        t, verdict = score(rows)
        json.dump({"rows": rows, "t": t, "verdict": verdict},
                  open(args.out, "w"), indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
