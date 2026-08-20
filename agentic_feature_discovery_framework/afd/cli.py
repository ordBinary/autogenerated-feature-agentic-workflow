"""Command-line entry point.

    python -m afd.cli --dataset synthetic --iterations 5
    python -m afd.cli --dataset ieee --sample-rows 120000 --evaluations 60

The synthetic dataset is the default on purpose. It is the only configuration
in which the correct answer is known, so it is the one to run first and the one
to re-run after any change to the harness or the validator.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time

import numpy as np

from .agents.critic import RuleCritic
from .agents.planner import (
    LLMPlanner,
    TemplatePlanner,
    anthropic_client,
    frame_key_cardinality,
)
from .contracts import Budget
from .dsl import WITHHELD_OPS
from .evaluation.harness import EvalHarness, HarnessConfig
from .evaluation.protocol import TemporalProtocol
from .memory.store import MemoryStore
from .orchestrator import LoopConfig, Orchestrator


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="afd", description=__doc__)
    p.add_argument("--dataset", choices=["synthetic", "ieee", "paysim"],
                   default="synthetic")
    p.add_argument("--planner", choices=["template", "llm"], default="template")
    p.add_argument("--model", default="claude-sonnet-5", help="model for --planner llm")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--rows", type=int, default=100_000, help="synthetic row count")
    p.add_argument(
        "--distractor-keys",
        type=int,
        default=0,
        help=(
            "synthetic only: add N high-cardinality group keys shaped like "
            "card_id but independent of the target. They make the cardinality "
            "prior falsifiable -- see experiments/key_prior_check.py."
        ),
    )
    p.add_argument("--sample-rows", type=int, default=120_000, help="ieee slice size")
    p.add_argument("--iterations", type=int, default=6)
    p.add_argument("--evaluations", type=int, default=80)
    p.add_argument("--minutes", type=float, default=45.0)
    p.add_argument(
        "--patience",
        type=int,
        default=3,
        help="Iterations without an acceptance before halting.",
    )
    p.add_argument("--proposals", type=int, default=12, help="proposals per iteration")
    p.add_argument("--n-seeds", type=int, default=3, help="model seeds per fold")
    p.add_argument("--folds", type=int, default=3)
    p.add_argument(
        "--purge-seconds", type=float, default=86400.0,
        help=(
            "Gap between a fold's train end and validation start, removing the "
            "temporal-leakage overlap that backward-looking features create. "
            "Default 86400 (1 day) suits IEEE/synthetic. PaySim's time grain is "
            "1 hour and its early steps are dense, so a smaller purge (e.g. "
            "3600) is appropriate there -- you cannot purge finer than the grain."
        ),
    )
    p.add_argument(
        "--memory-dir",
        default=None,
        help=(
            "Share a memory store across runs. Default is an isolated store "
            "per run: cross-run dedup is correct for a continuing research "
            "program but fatal for replicate runs, since the second run of a "
            "seed would reject every candidate the first already tried."
        ),
    )
    p.add_argument(
        "--base-cols",
        choices=["auto", "ieee-core", "paysim-core", "paysim-core-nobalance"],
        default="auto",
        help=(
            "Baseline feature set. 'ieee-core' uses TransactionAmt, C1-C14, "
            "D1-D15 and dist1/dist2 rather than all 394 columns. The V1-V339 "
            "block is anonymised, largely redundant, and dominates fit time "
            "without changing what the loop is being asked to discover. "
            "'paysim-core' uses amount, step, type and the four balance "
            "columns, leaving the near-unique account ids as group keys only. "
            "'paysim-core-nobalance' drops the four balance columns from the "
            "BASE only -- they stay in the frame for the DSL to build from -- "
            "so the balance-error relationship is not pre-encoded in the "
            "baseline and a feature that reconstructs it has real lift to add. "
            "That is the design of the PaySim discovery study "
            "(experiments/paysim_discovery_prereg.md); use it for nothing else."
        ),
    )
    p.add_argument(
        "--ops",
        choices=["all", "causal"],
        default="all",
        help=(
            "'causal' restricts the planner to operations computable at "
            "prediction time. Use it for any number meant to describe a "
            "deployable fraud model; 'all' reproduces the convention used by "
            "published IEEE-CIS work, which aggregates over the whole frame."
        ),
    )
    p.add_argument(
        "--key-prior",
        action="store_true",
        help=(
            "Weight group-key sampling by cardinality: prefer keys with enough "
            "levels to carry information and enough rows per level to estimate "
            "an aggregate. Off by default so the pre-prior runs stay the "
            "control arm. See DESIGN.md item 8."
        ),
    )
    p.add_argument(
        "--metric",
        choices=["auc", "precision"],
        default="auc",
        help=(
            "Which metric drives the accept gate. 'precision' uses precision "
            "at --review-capacity, which is what a fraud team operates on: at "
            "a 3.5%% positive rate no one reviews every alert, so AUC gives "
            "credit for ranking that is never acted on. Both metrics are "
            "measured on every fit whichever is selected."
        ),
    )
    p.add_argument(
        "--review-capacity",
        type=float,
        default=0.01,
        help=(
            "Share of transactions the review queue can hold, for --metric "
            "precision. 0.01 of a 120k slice is 1200 alerts against about "
            "4200 frauds, so recall is capped near 0.29."
        ),
    )
    p.add_argument(
        "--no-holdout",
        action="store_true",
        help=(
            "Skip holdout scoring. Use for a FEASIBILITY run on a dataset with "
            "no pre-registered study yet: it reports the measured noise band, "
            "the wall-clock and how many candidates clear the gate, without "
            "ever revealing a holdout delta. Seeing that delta would let a "
            "later study's sample and budget be tuned to flatter it -- the "
            "outer-loop selection PROTOCOL.md forbids. See LoopConfig."
        ),
    )
    p.add_argument("--quiet", action="store_true")
    return p


# A defensible, compact baseline for IEEE-CIS. Fixed rather than selected on
# the data, so it cannot be tuned to flatter a particular run.
IEEE_CORE = (
    ["TransactionAmt", "dist1", "dist2"]
    + [f"C{i}" for i in range(1, 15)]
    + [f"D{i}" for i in range(1, 16)]
)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.WARNING if args.quiet else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    ground_truth = None
    if args.dataset == "synthetic":
        from .data.synthetic import make_synthetic

        frame, spec, ground_truth = make_synthetic(
            n_rows=args.rows,
            seed=args.seed,
            n_distractor_keys=args.distractor_keys,
        )
    elif args.dataset == "paysim":
        from .data.paysim import load_paysim

        frame, spec = load_paysim(sample_rows=args.sample_rows)
    else:
        from .data.ieee import load_ieee

        frame, spec = load_ieee(sample_rows=args.sample_rows)

    y = frame[spec.target].to_numpy().astype(np.int8)

    base_columns = None
    if args.base_cols == "paysim-core":
        from .data.paysim import PAYSIM_CORE

        present = set(frame.columns)
        base_columns = [c for c in PAYSIM_CORE if c in present]
    elif args.base_cols == "paysim-core-nobalance":
        # The PaySim discovery study base: step, type, amount and NOT the four
        # balance columns. Derived from PAYSIM_CORE[:3] so it cannot drift from
        # the three columns the pre-registration fixed. The balance columns stay
        # in `frame` -- only the base is weakened -- so the loop must discover
        # the balance-error signal rather than read it pre-encoded.
        from .data.paysim import PAYSIM_CORE

        present = set(frame.columns)
        base_columns = [c for c in PAYSIM_CORE[:3] if c in present]
    elif args.base_cols == "ieee-core":
        present = set(frame.columns)
        base_columns = [c for c in IEEE_CORE if c in present]

    protocol = TemporalProtocol(
        n_folds=args.folds, seed=args.seed, purge_seconds=args.purge_seconds)
    harness = EvalHarness(
        frame=frame,
        y=y,
        spec=spec,
        protocol=protocol,
        config=HarnessConfig(
            n_seeds=args.n_seeds,
            seed_base=args.seed,
            metric=args.metric,
            review_capacity=args.review_capacity,
        ),
        base_columns=base_columns,
    )

    if args.planner == "llm":
        planner = LLMPlanner(client=anthropic_client(model=args.model))
    else:
        planner = TemplatePlanner(
            seed=args.seed,
            causal_only=args.ops == "causal",
            # The bounded-lookback (window) and quantile-binning families are
            # registered but withheld from the default op set until DESIGN.md
            # item 9 decides on each. Adopting one is removing it from
            # WITHHELD_OPS, and it obliges a headline re-measurement.
            exclude_ops=WITHHELD_OPS,
            key_cardinality=(
                frame_key_cardinality(frame, spec) if args.key_prior else None
            ),
        )

    memory_dir = args.memory_dir
    if memory_dir is None:
        # Unique per invocation, so re-running the same seed reproduces the
        # same result instead of finding everything already tried.
        stamp = time.strftime("%Y%m%d-%H%M%S")
        memory_dir = f"runs/memory-{args.dataset}-{args.planner}-s{args.seed}-{stamp}"

    orch = Orchestrator(
        frame=frame,
        spec=spec,
        harness=harness,
        store=MemoryStore(memory_dir),
        planner=planner,
        critic=RuleCritic(),
        budget=Budget(
            max_iterations=args.iterations,
            max_evaluations=args.evaluations,
            max_seconds=args.minutes * 60,
            patience_iterations=args.patience,
        ),
        config=LoopConfig(
            proposals_per_iteration=args.proposals,
            score_holdout=not args.no_holdout,
        ),
        seed=args.seed,
    )

    report = orch.run()
    summary = report.to_dict()

    # The recovery report is the only objective measure of whether the loop
    # works, so it is printed for synthetic runs rather than buried in JSON.
    if ground_truth is not None:
        from .data.synthetic import recovery_report

        # Pass the frame so matching is by value, not by string. Without it
        # the report under-credits: a planted mechanism found under a
        # different expression scores as a miss. DESIGN.md item 6.
        summary["recovery"] = recovery_report(
            [c.expr for c in report.accepted], ground_truth, frame=frame, spec=spec
        )

    print(json.dumps(summary, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
