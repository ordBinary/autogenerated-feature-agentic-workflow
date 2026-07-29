"""Acceptance tests for afd.memory (MemoryStore + summarize).

Run with:  python -m pytest tests/ -x -q
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from afd.contracts import (
    ColumnSpec,
    DatasetSpec,
    EvalResult,
    FeatureCandidate,
    FoldScore,
    RejectReason,
    Stage,
    Verdict,
)
from afd.dsl import canonicalize
from afd.memory import MemoryStore
from afd.memory.summarize import diversity_report, suggest_underexplored, summarize_for_planner


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _accepted_candidate(expr: str, delta: float, name: str = "") -> FeatureCandidate:
    cand = FeatureCandidate(expr=expr, hypothesis="h", name=name or expr, proposed_by="test")
    cand.canonical = canonicalize(expr)
    ev = EvalResult(
        metric="auc",
        n_folds=3,
        n_seeds=2,
        baseline_mean=0.700,
        with_feature_mean=0.700 + delta,
        delta_mean=delta,
        delta_std=0.001,
        noise_band=0.0005,
        verdict=Verdict.STRONG,
        fold_scores=[FoldScore(0, 0, 0.700, 0.700 + delta), FoldScore(1, 0, 0.69, 0.69 + delta)],
        fit_seconds=12.5,
    )
    cand.evaluation = ev
    cand.advance(Stage.ACCEPTED)
    return cand


def _rejected_candidate(
    expr: str, reason: RejectReason, detail: str = "boom"
) -> FeatureCandidate:
    cand = FeatureCandidate(expr=expr, hypothesis="h", name=expr, proposed_by="test")
    cand.canonical = canonicalize(expr)
    cand.reject(reason, detail)
    return cand


def _evaluated_not_accepted(expr: str, verdict: Verdict = Verdict.NEUTRAL) -> FeatureCandidate:
    cand = FeatureCandidate(expr=expr, hypothesis="h", name=expr, proposed_by="test")
    cand.canonical = canonicalize(expr)
    cand.evaluation = EvalResult(
        metric="auc",
        n_folds=3,
        n_seeds=1,
        baseline_mean=0.7,
        with_feature_mean=0.7001,
        delta_mean=0.0001,
        delta_std=0.0008,
        noise_band=0.0005,
        verdict=verdict,
        fit_seconds=4.0,
    )
    cand.advance(Stage.EVALUATED)
    return cand


# ---------------------------------------------------------------------------
# 1. round trip
# ---------------------------------------------------------------------------


def test_round_trip(tmp_path: Path):
    cand = _accepted_candidate("add(a,b)", delta=0.01234)

    store1 = MemoryStore(base_dir=tmp_path / "rt")
    store1.record(cand)

    # Fresh instance -- must reload from disk, not from any shared state.
    store2 = MemoryStore(base_dir=tmp_path / "rt")
    loaded = store2.lookup(cand.fingerprint)

    assert loaded is not None
    assert loaded["fingerprint"] == cand.fingerprint
    assert loaded["candidate"] == cand.to_dict()
    assert loaded["_stream"] == "accepted"


# ---------------------------------------------------------------------------
# 2. cross-run dedup: formatting variant + differently-spelled equivalent
# ---------------------------------------------------------------------------


def test_cross_run_dedup_formatting_and_spelling(tmp_path: Path):
    base = tmp_path / "dedup"

    store1 = MemoryStore(base_dir=base)
    store1.record(_evaluated_not_accepted("a+b"))

    # Reopen as a fresh instance (simulates a new run/process).
    store2 = MemoryStore(base_dir=base)
    assert store2.seen("b + a") is True, "commutative formatting variant must dedup"
    assert store2.seen("b+a") is True

    # A genuinely un-seen expression should not be flagged.
    assert store2.seen("sub(a,b)") is False

    store2.record(_evaluated_not_accepted("a/b"))
    store3 = MemoryStore(base_dir=base)
    assert store3.seen("div(a,b)") is True, "operator-vs-function spelling must dedup"


# ---------------------------------------------------------------------------
# 3. rejection retains traceback + reason
# ---------------------------------------------------------------------------


def test_rejection_retains_traceback_and_reason(tmp_path: Path):
    traceback_text = (
        "Traceback (most recent call last):\n"
        '  File "afd/validate/execute.py", line 42, in run\n'
        "    result = op.build(*args)\n"
        "ZeroDivisionError: division by zero"
    )
    cand = _rejected_candidate("div(a,b)", RejectReason.RUNTIME_ERROR, traceback_text)

    store = MemoryStore(base_dir=tmp_path / "rej")
    store.record(cand)

    loaded = store.lookup(cand.fingerprint)
    assert loaded is not None
    assert loaded["candidate"]["reject_reason"] == "runtime_error"
    assert "ZeroDivisionError" in loaded["candidate"]["reject_detail"]
    assert "Traceback" in loaded["candidate"]["reject_detail"]

    stats = store.stats()
    assert stats["by_reject_reason"]["runtime_error"] == 1


# ---------------------------------------------------------------------------
# 4. corruption tolerance
# ---------------------------------------------------------------------------


def test_corrupted_last_line_does_not_break_loading(tmp_path: Path):
    base = tmp_path / "corrupt"
    store = MemoryStore(base_dir=base)
    store.record(_rejected_candidate("count_by(uid1)", RejectReason.CONSTANT))
    store.record(_rejected_candidate("count_by(uid2)", RejectReason.CONSTANT))

    rejected_path = base / "rejected.jsonl"
    lines = rejected_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2

    # Simulate a crash mid-write: truncate the last line mid-object.
    truncated = lines[-1][: len(lines[-1]) // 2]
    rejected_path.write_text(lines[0] + "\n" + truncated, encoding="utf-8")

    # Must not raise.
    fresh = MemoryStore(base_dir=base)
    stats = fresh.stats()
    assert stats["bad_lines"]["rejected"] == 1
    assert stats["counts_by_stream"]["rejected"] == 1  # only the good line survived


# ---------------------------------------------------------------------------
# 5. diversity_report discriminates collapse vs. variety
# ---------------------------------------------------------------------------


def test_diversity_report_discriminates(tmp_path: Path):
    collapsed = MemoryStore(base_dir=tmp_path / "collapsed")
    for col in ["card1", "card2", "card3", "addr1", "addr2", "uid"]:
        collapsed.record(_accepted_candidate(f"count_by({col})", delta=0.002))

    varied = MemoryStore(base_dir=tmp_path / "varied")
    varied.record(_accepted_candidate("count_by(card1)", delta=0.002))
    varied.record(_accepted_candidate("add(amt,fee)", delta=0.0015))
    varied.record(_accepted_candidate("div(amt,fee)", delta=0.0018))
    varied.record(_accepted_candidate("mean_by(amt,card2)", delta=0.0012))
    varied.record(_accepted_candidate("zscore_by(amt,addr1)", delta=0.0021))
    varied.record(_accepted_candidate("hour_of(t)", delta=0.0009))

    rc = diversity_report(collapsed)
    rv = diversity_report(varied)

    print("\ncollapsed op report:", rc["op"])
    print("varied op report:", rv["op"])

    # Collapsed memory: a single root op ("count_by") -> maximal concentration,
    # zero diversity.
    assert rc["op"]["n_distinct"] == 1
    assert rc["op"]["hhi"] == pytest.approx(1.0)
    assert rc["op"]["normalized_entropy"] == pytest.approx(0.0)

    # Varied memory: six distinct root ops in roughly equal proportion ->
    # much lower concentration, much higher entropy.
    assert rv["op"]["n_distinct"] == 6
    assert rv["op"]["hhi"] < rc["op"]["hhi"]
    assert rv["op"]["normalized_entropy"] > rc["op"]["normalized_entropy"]
    assert rv["op"]["normalized_entropy"] == pytest.approx(1.0)  # uniform over 6 ops

    # The discrimination must be real, not a rounding artifact.
    assert rc["op"]["hhi"] - rv["op"]["hhi"] > 0.5


def test_suggest_underexplored_prioritizes_zero_count(tmp_path: Path):
    store = MemoryStore(base_dir=tmp_path / "underexplored")
    store.record(_accepted_candidate("count_by(card1)", delta=0.002))
    store.record(_accepted_candidate("count_by(card2)", delta=0.002))

    spec = DatasetSpec(
        name="ds",
        target="isFraud",
        columns=[
            ColumnSpec(name="card1", dtype="categorical"),
            ColumnSpec(name="card2", dtype="categorical"),
            ColumnSpec(name="amt", dtype="numeric"),
        ],
    )
    hints = suggest_underexplored(store, spec, k=5)
    assert 0 < len(hints) <= 5
    # "count_by" is the only over-represented op; something else should surface.
    assert any("count_by" not in h for h in hints)


# ---------------------------------------------------------------------------
# 6. summarize_for_planner stays bounded and keeps the grouped failure digest
# ---------------------------------------------------------------------------


def test_summarize_for_planner_bounded_with_500_records(tmp_path: Path):
    store = MemoryStore(base_dir=tmp_path / "big")

    reasons = list(RejectReason)
    long_detail = "Traceback (most recent call last):\n" + ("  frame\n" * 100) + "ValueError: bad"
    for i in range(450):
        reason = reasons[i % len(reasons)]
        store.record(_rejected_candidate(f"count_by(col{i})", reason, long_detail))
    for i in range(40):
        store.record(_evaluated_not_accepted(f"mean_by(amt,col{i})"))
    for i in range(10):
        store.record(_accepted_candidate(f"zscore_by(amt,seg{i})", delta=0.001 * (i + 1)))

    assert store.stats()["total_records"] == 500

    digest = summarize_for_planner(store, spec=None, max_tokens_approx=1500)

    max_chars = 1500 * 4
    assert len(digest) <= max_chars
    assert "FAILURE PATTERNS" in digest
    assert "TOP ACCEPTED FEATURES" in digest
    assert "DO NOT PROPOSE" in digest
    # Grouped, not enumerated: with ~14 reject reasons the digest should be a
    # couple hundred lines at most, nowhere near 500+.
    assert digest.count("\n") < 150

    # A tight budget must still clamp correctly.
    tight = summarize_for_planner(store, spec=None, max_tokens_approx=50)
    assert len(tight) <= 50 * 4
    print(f"\nfull digest chars={len(digest)} (budget {max_chars}); tight digest chars={len(tight)}")


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
