"""Gates on the recovery metric (DESIGN.md item 6).

Two defects are being fixed and each has a test that fails on the old
behaviour:

1. String matching scored a planted mechanism found under a different
   expression as a miss.
2. Greedy per-feature matching would let one accepted column claim several
   planted features, because three of the four planted features on this
   oracle are functions of `card_id` aggregates and correlate with each other.

The threshold is a declared constant, so its sensitivity is measured here
rather than asserted in a comment.
"""

from __future__ import annotations

import numpy as np
import pytest

from afd.data.synthetic import make_synthetic, recovery_report

ROWS = 30_000


@pytest.fixture(scope="module")
def oracle():
    frame, spec, gt = make_synthetic(n_rows=ROWS, seed=0)
    return frame, spec, gt


def test_exact_expression_is_recovered_by_value(oracle):
    """The trivial case still works when matching by value."""
    frame, spec, gt = oracle
    r = recovery_report([gt[0].expr], gt, frame=frame, spec=spec)
    assert r["match_mode"] == "rank_correlation"
    assert r["n_found"] == 1
    assert r["matches"][0]["rho"] == pytest.approx(1.0, abs=1e-6)


def test_same_mechanism_different_expression_counts_as_found(oracle):
    """The defect this item exists for.

    `zscore_by(TransactionAmt, card_id)` is not the planted
    `ratio_to_mean_by(TransactionAmt, card_id)` as a string, and it is the same
    discovery: both say "this charge is unusual for this card". String
    matching called it a miss.
    """
    frame, spec, gt = oracle
    alt = "zscore_by(TransactionAmt, card_id)"

    by_value = recovery_report([alt], gt, frame=frame, spec=spec)
    by_string = recovery_report([alt], gt)

    assert by_string["n_found"] == 0, "string matching should miss it"
    assert by_value["n_found"] == 1, "value matching should find it"
    assert "card_id" in by_value["matches"][0]["planted"]


def test_matching_is_one_to_one(oracle):
    """One accepted column may not claim two planted features.

    Feed the same column twice under two spellings. A greedy matcher pairs
    both copies with their best planted feature and reports two finds; the
    assignment must report one, because there is only one discovery here.
    """
    frame, spec, gt = oracle
    same_twice = [
        "ratio_to_mean_by(TransactionAmt, card_id)",
        "mul(ratio_to_mean_by(TransactionAmt, card_id), 1)",
    ]
    r = recovery_report(same_twice, gt, frame=frame, spec=spec)
    planted_claimed = [m["planted"] for m in r["matches"]]
    assert len(planted_claimed) == len(set(planted_claimed)), r["matches"]
    assert r["n_found"] <= 1


def test_unrelated_feature_is_a_false_discovery(oracle):
    """A noise column must not match anything, at any sane threshold."""
    frame, spec, gt = oracle
    r = recovery_report(["log1p(noise_0)"], gt, frame=frame, spec=spec)
    assert r["n_found"] == 0
    assert r["false_discoveries"] == ["log1p(noise_0)"]


def test_negated_feature_still_counts(oracle):
    """Sign must not decide recovery.

    `sub(0, x)` ranks the rows in the exact reverse order of `x` and carries
    the same information; a tree model cannot tell them apart. Scoring it as a
    miss would be a measurement artefact, not a failed discovery.
    """
    frame, spec, gt = oracle
    planted = gt[0].expr
    r = recovery_report([f"sub(0, {planted})"], gt, frame=frame, spec=spec)
    assert r["n_found"] == 1
    assert r["matches"][0]["rho"] == pytest.approx(1.0, abs=1e-6)


def test_expression_that_does_not_compile_is_a_false_discovery(oracle):
    """A malformed accepted expression must surface, not vanish."""
    frame, spec, gt = oracle
    r = recovery_report(["not_an_op(card_id)"], gt, frame=frame, spec=spec)
    assert r["n_found"] == 0
    assert r["false_discoveries"] == ["not_an_op(card_id)"]


def test_no_frame_falls_back_and_says_so(oracle):
    """Old callers keep working, and the report states which mode ran."""
    _, _, gt = oracle
    r = recovery_report([gt[0].expr], gt)
    assert r["match_mode"] == "canonical_string"
    assert r["match_rho"] is None
    assert r["n_found"] == 1


@pytest.mark.parametrize("rho", [0.8, 0.9, 0.95])
def test_threshold_sensitivity_is_measured_not_assumed(oracle, rho):
    """Which conclusions depend on the threshold?

    The exact expression and pure noise must land the same way at every
    threshold in this range -- those are the two anchors. If they ever stop
    doing so, the constant is carrying the result and has to be defended as a
    tuned parameter rather than a declared one.
    """
    frame, spec, gt = oracle
    exact = recovery_report([gt[0].expr], gt, frame=frame, spec=spec, match_rho=rho)
    noise = recovery_report(["log1p(noise_0)"], gt, frame=frame, spec=spec, match_rho=rho)
    assert exact["n_found"] == 1
    assert noise["n_found"] == 0


def test_empty_input_is_not_a_crash(oracle):
    frame, spec, gt = oracle
    r = recovery_report([], gt, frame=frame, spec=spec)
    assert r["n_found"] == 0
    assert r["precision"] == 0.0
    assert r["recall"] == 0.0
    assert len(r["missed"]) == len(gt)
