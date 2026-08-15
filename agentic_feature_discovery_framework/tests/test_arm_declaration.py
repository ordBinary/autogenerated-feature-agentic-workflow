"""The holdout guard for multi-arm comparisons (DESIGN.md item 11).

`take_holdout` already stops a second look. It does not stop the failure a
baseline comparison actually invites: score afd, read the number, then decide
to add OpenFE, giving the new arm a fresh protocol object. Every individual
rule is kept and the comparison is still selected, because the arm set was
chosen with a result in hand.
"""

from __future__ import annotations

import numpy as np
import pytest

from afd.evaluation.protocol import (
    ArmSetMismatch,
    HoldoutExhausted,
    TemporalProtocol,
)

ARMS = ("afd_causal", "base", "openfe")


def _proto():
    return TemporalProtocol(n_folds=3, seed=0)


def _time(n=5000):
    return np.linspace(0, 86_400 * 100, n), (np.arange(n) % 29 == 0).astype(np.int8)


def test_declaring_arms_consumes_the_single_use():
    p, (t, y) = _proto(), _time()
    p.take_holdout_for(ARMS, t, y)
    assert p.holdout_uses == 1
    assert p.declared_arms == tuple(sorted(ARMS))
    with pytest.raises(HoldoutExhausted):
        p.take_holdout(t, y)
    with pytest.raises(HoldoutExhausted):
        p.take_holdout_for(("a", "b"), t, y)


def test_confirm_accepts_the_declared_set_in_any_order():
    p, (t, y) = _proto(), _time()
    p.take_holdout_for(ARMS, t, y)
    p.confirm_arms(list(reversed(ARMS)))  # must not raise


def test_adding_an_arm_after_the_fact_raises():
    """The failure this exists for."""
    p, (t, y) = _proto(), _time()
    p.take_holdout_for(("afd_causal", "base"), t, y)
    with pytest.raises(ArmSetMismatch, match="declared"):
        p.confirm_arms(("afd_causal", "base", "openfe"))


def test_dropping_a_losing_arm_raises():
    """Silently omitting an arm that did badly is the same offence."""
    p, (t, y) = _proto(), _time()
    p.take_holdout_for(ARMS, t, y)
    with pytest.raises(ArmSetMismatch):
        p.confirm_arms(("afd_causal", "base"))


def test_confirm_without_declaring_raises():
    p = _proto()
    with pytest.raises(ArmSetMismatch, match="no arms were declared"):
        p.confirm_arms(("a", "b"))


def test_a_comparison_needs_at_least_two_arms():
    p, (t, y) = _proto(), _time()
    with pytest.raises(ValueError, match="at least two"):
        p.take_holdout_for(("afd_causal",), t, y)
    assert p.holdout_uses == 0, "a rejected declaration must not burn the holdout"


def test_ordinary_single_arm_runs_are_untouched():
    """Every CLI run takes this path; it must not need to declare anything."""
    p, (t, y) = _proto(), _time()
    p.take_holdout(t, y)
    assert p.declared_arms is None
