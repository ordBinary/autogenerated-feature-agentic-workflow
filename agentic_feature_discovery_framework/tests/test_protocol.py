"""Tests for the splitting policy.

These are structural assertions on index arrays -- no model is fitted here. If
the protocol is wrong every downstream number is wrong in a way that looks
plausible, so the checks are deliberately pedantic about boundaries.
"""

from __future__ import annotations

import numpy as np
import pytest

from afd.contracts import ColumnSpec, DatasetSpec
from afd.evaluation.protocol import (
    HoldoutExhausted,
    RandomProtocol,
    TemporalProtocol,
    protocol_for,
)

DAY = 86_400


def make_time(n: int = 6000, days: float = 120.0) -> np.ndarray:
    """Evenly spaced timestamps over `days`, ascending."""
    return np.linspace(0.0, days * DAY, n)


def make_y(n: int = 6000, rate: float = 0.05, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (rng.random(n) < rate).astype(np.int8)


# ---------------------------------------------------------------------------
# TemporalProtocol
# ---------------------------------------------------------------------------


def test_temporal_folds_are_forward_chaining_and_purged():
    t = make_time()
    p = TemporalProtocol(n_folds=4, purge_seconds=DAY, holdout_frac=0.2)
    folds = p.make_folds(time=t, y=make_y())

    assert len(folds) == 4
    prev_val_start = -np.inf
    prev_train_size = -1
    for f in folds:
        tr_t, va_t = t[f.train_idx], t[f.val_idx]
        # Train strictly precedes validation, with the full purge gap.
        assert tr_t.max() < va_t.min()
        assert va_t.min() - tr_t.max() >= p.purge_seconds
        # The gap is actually being applied, not just implied by spacing.
        assert tr_t.max() < f.meta["val_start"] - p.purge_seconds + 1e-9
        # Forward chaining: each fold validates later and trains on more.
        assert f.meta["val_start"] > prev_val_start
        assert f.n_train > prev_train_size
        prev_val_start = f.meta["val_start"]
        prev_train_size = f.n_train
        assert np.intersect1d(f.train_idx, f.val_idx).size == 0


def test_temporal_validation_blocks_are_disjoint_and_cover_dev_period():
    t = make_time()
    p = TemporalProtocol(n_folds=3, purge_seconds=DAY, holdout_frac=0.2)
    folds = p.make_folds(time=t, y=make_y())

    all_val = np.concatenate([f.val_idx for f in folds])
    assert all_val.size == np.unique(all_val).size, "validation blocks overlap"

    holdout = p.peek_holdout(time=t, y=make_y())
    # No validation row may fall inside the holdout period.
    assert np.intersect1d(all_val, holdout.val_idx).size == 0
    # Holdout is roughly the requested tail fraction.
    assert 0.15 < holdout.n_val / t.size < 0.25


def test_temporal_holdout_is_purged_from_its_own_training_period():
    t = make_time()
    p = TemporalProtocol(n_folds=3, purge_seconds=3 * DAY, holdout_frac=0.2)
    h = p.peek_holdout(time=t, y=make_y())
    assert t[h.val_idx].min() - t[h.train_idx].max() >= 3 * DAY


def test_temporal_is_deterministic():
    t = make_time()
    y = make_y()
    a = TemporalProtocol(n_folds=3, seed=42).make_folds(time=t, y=y)
    b = TemporalProtocol(n_folds=3, seed=42).make_folds(time=t, y=y)
    for fa, fb in zip(a, b):
        assert np.array_equal(fa.train_idx, fb.train_idx)
        assert np.array_equal(fa.val_idx, fb.val_idx)


def test_temporal_respects_unsorted_input_by_value_not_position():
    """Folds are defined by timestamp, not row position.

    The harness sorts before calling, but the protocol must not silently
    assume it -- an out-of-order frame should still produce time-clean folds.
    """
    rng = np.random.default_rng(0)
    t = make_time(3000)
    shuffled = t[rng.permutation(t.size)]
    p = TemporalProtocol(n_folds=2, purge_seconds=DAY)
    for f in p.make_folds(time=shuffled, y=make_y(3000)):
        assert shuffled[f.train_idx].max() < shuffled[f.val_idx].min()


def test_temporal_rejects_impossible_purge():
    t = make_time(2000, days=5.0)
    p = TemporalProtocol(n_folds=3, purge_seconds=60 * DAY)
    with pytest.raises(ValueError, match="training rows"):
        p.make_folds(time=t, y=make_y(2000))


def test_temporal_requires_time():
    with pytest.raises(ValueError, match="requires a time array"):
        TemporalProtocol().make_folds(time=None, y=make_y())


# ---------------------------------------------------------------------------
# Holdout guard -- acceptance test 4
# ---------------------------------------------------------------------------


def test_holdout_can_only_be_taken_once():
    t, y = make_time(), make_y()
    p = TemporalProtocol(n_folds=2)
    first = p.take_holdout(time=t, y=y)
    assert first.n_val > 0
    assert p.holdout_uses == 1
    with pytest.raises(HoldoutExhausted):
        p.take_holdout(time=t, y=y)
    assert p.holdout_uses == 1


def test_peek_does_not_consume_the_holdout():
    t, y = make_time(), make_y()
    p = TemporalProtocol(n_folds=2)
    p.peek_holdout(time=t, y=y)
    p.peek_holdout(time=t, y=y)
    assert p.holdout_uses == 0
    p.take_holdout(time=t, y=y)  # still available
    assert p.holdout_uses == 1


def test_random_protocol_holdout_guard_too():
    y = make_y()
    p = RandomProtocol(n_folds=3)
    p.take_holdout(y=y)
    with pytest.raises(HoldoutExhausted):
        p.take_holdout(y=y)


# ---------------------------------------------------------------------------
# RandomProtocol
# ---------------------------------------------------------------------------


def test_random_protocol_is_stratified_and_disjoint():
    y = make_y(6000, rate=0.05, seed=3)
    p = RandomProtocol(n_folds=4, holdout_frac=0.2, seed=11)
    folds = p.make_folds(y=y)
    holdout = p.peek_holdout(y=y)

    assert len(folds) == 4
    all_val = np.concatenate([f.val_idx for f in folds])
    assert all_val.size == np.unique(all_val).size
    assert np.intersect1d(all_val, holdout.val_idx).size == 0

    overall = y.mean()
    for f in folds:
        assert abs(y[f.val_idx].mean() - overall) < 0.02
        assert np.intersect1d(f.train_idx, f.val_idx).size == 0
    assert abs(y[holdout.val_idx].mean() - overall) < 0.02


def test_random_protocol_is_deterministic():
    y = make_y(4000, seed=5)
    a = RandomProtocol(n_folds=3, seed=7).make_folds(y=y)
    b = RandomProtocol(n_folds=3, seed=7).make_folds(y=y)
    for fa, fb in zip(a, b):
        assert np.array_equal(fa.val_idx, fb.val_idx)
    c = RandomProtocol(n_folds=3, seed=8).make_folds(y=y)
    assert not np.array_equal(a[0].val_idx, c[0].val_idx)


# ---------------------------------------------------------------------------
# describe() / dispatch
# ---------------------------------------------------------------------------


def test_describe_carries_the_config_for_the_manifest():
    d = TemporalProtocol(n_folds=5, purge_seconds=2 * DAY, seed=3).describe()
    assert d["protocol"] == "TemporalProtocol"
    assert d["n_folds"] == 5
    assert d["purge_seconds"] == 2 * DAY
    assert d["holdout_uses"] == 0
    assert set(RandomProtocol().describe()) >= {
        "protocol",
        "n_folds",
        "holdout_frac",
        "seed",
        "holdout_uses",
    }


def test_protocol_for_dispatches_on_time_col():
    cols = [ColumnSpec("a", "numeric"), ColumnSpec("t", "numeric", role="time")]
    temporal = DatasetSpec(name="d", target="y", columns=cols, time_col="t")
    flat = DatasetSpec(name="d", target="y", columns=cols)
    assert isinstance(protocol_for(temporal, n_folds=3), TemporalProtocol)
    assert isinstance(protocol_for(flat, n_folds=3), RandomProtocol)
