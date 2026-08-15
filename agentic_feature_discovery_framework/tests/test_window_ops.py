"""Bounded-lookback ops: the window must never contain the row it describes.

A rolling window is the easiest place in this language to put a leak back. An
inclusive or centred window reads as correct, compiles, produces sensible
numbers, and quietly lets a feature see its own row. These tests exist to make
that failure loud.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from afd.agents.planner import TemplatePlanner
from afd.contracts import RunState
from afd.data.synthetic import make_synthetic
from afd.dsl import OPS, WINDOW_OPS, compile_expr, is_causal

TIME = "TransactionDT"


@pytest.fixture(scope="module")
def frame():
    f, spec, _ = make_synthetic(n_rows=6000, seed=3)
    return f, spec


def _eval(frame: pl.DataFrame, expr: str) -> pl.Series:
    return frame.select(
        compile_expr(expr, set(frame.columns), time_col=TIME).alias("v")
    )["v"]


def test_all_window_ops_registered_and_causal():
    assert WINDOW_OPS <= set(OPS)
    for name in WINDOW_OPS:
        op = OPS[name]
        assert op.causal, f"{name} must be causal"
        assert op.temporal, f"{name} must declare itself temporal"
        assert op.arg_kinds[-1] == "const", f"{name} needs a window size"


@pytest.mark.parametrize("name", sorted(WINDOW_OPS))
def test_first_row_of_each_key_is_null(frame, name):
    """Invariant 8. There is no earlier row, so there is no statistic."""
    f, _ = frame
    arg = TIME if name == "wspan_by" else "TransactionAmt"
    v = _eval(f, f"{name}({arg}, card_id, 10)")
    first = f.with_columns(v.alias("v")).group_by("card_id").first()
    assert first["v"].null_count() == first.height


def test_windowed_sd_needs_two_observations(frame):
    """`min_samples=2`, matching `_cvar`'s `n < 2` guard on the expanding form.

    Row 1 of a key has exactly one earlier value. A one-sample sd is either
    null or 0.0 depending on the polars version, and 0.0 would assert "this
    card has never varied" from a single observation -- a real-looking value
    derived from nothing. The first row is null for every window op; only this
    one must also be null on the second.
    """
    f, _ = frame
    v = _eval(f, "wstd_by(TransactionAmt, card_id, 10)")
    g = f.with_columns(v.alias("v"), pl.int_range(pl.len()).over("card_id").alias("i"))
    for i in (0, 1):
        s = g.filter(pl.col("i") == i)["v"]
        assert s.null_count() == len(s), f"row {i} of each key must be null"
    assert g.filter(pl.col("i") == 2)["v"].null_count() == 0


def test_window_max_excludes_the_current_row(frame):
    """The leak test with teeth.

    If the window included the current row, `wmax_by >= TransactionAmt` would
    hold everywhere. It must fail on a good share of rows -- those where this
    charge is the key's largest so far.
    """
    f, _ = frame
    v = _eval(f, "wmax_by(TransactionAmt, card_id, 25)")
    g = f.with_columns(v.alias("w")).filter(pl.col("w").is_not_null())
    below = (g["w"] < g["TransactionAmt"]).sum()
    assert below > 0.02 * g.height


def test_window_is_bounded_and_differs_from_the_expanding_form(frame):
    """A k-row window is not a cheap alias for cmean_by, or it buys nothing."""
    f, _ = frame
    w = _eval(f, "wmean_by(TransactionAmt, card_id, 3)").to_numpy().astype(float)
    c = _eval(f, "cmean_by(TransactionAmt, card_id)").to_numpy().astype(float)
    both = ~np.isnan(w) & ~np.isnan(c)
    assert both.sum() > 100
    assert not np.allclose(w[both], c[both])
    assert abs(np.corrcoef(w[both], c[both])[0, 1]) < 0.99


def test_span_is_non_negative(frame):
    """Time runs forward, so the span back to an earlier event cannot be < 0."""
    f, _ = frame
    v = _eval(f, "wspan_by(TransactionDT, card_id, 5)").drop_nulls()
    assert (v < 0).sum() == 0


def test_const_arg_reaches_the_builder_as_a_number(frame):
    """Regression: window size arrived as `pl.lit(...)` and polars rejected it."""
    f, _ = frame
    assert _eval(f, "wmean_by(TransactionAmt, card_id, 5)").null_count() > 0
    # the pre-existing CONST ops must still work through the same path
    assert _eval(f, "round_to(TransactionAmt, 10)").null_count() == 0
    assert _eval(f, "fillna(C1, -1)").null_count() == 0


def test_window_size_changes_the_result(frame):
    f, _ = frame
    a = _eval(f, "wmean_by(TransactionAmt, card_id, 3)").to_numpy().astype(float)
    b = _eval(f, "wmean_by(TransactionAmt, card_id, 25)").to_numpy().astype(float)
    both = ~np.isnan(a) & ~np.isnan(b)
    assert not np.allclose(a[both], b[both])


def test_causal_filter_keeps_them(frame):
    for name in WINDOW_OPS:
        arg = TIME if name == "wspan_by" else "TransactionAmt"
        assert is_causal(f"{name}({arg}, card_id, 5)")


def test_exclude_ops_removes_them_from_sampling(frame):
    """The control-arm switch. Without it the two arms would differ by an edit."""
    _, spec = frame
    p = TemplatePlanner(seed=1, exclude_ops=WINDOW_OPS)
    exprs = [c.expr for c in p.propose(spec, RunState(), n=200)]
    assert exprs
    assert not any(name in e for e in exprs for name in WINDOW_OPS)


def test_they_are_sampled_when_not_excluded(frame):
    _, spec = frame
    p = TemplatePlanner(seed=1)
    exprs = [c.expr for c in p.propose(spec, RunState(), n=300)]
    assert any(name in e for e in exprs for name in WINDOW_OPS)


def test_window_signal_is_off_by_default():
    """Every oracle number measured before this term existed must still hold."""
    a, _, gt_a = make_synthetic(n_rows=3000, seed=5)
    b, _, gt_b = make_synthetic(n_rows=3000, seed=5, window_weight=0.0)
    assert a["isFraud"].to_list() == b["isFraud"].to_list()
    assert len(gt_a) == len(gt_b) == 4
    assert all("wspan" not in g.expr for g in gt_a)


def test_window_signal_appears_when_asked_for():
    _, _, gt = make_synthetic(n_rows=3000, seed=5, window_weight=0.7)
    assert len(gt) == 5
    assert gt[-1].expr == "wspan_by(TransactionDT, card_id, 5)"
    assert gt[-1].effect_size < 0
