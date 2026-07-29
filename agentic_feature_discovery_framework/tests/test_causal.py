"""Tests for the causal grouped operations.

These ops are the deployable forms: their value for a row depends only on
earlier rows of the same key. That property is easy to state and easy to break
-- an off-by-one in a shift, or a `cum_sum` that includes the current row, and
the op silently becomes non-causal while still producing plausible numbers and
a better AUC. The tests below pin the exact expected values rather than
checking shapes, because a shape check would pass on a leaking implementation.
"""

from __future__ import annotations

import math

import polars as pl
import pytest

from afd.dsl import CAUSAL_OPS, NON_CAUSAL_OPS, OPS, compile_expr, is_causal

COLS = {"t", "x", "g"}


@pytest.fixture
def frame() -> pl.DataFrame:
    # Two groups, ascending time, values chosen so every expected statistic
    # is exact in binary floating point.
    return pl.DataFrame(
        {
            "t": [1, 2, 3, 4, 5, 6],
            "x": [10.0, 20.0, 30.0, 100.0, 200.0, 300.0],
            "g": ["a", "a", "a", "b", "b", "b"],
        }
    )


def run(frame: pl.DataFrame, expr: str) -> list:
    return frame.select(compile_expr(expr, COLS, "t").alias("f"))["f"].to_list()


def test_first_row_of_each_group_is_null(frame):
    """No earlier row exists, so there is nothing to aggregate.

    Filling this with a group statistic would reintroduce exactly the leak
    these ops remove, so null is the only correct answer.
    """
    for expr in (
        "cmean_by(x, g)",
        "cstd_by(x, g)",
        "cmax_by(x, g)",
        "cmin_by(x, g)",
        "cratio_to_mean_by(x, g)",
        "czscore_by(x, g)",
    ):
        got = run(frame, expr)
        assert got[0] is None, f"{expr} leaked a value into the first row"
        assert got[3] is None, f"{expr} leaked a value into the first row of group b"


def test_cmean_by_uses_only_earlier_rows(frame):
    # group a: [-, 10, mean(10,20)=15]; group b: [-, 100, mean(100,200)=150]
    assert run(frame, "cmean_by(x, g)") == [None, 10.0, 15.0, None, 100.0, 150.0]


def test_cmax_and_cmin_exclude_the_current_row(frame):
    # If the current row were included, cmax of row 3 would be 30, not 20.
    assert run(frame, "cmax_by(x, g)") == [None, 10.0, 20.0, None, 100.0, 200.0]
    assert run(frame, "cmin_by(x, g)") == [None, 10.0, 10.0, None, 100.0, 100.0]


def test_cstd_by_is_null_until_two_earlier_rows_exist(frame):
    got = run(frame, "cstd_by(x, g)")
    assert got[0] is None and got[1] is None  # 0 then 1 earlier row
    assert math.isclose(got[2], math.sqrt(50.0), rel_tol=1e-9)  # std of [10, 20]
    assert math.isclose(got[5], math.sqrt(5000.0), rel_tol=1e-9)  # std of [100, 200]


def test_cratio_and_czscore_compose_correctly(frame):
    ratio = run(frame, "cratio_to_mean_by(x, g)")
    assert ratio[1] == pytest.approx(20.0 / 10.0)
    assert ratio[2] == pytest.approx(30.0 / 15.0)

    z = run(frame, "czscore_by(x, g)")
    assert z[2] == pytest.approx((30.0 - 15.0) / math.sqrt(50.0))


def test_variance_never_returns_negative_from_cancellation():
    """The sum-of-squares form can produce a tiny negative variance.

    With large, nearly-equal values the two terms nearly cancel. Without the
    clamp, sqrt() of that yields NaN, which propagates silently into the model
    instead of failing loudly.
    """
    big = pl.DataFrame(
        {
            "t": list(range(6)),
            "x": [1e9, 1e9, 1e9, 1e9 + 1, 1e9, 1e9],
            "g": ["a"] * 6,
        }
    )
    got = big.select(compile_expr("cstd_by(x, g)", COLS, "t").alias("f"))["f"]
    for v in got.to_list():
        assert v is None or (v >= 0 and not math.isnan(v))


def test_registry_flags_agree_with_op_names():
    """Every `c*_by` op is causal; every plain `*_by` aggregate is not."""
    assert "cmean_by" in CAUSAL_OPS and "mean_by" in NON_CAUSAL_OPS
    assert "cum_count_by" in CAUSAL_OPS and "count_by" in NON_CAUSAL_OPS
    # The two sets must partition the registry.
    assert CAUSAL_OPS | NON_CAUSAL_OPS == set(OPS)
    assert not (CAUSAL_OPS & NON_CAUSAL_OPS)


def test_is_causal_detects_nesting():
    assert is_causal("cmean_by(x, g)")
    assert is_causal("log1p(cmean_by(x, g))")
    assert not is_causal("mean_by(x, g)")
    # A single non-causal op anywhere in the tree contaminates the whole thing.
    assert not is_causal("div(cmean_by(x, g), mean_by(x, g))")


def test_causal_planner_never_emits_a_non_causal_op():
    """The `--ops causal` guarantee, checked at the planner rather than by hand."""
    from afd.agents.planner import TemplatePlanner
    from afd.contracts import ColumnSpec, DatasetSpec, RunState

    spec = DatasetSpec(
        "t",
        "y",
        [
            ColumnSpec("y", "numeric", role="target"),
            ColumnSpec("t", "numeric", role="time"),
            ColumnSpec("amt", "numeric"),
            ColumnSpec("n1", "numeric"),
            ColumnSpec("card", "categorical"),
            ColumnSpec("addr", "categorical"),
        ],
        time_col="t",
    )
    planner = TemplatePlanner(seed=11, causal_only=True)
    cands = planner.propose(spec, RunState(), n=150)
    assert len(cands) > 50, "sampler stalled; the causal subset is too small to test"
    offenders = [c.expr for c in cands if not is_causal(c.expr)]
    assert not offenders, f"causal_only planner emitted: {offenders[:5]}"
