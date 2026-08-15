"""qbin: quantile binning turns a continuous column into a group key.

DESIGN.md item 9's untouched half. The op is domain-free (a primitive, not a
fraud hint) and WITHHELD from the default op set, so these gates check three
things: it bins correctly, it composes as a key, and it stays out of a default
run until a measured decision adopts it.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from afd.agents.planner import TemplatePlanner
from afd.contracts import RunState
from afd.data.synthetic import make_synthetic
from afd.dsl import BINNING_OPS, OPS, WITHHELD_OPS, compile_expr, is_causal

TIME = "TransactionDT"
NULL_LABEL = "\x00"


@pytest.fixture(scope="module")
def frame():
    return make_synthetic(n_rows=6000, seed=3)


def _eval(frame: pl.DataFrame, expr: str) -> pl.Series:
    return frame.select(
        compile_expr(expr, set(frame.columns), time_col=TIME).alias("v")
    )["v"]


def test_qbin_registered_withheld_and_noncausal():
    assert "qbin" in OPS
    assert BINNING_OPS <= WITHHELD_OPS          # withheld like the window family
    op = OPS["qbin"]
    assert op.returns == "categorical"          # it is a KEY, not a number
    assert op.arg_kinds == ("numeric", "const")
    assert not op.causal                        # whole-column quantiles look ahead


@pytest.mark.parametrize("k", [4, 10])
def test_qbin_makes_exactly_k_bands(frame, k):
    f, _, _ = frame
    v = _eval(f, f"qbin(TransactionAmt, {k})")
    bands = v.filter(v != NULL_LABEL).unique()
    assert bands.len() == k


@pytest.mark.parametrize("k", [4, 10])
def test_qbin_bands_are_balanced(frame, k):
    """Quantile, not equal-width: each band holds ~1/k of the non-null rows."""
    f, _, _ = frame
    v = _eval(f, f"qbin(TransactionAmt, {k})")
    counts = (
        v.filter(v != NULL_LABEL).value_counts()["count"].to_numpy()
    )
    expected = v.filter(v != NULL_LABEL).len() / k
    # within 5% of an even split -- rank binning is exact up to integer division
    assert np.max(np.abs(counts - expected)) < 0.05 * expected


def test_qbin_gives_nulls_their_own_label(frame):
    """A null must not silently join band 0, exactly as combine() sentinels it."""
    f, spec, _ = frame
    # C-columns have no nulls; build a column that does via a null-making op path
    df = f.with_columns(
        pl.when(pl.col("TransactionAmt") > pl.col("TransactionAmt").median())
        .then(pl.col("TransactionAmt"))
        .otherwise(None)
        .alias("sparse")
    )
    v = df.select(
        compile_expr("qbin(sparse, 4)", set(df.columns), time_col=TIME).alias("v")
    )["v"]
    assert (v == NULL_LABEL).sum() == df["sparse"].null_count() > 0


def test_qbin_composes_as_a_group_key(frame):
    """The point of the op: aggregate over a band."""
    f, _, _ = frame
    v = _eval(f, "count_by(qbin(TransactionAmt, 4))")
    assert v.len() == f.height
    assert v.min() > 0


def test_qbin_is_not_causal_and_is_filtered_by_causal_only(frame):
    assert not is_causal("qbin(TransactionAmt, 4)")
    f, spec, _ = frame
    p = TemplatePlanner(seed=1, causal_only=True)   # qbin must never appear
    exprs = " ".join(c.expr for c in p.propose(spec, RunState(), n=60))
    assert "qbin" not in exprs


def test_qbin_withheld_from_default_but_reachable_when_allowed(frame):
    """Withheld: excluding WITHHELD_OPS removes it; without the exclusion the
    default (non-causal) sampler can reach it."""
    f, spec, _ = frame
    withheld = TemplatePlanner(seed=2, exclude_ops=WITHHELD_OPS)
    out = " ".join(c.expr for c in withheld.propose(spec, RunState(), n=80))
    assert "qbin" not in out

    allowed = TemplatePlanner(seed=2)               # nothing withheld
    seen = any("qbin" in c.expr
               for s in range(6)
               for c in TemplatePlanner(seed=s).propose(spec, RunState(), n=80))
    assert seen, "default sampler should be able to reach qbin when not excluded"
