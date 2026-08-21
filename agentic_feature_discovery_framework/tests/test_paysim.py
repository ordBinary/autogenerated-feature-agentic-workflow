"""PaySim loader: schema mapping and the temporal contract, on a tiny fixture.

No dependency on the 471 MB download -- these write a handful of PaySim-shaped
rows to a temp CSV and exercise the real `load_paysim` transformations.
"""

from __future__ import annotations

import polars as pl
import pytest

from afd.data.paysim import PAYSIM_CORE, TARGET, TIME_COL, load_paysim

RAW = (
    "step,type,amount,nameOrig,oldbalanceOrg,newbalanceOrig,nameDest,"
    "oldbalanceDest,newbalanceDest,isFraud,isFlaggedFraud\n"
    # deliberately NOT in time order, to prove the loader sorts:
    "5,TRANSFER,1000.0,C1,1000.0,0.0,C9,0.0,1000.0,1,0\n"
    "1,PAYMENT,50.0,C2,200.0,150.0,M7,0.0,0.0,0,0\n"
    "3,CASH_OUT,800.0,C1,800.0,0.0,C9,500.0,1300.0,1,0\n"
    "1,CASH_IN,20.0,C3,10.0,30.0,C4,90.0,70.0,0,0\n"
)


@pytest.fixture
def paysim_dir(tmp_path):
    (tmp_path / "paysim.csv").write_text(RAW)
    return tmp_path


def _load(paysim_dir, **kw):
    return load_paysim(path=paysim_dir, cache_dir=paysim_dir / "proc", **kw)


def test_roles_and_dtypes(paysim_dir):
    frame, spec = _load(paysim_dir)
    assert spec.target == TARGET
    assert spec.time_col == TIME_COL
    cats = set(spec.categorical())
    assert {"type", "nameOrig", "nameDest"} <= cats
    nums = set(spec.numeric())
    assert {"amount", "oldbalanceOrg", "newbalanceOrig",
            "oldbalanceDest", "newbalanceDest"} <= nums


def test_isflaggedfraud_is_dropped(paysim_dir):
    """It is a prior rule's output, not a raw input -- dropping it is invariant
    against the loop reciting a hand-rule."""
    frame, _ = _load(paysim_dir)
    assert "isFlaggedFraud" not in frame.columns


def test_time_is_step_times_3600(paysim_dir):
    frame, _ = _load(paysim_dir)
    got = frame.select([pl.col("step"), pl.col(TIME_COL)]).unique().sort("step")
    for row in got.iter_rows(named=True):
        assert row[TIME_COL] == row["step"] * 3600


def test_frame_is_sorted_ascending_by_time(paysim_dir):
    """Invariant 3: temporal DSL ops require it and the leakage checker asserts it."""
    frame, _ = _load(paysim_dir)
    t = frame[TIME_COL].to_list()
    assert t == sorted(t)


def test_primary_key_added_and_unique(paysim_dir):
    frame, spec = _load(paysim_dir)
    assert "txn_id" in frame.columns
    assert frame["txn_id"].n_unique() == frame.height


def test_temporal_op_compiles_on_paysim(paysim_dir):
    """A causal velocity feature over a destination key must build and be causal."""
    from afd.dsl import compile_expr, is_causal

    frame, spec = _load(paysim_dir)
    expr = "cum_count_by(nameDest)"
    assert is_causal(expr)
    v = frame.select(compile_expr(expr, set(frame.columns),
                                  time_col=spec.time_col).alias("v"))["v"]
    assert v.len() == frame.height


def test_balance_error_feature_builds(paysim_dir):
    """The known PaySim signal: oldbalanceOrg - amount vs newbalanceOrig."""
    from afd.dsl import compile_expr

    frame, spec = _load(paysim_dir)
    v = frame.select(compile_expr(
        "sub(sub(oldbalanceOrg, amount), newbalanceOrig)",
        set(frame.columns), time_col=spec.time_col).alias("v"))["v"]
    assert v.len() == frame.height


def test_paysim_core_columns_present(paysim_dir):
    frame, _ = _load(paysim_dir)
    for c in PAYSIM_CORE:
        assert c in frame.columns


def test_nobalance_base_drops_balances_but_frame_keeps_them(paysim_dir):
    """The PaySim discovery study's whole mechanism (experiments/
    paysim_discovery_prereg.md): the base is [step, type, amount] with the four
    balance columns REMOVED FROM THE BASE, but the balance columns stay in the
    frame so the DSL can build the balance-error feature the loop must discover.
    Pins both halves so neither can drift.
    """
    balances = ["oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"]
    # The base preset the CLI builds from PAYSIM_CORE[:3] (afd/cli.py,
    # --base-cols paysim-core-nobalance). Assert its content by construction.
    nobalance_base = PAYSIM_CORE[:3]
    assert nobalance_base == ["step", "type", "amount"]
    # Half 1: the base excludes every balance column.
    for c in balances:
        assert c not in nobalance_base
    # Half 2: the balance columns are still in the loaded frame, available to
    # the DSL -- without this the study tests nothing.
    frame, _ = _load(paysim_dir)
    for c in balances:
        assert c in frame.columns


def test_sample_rows_is_time_contiguous_prefix(paysim_dir):
    frame, spec = _load(paysim_dir, sample_rows=2)
    assert frame.height == 2
    # the two earliest-time rows are both step 1 (t=3600)
    assert set(frame[TIME_COL].to_list()) == {3600}
    assert "fraud_rate=" in spec.notes
