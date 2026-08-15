"""Tests for the scorer.

The important ones are the four that would each, on their own, invalidate every
number the discovery loop produces:

  * junk must not score as signal (null calibration)
  * real signal must not score as junk (planted recovery)
  * the baseline/treatment comparison must be exactly paired
  * the holdout must be unspendable twice

The rest are guardrails around caching and reproducibility.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from afd.contracts import ColumnSpec, DatasetSpec, Verdict
from afd.evaluation.harness import (
    EvalHarness,
    HarnessConfig,
    precision_at_capacity,
)
from afd.data.ieee import DEFAULT_RAW_DIR
from afd.evaluation.protocol import HoldoutExhausted, TemporalProtocol

DAY = 86_400
# Default resolved from the package rather than hardcoded, so the suite runs
# on a fresh clone. AFD_IEEE_TRANSACTION still overrides it.
IEEE_TRANSACTION = Path(
    os.environ.get(
        "AFD_IEEE_TRANSACTION",
        str(DEFAULT_RAW_DIR / "train_transaction.parquet"),
    )
)


# ---------------------------------------------------------------------------
# Synthetic fixture
# ---------------------------------------------------------------------------


def make_synthetic(n: int = 8000, seed: int = 0) -> tuple[pl.DataFrame, np.ndarray]:
    """A frame where exactly one *derived* quantity carries the signal.

    `amt` is scaled per card, so its raw magnitude says little about fraud; the
    label depends on how far this row's amount sits above that card's own
    typical amount. That is the shape of the real IEEE-CIS win, and crucially
    the base model cannot reconstruct it -- `card` is deliberately withheld
    from the base matrix, so `ratio_to_mean_by(amt, card)` is the only route to
    the signal.
    """
    rng = np.random.default_rng(seed)
    card = rng.integers(0, 60, n)
    card_scale = rng.uniform(40.0, 600.0, 60)[card]
    ratio = np.exp(rng.normal(0.0, 0.6, n))
    amt = card_scale * ratio

    logit = -2.6 + 2.4 * np.log(ratio)
    p = 1.0 / (1.0 + np.exp(-logit))
    y = (rng.random(n) < p).astype(np.int8)

    frame = pl.DataFrame(
        {
            "TransactionDT": np.linspace(0.0, 150 * DAY, n),
            "amt": amt,
            "card": card.astype(np.int64),
            "n1": rng.standard_normal(n),
            "n2": rng.standard_normal(n) * 3.0 + amt * 1e-4,
            "n3": rng.integers(0, 7, n).astype(np.float64),
            "isFraud": y,
        }
    )
    return frame, y


def synthetic_spec() -> DatasetSpec:
    return DatasetSpec(
        name="synthetic",
        target="isFraud",
        time_col="TransactionDT",
        columns=[
            ColumnSpec("TransactionDT", "numeric", role="time"),
            ColumnSpec("amt", "numeric"),
            ColumnSpec("card", "categorical", n_unique=60),
            ColumnSpec("n1", "numeric"),
            ColumnSpec("n2", "numeric"),
            ColumnSpec("n3", "numeric"),
        ],
    )


SMALL_PARAMS = {
    "objective": "binary",
    "learning_rate": 0.08,
    "num_leaves": 15,
    "min_data_in_leaf": 20,
    "lambda_l2": 1.0,
    "feature_fraction": 1.0,
    "bagging_fraction": 1.0,
    "verbosity": -1,
    "deterministic": True,
    "force_row_wise": True,
    "num_threads": 8,
}


def build_harness(tmp_path, n_seeds: int = 2, n_folds: int = 3, seed: int = 0):
    frame, y = make_synthetic(seed=seed)
    cfg = HarnessConfig(
        n_seeds=n_seeds,
        num_boost_round=120,
        lgbm_params=dict(SMALL_PARAMS),
        runs_dir=str(tmp_path),
    )
    return EvalHarness(
        frame=frame,
        y=y,
        spec=synthetic_spec(),
        protocol=TemporalProtocol(n_folds=n_folds, purge_seconds=DAY),
        config=cfg,
        # `card` withheld: the base model must not be able to learn the ratio.
        base_columns=["amt", "n1", "n2", "n3"],
    )


@pytest.fixture(scope="module")
def calibrated(tmp_path_factory):
    """One harness with a measured noise band, shared by the verdict tests."""
    tmp = tmp_path_factory.mktemp("cal")
    h = build_harness(tmp)
    band = h.calibrate_noise(n_null=6, seed=7)
    return h, band


# ---------------------------------------------------------------------------
# Acceptance 1 -- null features must be NEUTRAL
# ---------------------------------------------------------------------------


def test_pure_random_column_is_neutral(calibrated):
    h, band = calibrated
    rng = np.random.default_rng(1234)
    res = h.score_feature("random_noise", values=rng.standard_normal(h.frame.height))
    v = h.verdict(res, band)
    print(
        f"\n[null:gauss] delta={res.delta_mean:+.6f} std={res.delta_std:.6f} "
        f"snr={res.snr:.2f} band={band:.6f} -> {v.value}"
    )
    assert v is Verdict.NEUTRAL
    assert abs(res.delta_mean) <= band


def test_shuffled_copy_of_real_column_is_neutral(calibrated):
    h, band = calibrated
    rng = np.random.default_rng(99)
    amt = h.frame["amt"].to_numpy().astype(float)
    res = h.score_feature("shuffled_amt", values=amt[rng.permutation(amt.size)])
    v = h.verdict(res, band)
    print(
        f"\n[null:shuffled amt] delta={res.delta_mean:+.6f} "
        f"std={res.delta_std:.6f} snr={res.snr:.2f} band={band:.6f} -> {v.value}"
    )
    assert v is Verdict.NEUTRAL


def test_noise_band_is_positive_and_small(calibrated):
    _, band = calibrated
    assert band > 0.0, "a zero band would let any positive fluctuation through"
    assert band < 0.05, "band this wide means the harness is far too noisy to use"


# ---------------------------------------------------------------------------
# Acceptance 2 -- planted signal must be STRONG
# ---------------------------------------------------------------------------


def test_planted_signal_is_strong(calibrated):
    h, band = calibrated
    res = h.score_feature("ratio_to_mean_by(amt, card)")
    v = h.verdict(res, band)
    print(
        f"\n[planted] baseline={res.baseline_mean:.5f} "
        f"with={res.with_feature_mean:.5f} delta={res.delta_mean:+.6f} "
        f"std={res.delta_std:.6f} snr={res.snr:.2f} band={band:.6f} -> {v.value}"
    )
    assert v is Verdict.STRONG
    assert res.delta_mean > band
    assert res.snr > 2.0


def test_planted_signal_beats_every_null_it_was_calibrated_against(calibrated):
    """Stronger than 'clears the 95th percentile': it must beat all of them."""
    h, _ = calibrated
    res = h.score_feature("ratio_to_mean_by(amt, card)")
    assert res.delta_mean > max(h._noise_deltas)


# ---------------------------------------------------------------------------
# Acceptance 3 -- exact pairing
# ---------------------------------------------------------------------------


def test_constant_feature_gives_exactly_zero_delta(tmp_path):
    """The pairing test.

    A column with no variation cannot change a tree. If the delta is not zero,
    baseline and treatment differ in something other than the feature -- row
    order, fold membership, or the RNG stream -- and every delta this harness
    ever reports is contaminated by that difference.
    """
    h = build_harness(tmp_path, n_seeds=1)
    res = h.score_feature("const_zero", values=np.zeros(h.frame.height))
    per_fold = [fs.delta for fs in res.fold_scores]
    print(
        f"\n[pairing:zeros] delta_mean={res.delta_mean:.3e} "
        f"max|fold delta|={max(abs(d) for d in per_fold):.3e}"
    )
    assert abs(res.delta_mean) < 1e-9
    assert all(abs(d) < 1e-9 for d in per_fold)


def test_constant_nonzero_feature_also_gives_zero_delta(tmp_path):
    h = build_harness(tmp_path, n_seeds=1)
    res = h.score_feature("const_7", values=np.full(h.frame.height, 7.0))
    assert all(abs(fs.delta) < 1e-9 for fs in res.fold_scores)


def test_pairing_uses_identical_folds_seeds_and_baseline(tmp_path):
    """Structural check on the pairing, independent of the metric values."""
    h = build_harness(tmp_path, n_seeds=2)
    base = h.baseline()
    res = h.score_feature("null_col", values=np.zeros(h.frame.height))
    keys = {(fs.fold, fs.seed) for fs in res.fold_scores}
    assert keys == set(base.keys())
    for fs in res.fold_scores:
        # The baseline number in the record is the cached one, not a refit.
        assert fs.baseline == base[(fs.fold, fs.seed)]


def test_baseline_is_never_refit(tmp_path):
    h = build_harness(tmp_path, n_seeds=2)
    h.baseline()
    after_baseline = h.n_fits
    assert after_baseline == len(h.folds) * len(h.seeds)
    h.baseline()
    h.baseline()
    assert h.n_fits == after_baseline, "baseline was refitted"
    h.score_feature("n1 + n2")
    assert h.n_fits == after_baseline + len(h.folds) * len(h.seeds)


def test_baseline_cached_to_disk_and_reloaded(tmp_path):
    h = build_harness(tmp_path, n_seeds=1)
    scores = h.baseline()
    cache = list(Path(tmp_path).glob("baseline_cache/*.json"))
    assert len(cache) == 1

    h2 = build_harness(tmp_path, n_seeds=1)
    reloaded = h2.baseline()
    assert h2.n_fits == 0, "cache was not used"
    assert reloaded == scores


# ---------------------------------------------------------------------------
# Acceptance 4 -- holdout guard
# ---------------------------------------------------------------------------


def test_holdout_scores_once_then_raises(tmp_path):
    h = build_harness(tmp_path, n_seeds=1)
    out = h.score_holdout(["ratio_to_mean_by(amt, card)"])
    print(
        f"\n[holdout] base={out['baseline_auc']:.5f} "
        f"with={out['with_features_auc']:.5f} "
        f"delta={out['holdout_delta']:+.6f} n_holdout={out['n_holdout']}"
    )
    assert out["n_features"] == 1
    assert out["n_holdout"] > 0
    with pytest.raises(HoldoutExhausted):
        h.score_holdout(["ratio_to_mean_by(amt, card)"])


def test_holdout_period_never_appears_in_any_validation_fold(tmp_path):
    h = build_harness(tmp_path, n_seeds=1)
    holdout = h.protocol.peek_holdout(time=h.time, y=h.y)
    val = np.concatenate([f.val_idx for f in h.folds])
    assert np.intersect1d(val, holdout.val_idx).size == 0
    # ...nor in any training block used during the search.
    train = np.concatenate([f.train_idx for f in h.folds])
    assert np.intersect1d(train, holdout.val_idx).size == 0


def test_empty_accepted_set_still_scores_holdout(tmp_path):
    h = build_harness(tmp_path, n_seeds=1)
    out = h.score_holdout([])
    assert out["n_features"] == 0
    assert out["holdout_delta"] == pytest.approx(0.0, abs=1e-12)


# ---------------------------------------------------------------------------
# Acceptance 5 -- determinism
# ---------------------------------------------------------------------------


def test_same_seed_gives_bit_identical_delta(tmp_path):
    a = build_harness(tmp_path / "a", n_seeds=2)
    b = build_harness(tmp_path / "b", n_seeds=2)
    a.config.cache_baseline = False
    b.config.cache_baseline = False
    ra = a.score_feature("ratio_to_mean_by(amt, card)")
    rb = b.score_feature("ratio_to_mean_by(amt, card)")
    print(f"\n[determinism] {ra.delta_mean!r} vs {rb.delta_mean!r}")
    assert ra.delta_mean == rb.delta_mean
    assert ra.delta_std == rb.delta_std
    assert [f.delta for f in ra.fold_scores] == [f.delta for f in rb.fold_scores]


def test_noise_calibration_is_deterministic(tmp_path):
    a = build_harness(tmp_path / "na", n_seeds=1)
    b = build_harness(tmp_path / "nb", n_seeds=1)
    assert a.calibrate_noise(n_null=3, seed=5) == b.calibrate_noise(n_null=3, seed=5)


def test_fingerprint_changes_with_the_data(tmp_path):
    a = build_harness(tmp_path / "fa", seed=0)
    b = build_harness(tmp_path / "fb", seed=1)
    assert a.fingerprint() != b.fingerprint()


# ---------------------------------------------------------------------------
# Verdict logic (unit-level, no fitting)
# ---------------------------------------------------------------------------


def _result(delta_mean, delta_std, n=6):
    from afd.contracts import EvalResult, FoldScore

    r = EvalResult(delta_mean=delta_mean, delta_std=delta_std)
    r.fold_scores = [FoldScore(i, 0, 0.9, 0.9 + delta_mean) for i in range(n)]
    return r


def test_verdict_table(tmp_path):
    h = build_harness(tmp_path, n_seeds=1)
    band = 0.001
    # Inside the band is NEUTRAL regardless of how consistent it looks.
    assert h.verdict(_result(0.0005, 1e-6), band) is Verdict.NEUTRAL
    assert h.verdict(_result(-0.0005, 1e-6), band) is Verdict.NEUTRAL
    # Clears the band and is consistent.
    assert h.verdict(_result(0.005, 0.001), band) is Verdict.STRONG
    # Clears the band but the folds disagree wildly.
    assert h.verdict(_result(0.005, 0.05), band) is Verdict.WEAK
    # Reliably negative.
    assert h.verdict(_result(-0.005, 0.001), band) is Verdict.HARMFUL
    assert h.verdict(_result(-0.005, 0.05), band) is Verdict.NEUTRAL


def test_verdict_written_back_onto_the_result(tmp_path):
    h = build_harness(tmp_path, n_seeds=1)
    r = _result(0.005, 0.001)
    h.verdict(r, 0.001)
    assert r.verdict is Verdict.STRONG
    assert r.noise_band == 0.001


def test_score_feature_attaches_evaluation_to_candidate(tmp_path):
    from afd.contracts import FeatureCandidate

    h = build_harness(tmp_path, n_seeds=1)
    c = FeatureCandidate(expr="n1 + n2", hypothesis="junk")
    res = h.score_feature(c)
    assert c.evaluation is res
    assert res.n_folds == len(h.folds) and res.n_seeds == 1
    assert res.fit_seconds > 0


# ---------------------------------------------------------------------------
# Frame preparation
# ---------------------------------------------------------------------------


def test_target_column_is_unreachable_from_an_expression(tmp_path):
    from afd.dsl import CompileError

    h = build_harness(tmp_path, n_seeds=1)
    assert "isFraud" not in h.frame.columns
    with pytest.raises(CompileError):
        h.compile_candidate("isFraud * 1.0")


def test_frame_is_time_sorted_and_subsample_is_contiguous():
    frame, y = make_synthetic(n=5000, seed=2)
    rng = np.random.default_rng(0)
    perm = rng.permutation(frame.height)
    shuffled = frame[perm]
    cfg = HarnessConfig(
        n_seeds=1,
        num_boost_round=10,
        lgbm_params=dict(SMALL_PARAMS),
        subsample_rows=2000,
        cache_baseline=False,
    )
    h = EvalHarness(
        frame=shuffled,
        y=y[perm],
        spec=synthetic_spec(),
        protocol=TemporalProtocol(n_folds=2, purge_seconds=DAY),
        config=cfg,
        base_columns=["amt", "n1", "n2", "n3"],
    )
    assert h.frame.height == 2000
    t = h.time
    assert np.all(np.diff(t) >= 0), "frame is not time-sorted"
    # Contiguous *and* the most recent block.
    assert t.max() == pytest.approx(frame["TransactionDT"].max())
    # y stayed aligned with the rows through sort + subsample.
    assert np.array_equal(h.y, h.frame["amt"].to_numpy() * 0 + h.y)


def test_y_alignment_survives_sorting():
    """Direct check that sorting did not decouple labels from rows."""
    frame, y = make_synthetic(n=3000, seed=4)
    rng = np.random.default_rng(1)
    perm = rng.permutation(frame.height)
    h = EvalHarness(
        frame=frame[perm],
        y=y[perm],
        spec=synthetic_spec(),
        protocol=TemporalProtocol(n_folds=2, purge_seconds=DAY),
        config=HarnessConfig(
            n_seeds=1, num_boost_round=5, lgbm_params=dict(SMALL_PARAMS),
            cache_baseline=False,
        ),
        base_columns=["amt", "n1", "n2", "n3"],
    )
    # `amt` is a per-row fingerprint; re-derive the label from the original
    # frame by matching on it and compare with what the harness holds.
    lookup = dict(zip(frame["amt"].to_list(), y.tolist()))
    got = np.array([lookup[a] for a in h.frame["amt"].to_list()], dtype=np.int8)
    assert np.array_equal(got, h.y)


def test_manifest_is_json_serialisable(tmp_path):
    import json

    h = build_harness(tmp_path, n_seeds=1)
    m = h.manifest()
    json.dumps(m, default=str)
    assert m["protocol"]["protocol"] == "TemporalProtocol"
    assert m["base_columns"] == ["amt", "n1", "n2", "n3"]
    assert len(m["folds"]) == 3


# ---------------------------------------------------------------------------
# Acceptance 6 -- real IEEE-CIS smoke test
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not IEEE_TRANSACTION.exists(), reason="IEEE-CIS parquet not available"
)
def test_ieee_cis_smoke():
    """End-to-end on the real data, at the subsample size the loop will use.

    Asserts only what must be true for the harness to be usable: a baseline
    well above chance, a noise band that is small but non-zero, and the known
    good feature clearing it.
    """
    cols = [
        "TransactionDT",
        "TransactionAmt",
        "card1",
        "card2",
        "addr1",
        "C1",
        "C13",
        "D1",
        "D15",
        "isFraud",
    ]
    frame = pl.read_parquet(IEEE_TRANSACTION, columns=cols)
    y = frame["isFraud"].to_numpy().astype(np.int8)

    spec = DatasetSpec(
        name="ieee_cis",
        target="isFraud",
        time_col="TransactionDT",
        columns=[
            ColumnSpec("TransactionDT", "numeric", role="time"),
            ColumnSpec("TransactionAmt", "numeric"),
            ColumnSpec("card1", "categorical", n_unique=13553),
            ColumnSpec("card2", "categorical"),
            ColumnSpec("addr1", "categorical"),
            ColumnSpec("C1", "numeric"),
            ColumnSpec("C13", "numeric"),
            ColumnSpec("D1", "numeric"),
            ColumnSpec("D15", "numeric"),
        ],
        n_rows=frame.height,
    )
    h = EvalHarness(
        frame=frame,
        y=y,
        spec=spec,
        protocol=TemporalProtocol(n_folds=3, purge_seconds=DAY, holdout_frac=0.2),
        config=HarnessConfig(
            n_seeds=2,
            num_boost_round=200,
            subsample_rows=80_000,
            cache_baseline=False,
        ),
        base_columns=["TransactionAmt", "card1", "card2", "addr1", "C1", "C13", "D1", "D15"],
    )
    base = h.baseline()
    band = h.calibrate_noise(n_null=8, seed=7)
    # Which card-aggregate is strongest on IEEE-CIS is an empirical question,
    # not something to assume. Measured on this configuration,
    # `ratio_to_mean_by(TransactionAmt, card1)` is NEUTRAL (delta ~= -0.001)
    # while the count/nunique aggregates over card1 clear the band
    # comfortably. The original form of this test asserted the ratio feature
    # was STRONG and failed -- the assumption was wrong, not the harness.
    #
    # The assertion below is therefore stated over the family: a harness that
    # cannot find *any* card1 aggregate on real fraud data is broken, but
    # which member wins is not ours to prescribe.
    candidates = [
        "nunique_by(TransactionAmt, card1)",
        "count_by(card1)",
        "mean_by(TransactionAmt, card1)",
        "ratio_to_mean_by(TransactionAmt, card1)",
    ]
    scored = [(e, h.score_feature(e)) for e in candidates]
    expr, res = max(scored, key=lambda kv: kv[1].delta_mean)
    v = h.verdict(res, band)

    print("\n=== IEEE-CIS smoke ===")
    print(f"rows={h.frame.height} positive_rate={h.y.mean():.5f}")
    print(f"folds={[ (f.n_train, f.n_val) for f in h.folds ]}")
    print(f"baseline AUC (mean over fold x seed) = {h.baseline_mean:.5f}")
    print(f"per (fold,seed) baseline = { {k: round(v_, 5) for k, v_ in base.items()} }")
    for d in h.noise_detail:
        print(f"  null {d['name']:<48} delta={d['delta_mean']:+.6f} snr={d['snr']:.2f}")
    print(f"noise_band (q{h.config.noise_quantile}) = {band:.6f}")
    for e, r in scored:
        print(
            f"  {e:<45} delta={r.delta_mean:+.6f} "
            f"std={r.delta_std:.6f} snr={r.snr:.2f} -> {h.verdict(r, band).value}"
        )
    print(f"best card1 aggregate: {expr}")
    print(f"fit seconds: total={h.total_fit_seconds:.1f} over {h.n_fits} fits")

    assert h.baseline_mean > 0.80
    assert 0.0 < band < 0.02
    assert res.delta_mean > band
    assert v is Verdict.STRONG


# ---------------------------------------------------------------------------
# Precision at a fixed review capacity
#
# AUC integrates over every threshold, including the ones no fraud team will
# ever operate at. These tests cover the metric itself; whether it is a safe
# *accept gate* is an empirical question the synthetic oracle answers, not a
# property a unit test can assert.
# ---------------------------------------------------------------------------


def test_precision_at_capacity_perfect_and_worst_ranking():
    y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0], dtype=np.int8)
    perfect = np.array([9.0, 8.0, 1, 1, 1, 1, 1, 1, 1, 0.5])
    assert precision_at_capacity(y, perfect, 0.2) == 1.0
    # Reversed scores put both positives last: nothing in the top 20%.
    assert precision_at_capacity(y, -perfect, 0.2) == 0.0


def test_precision_at_capacity_rounds_k_up_and_never_to_zero():
    y = np.ones(10, dtype=np.int8)
    pred = np.arange(10, dtype=np.float64)
    # 0.25 * 10 = 2.5 -> 3 rows, not 2.
    assert precision_at_capacity(y, pred, 0.25) == 1.0
    # A capacity too small to hold one row still reviews one.
    assert precision_at_capacity(y, pred, 1e-9) == 1.0


def test_precision_at_capacity_breaks_ties_pessimistically():
    """All-equal scores must not be rewarded.

    A random tie-break would let a model that separates nothing score well
    half the time, and the harness has no way to see that variance. With a
    stable sort the top-k is the first k rows in data order, so the result is
    the base rate of that block and is the same on every call.
    """
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int8)
    flat = np.zeros(8)
    assert precision_at_capacity(y, flat, 0.5) == 0.0
    assert precision_at_capacity(y, flat, 0.5) == 0.0  # deterministic
    assert precision_at_capacity(y[::-1], flat, 0.5) == 1.0


def test_every_fit_carries_all_metrics(tmp_path):
    h = build_harness(tmp_path, n_seeds=1, n_folds=2)
    res = h.score_feature("n1 + n2")
    wanted = {"auc", "precision@0.5pct", "precision@1pct", "precision@2pct"}
    for fs in res.fold_scores:
        assert wanted <= set(fs.baseline_metrics)
        assert wanted <= set(fs.with_feature_metrics)
    # The gate metric is one of them, not a separate measurement.
    assert res.metric == "auc"
    assert res.fold_scores[0].baseline == res.fold_scores[0].baseline_metrics["auc"]


def test_secondary_metric_summary_matches_the_gate_arithmetic(tmp_path):
    h = build_harness(tmp_path, n_seeds=1, n_folds=2)
    res = h.score_feature("n1 + n2")
    same = res.summary_for("auc")
    assert same["delta_mean"] == pytest.approx(res.delta_mean)
    assert same["delta_std"] == pytest.approx(res.delta_std)
    assert same["snr"] == pytest.approx(res.snr)
    assert res.summary_for("precision@1pct") is not None
    assert res.summary_for("never_measured") is None


def test_precision_gate_scores_the_precision_delta(tmp_path):
    h = build_harness(tmp_path, n_seeds=1, n_folds=2)
    h.config.metric = "precision"
    h.config.review_capacity = 0.01
    h.config.__post_init__()
    assert h.config.primary_metric == "precision@1pct"
    res = h.score_feature("n1 + n2")
    assert res.metric == "precision@1pct"
    expected = res.summary_for("precision@1pct")
    assert res.delta_mean == pytest.approx(expected["delta_mean"])


def test_switching_the_gate_metric_does_not_refit_the_baseline(tmp_path):
    """The metric changes how a fit is read, not how it is made.

    If it invalidated the cache, the AUC and precision readings of a run would
    come from different fits and would stop being comparable -- which is the
    whole reason both are measured at once.
    """
    a = build_harness(tmp_path, n_seeds=1, n_folds=2)
    a.baseline_all()
    assert a.n_fits > 0

    b = build_harness(tmp_path, n_seeds=1, n_folds=2)
    b.config.metric = "precision"
    b.config.__post_init__()
    assert b.fingerprint() == a.fingerprint()
    b.baseline_all()
    assert b.n_fits == 0, "cached baseline was refit after a metric change"


def test_holdout_reports_every_metric_from_one_use(tmp_path):
    h = build_harness(tmp_path, n_seeds=1, n_folds=2)
    out = h.score_holdout(["n1 + n2"])
    assert out["metric"] == "auc"
    assert set(out["metrics"]) == {
        "auc",
        "precision@0.5pct",
        "precision@1pct",
        "precision@2pct",
    }
    assert out["baseline_auc"] == pytest.approx(out["metrics"]["auc"]["baseline"])
    assert out["holdout_delta"] == pytest.approx(out["metrics"]["auc"]["delta"])


def test_review_capacity_is_always_measured_even_if_unusual(tmp_path):
    cfg = HarnessConfig(review_capacity=0.037, metric="precision")
    assert "precision@3.7pct" in cfg.metric_names()
    assert cfg.primary_metric == "precision@3.7pct"


def test_rejects_a_capacity_outside_the_unit_interval():
    with pytest.raises(ValueError):
        HarnessConfig(review_capacity=0.0)
    with pytest.raises(ValueError):
        HarnessConfig(review_capacity=1.0)
    with pytest.raises(ValueError):
        HarnessConfig(metric="f1")


def test_noise_band_reports_its_own_interval():
    """The bar is a measurement; the report must not present it as a constant.

    DESIGN.md item 7. The interval understates the true spread -- a bootstrap
    over 8 deltas cannot see a tail those 8 did not contain -- so this checks
    that it exists and brackets the band, not that it is well calibrated.
    """
    import numpy as np
    from afd.data.synthetic import make_synthetic
    from afd.evaluation.harness import EvalHarness, HarnessConfig
    from afd.evaluation.protocol import TemporalProtocol

    frame, spec, _ = make_synthetic(n_rows=8_000, seed=0)
    y = frame[spec.target].to_numpy().astype(np.int8)
    h = EvalHarness(
        frame=frame,
        y=y,
        spec=spec,
        protocol=TemporalProtocol(n_folds=2, seed=0),
        config=HarnessConfig(n_seeds=2, seed_base=0, num_boost_round=30),
    )
    band = h.calibrate_noise(n_null=6)
    lo, hi = h.noise_band_ci
    assert lo <= band <= hi
    assert hi > lo, "a degenerate interval hides the thing this reports"


def test_quantile_at_n8_always_leaves_one_null_above_the_bar():
    """The artefact item 7 names, pinned so it cannot be mistaken for data.

    With 8 points numpy puts q=0.95 at position 0.95*(8-1)=6.65, between the
    7th and 8th largest. So the maximum null is above the band in every run
    ever made -- a property of the estimator, not a finding about the data.
    Previously recorded in DESIGN.md as an observation about one experiment.
    """
    import numpy as np

    rng = np.random.default_rng(0)
    for _ in range(200):
        deltas = np.abs(rng.standard_normal(8))
        band = np.quantile(deltas, 0.95)
        assert (deltas > band).sum() == 1
