"""Gates on the cardinality prior over group keys (DESIGN.md item 8).

The first version of `key_prior_weight` peaked at c/n = 0.098 -- it promoted
the near-unique keys it was written to suppress. That was catchable by
tabulating the weight across c/n in thirty seconds, and it was not caught until
the shape showed up in a sampling diagnostic. These tests are that tabulation,
made a gate so the same class of error cannot reach a run again.
"""

from __future__ import annotations

import pytest

from afd.agents.planner import TemplatePlanner, key_prior_weight

N = 120_000


def test_weight_decays_monotonically_past_the_useful_region():
    """No local maximum out in the near-unique region.

    This is the test the first version failed. Past c/n = 0.05 the weight must
    only fall: a key grouping twenty rows or fewer cannot support an aggregate
    however many levels it has.
    """
    ratios = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.99]
    weights = [key_prior_weight(int(r * N), N) for r in ratios]
    assert weights == sorted(weights, reverse=True), dict(zip(ratios, weights))


def test_near_unique_keys_rank_below_a_modest_entity_key():
    """A key at c/n >= 0.3 must rank below a 66-level one.

    v1 rated c/n = 0.5 (weight 7.94) above addr_id's 66 levels (6.04). The
    66-level key groups 1800 rows; the near-unique one groups two.
    """
    addr_like = key_prior_weight(66, N)
    for ratio in (0.3, 0.5, 0.7, 0.9):
        assert key_prior_weight(int(ratio * N), N) < addr_like


def test_coarse_keys_rank_below_entity_keys():
    """The IEEE half of the prior: 3-level flags must lose to entity keys.

    Note what is deliberately NOT asserted here. An earlier version of this
    test also required card1 (8290 levels) to outrank addr1 (266). That is the
    IEEE-CIS answer key smuggled into a gate -- CLAUDE.md's line between
    "aggregations over an entity key matter in fraud" and "use card1". The
    prior is allowed to rank the two entity keys either way; what it may not do
    is rate a 3-level flag above either.
    """
    assert key_prior_weight(3, N) < key_prior_weight(266, N)
    assert key_prior_weight(3, N) < key_prior_weight(8290, N)


def test_zero_at_both_degenerate_ends():
    assert key_prior_weight(1, N) == 0.0
    assert key_prior_weight(0, N) == 0.0
    assert key_prior_weight(N, N) == 0.0
    assert key_prior_weight(N + 1, N) == 0.0


@pytest.mark.parametrize("k", [5.0, 10.0, 20.0, 30.0])
def test_key_ranking_is_insensitive_to_the_smoothing_constant(monkeypatch, k):
    """`_RELIABILITY_ROWS = 10` must not be the thing doing the work.

    It is k-INSENSITIVE that coarse flags lose to entity keys and that
    near-unique keys lose to everything. Those are the two defects the prior
    exists to fix, and they hold across k.

    It is k-SENSITIVE which entity key wins: at k=5, card1 (8290 levels, 14
    rows each at 120k) outranks addr1 (266 levels); at k>=10 it does not,
    because 14 rows per group is genuinely thin for an expanding statistic.
    An earlier docstring claimed the whole ranking was k-insensitive from 5 to
    30. That was false, and this test is where it was caught.
    """
    monkeypatch.setattr("afd.agents.planner._RELIABILITY_ROWS", k)
    for coarse, entity in ((5, 3000), (3, 266), (3, 8290)):
        assert key_prior_weight(coarse, N) < key_prior_weight(entity, N), (k, coarse)
    assert key_prior_weight(int(0.5 * N), N) < key_prior_weight(66, N)


def test_combine_of_a_column_with_itself_is_degenerate():
    """combine(x, x) is x with extra steps, and the prior rates it as highly."""
    assert TemplatePlanner._degenerate(
        "combine(card_id, card_id)", "combine(card_id, card_id)"
    )
    assert not TemplatePlanner._degenerate(
        "combine(card_id, addr_id)", "combine(addr_id, card_id)"
    )


def test_prior_off_is_the_default():
    """Every number measured before the prior existed is the control arm."""
    assert TemplatePlanner(seed=0).key_cardinality is None


# --- noise-band estimator (DESIGN.md item 14) -------------------------------


def test_noise_estimator_table_is_reachable_by_name():
    """An old run must be reproducible by naming its estimator, not by editing.

    The gate changed on 2026-08-07 from "quantile" to "mean_plus_3sd". Every
    number measured before that used the old bar, so the old rule has to stay
    callable or those runs become unreproducible.
    """
    import numpy as np
    from afd.evaluation.harness import NOISE_ESTIMATORS

    d = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 20.0])
    assert NOISE_ESTIMATORS["max"](d, 0.95) == 20.0
    assert NOISE_ESTIMATORS["quantile"](d, 0.95) < 20.0
    # the adopted rule must sit above the quantile on a right-skewed sample,
    # which is what buys the lower false-accept rate
    assert NOISE_ESTIMATORS["mean_plus_3sd"](d, 0.95) > NOISE_ESTIMATORS[
        "quantile"
    ](d, 0.95)


def test_unknown_noise_estimator_is_rejected_loudly():
    """A typo in the gate rule must fail the run, not silently pick a default."""
    import pytest as _pytest
    from afd.evaluation.harness import HarnessConfig

    with _pytest.raises(ValueError, match="unknown noise_estimator"):
        HarnessConfig(noise_estimator="quantile_0.95")  # the old label, not a key


# --- item 8 successor: null-adjusted within-key structure prior --------------


def test_null_adjusted_icc_keeps_structure_and_demotes_cardinality_noise():
    """The statistic the successor prior uses. A key that drives a numeric column
    scores high; a random key of ANY cardinality, including a unique one, scores
    ~0. Raw ICC would rate the unique key at 1.0 -- this is the fix for that."""
    import numpy as np
    from afd.agents.planner import _null_adjusted_icc

    rng = np.random.default_rng(0)
    n = 20_000
    # structured: x is the key's per-level baseline times noise -> clusters by key
    key = rng.integers(0, 500, size=n)
    baseline = rng.lognormal(0.0, 1.0, size=500)
    x_struct = baseline[key] * rng.lognormal(0.0, 0.3, size=n)
    # random key of the same cardinality, and a unique key
    rand_key = rng.integers(0, 500, size=n)
    uniq_key = np.arange(n)

    s_struct = _null_adjusted_icc(x_struct, key)
    s_rand = _null_adjusted_icc(x_struct, rand_key)
    s_uniq = _null_adjusted_icc(x_struct, uniq_key)

    assert s_struct > 0.3, s_struct
    assert s_rand < 0.02, s_rand
    assert s_uniq < 0.02, s_uniq          # the case raw ICC gets wrong (raw=1.0)
    assert s_struct > 10 * max(s_rand, s_uniq)


def test_frame_key_structure_ranks_the_real_key_over_decoys():
    """On the oracle with decoys, card_id (drives TransactionAmt) must outscore
    same-cardinality decoy keys on the target-free structure statistic."""
    from afd.agents.planner import frame_key_structure
    from afd.data.synthetic import make_synthetic

    frame, spec, _ = make_synthetic(n_rows=8000, seed=1, n_distractor_keys=3)
    structure = frame_key_structure(frame, spec)
    card = structure("card_id")
    decoys = [structure(f"dkey_{i}") for i in range(3)]
    assert card > 0.3, card
    for d in decoys:
        assert card > 10 * (d + 1e-6), (card, d)


def test_structure_is_target_free():
    """Permuting the target must not change any structure score (invariant 4)."""
    import numpy as np
    import polars as pl
    from afd.agents.planner import frame_key_structure
    from afd.data.synthetic import make_synthetic

    frame, spec, _ = make_synthetic(n_rows=6000, seed=2, n_distractor_keys=1)
    before = frame_key_structure(frame, spec)("card_id")
    perm = np.random.default_rng(3).permutation(frame.height)
    shuffled = frame.with_columns(pl.Series(spec.target, frame[spec.target].to_numpy()[perm]))
    after = frame_key_structure(shuffled, spec)("card_id")
    assert before == after


def test_structure_prior_off_matches_cardinality_only_sampling():
    """key_structure=None must take the exact cardinality-prior code path, so
    item 8's committed arms still reproduce (the reproducibility invariant)."""
    from afd.agents.planner import TemplatePlanner, frame_key_cardinality
    from afd.contracts import RunState
    from afd.data.synthetic import make_synthetic

    frame, spec, _ = make_synthetic(n_rows=6000, seed=4, n_distractor_keys=2)
    card = frame_key_cardinality(frame, spec)
    a = TemplatePlanner(seed=7, key_cardinality=card)
    b = TemplatePlanner(seed=7, key_cardinality=card, key_structure=None)
    pa = [c.expr for c in a.propose(spec, RunState(), n=15)]
    pb = [c.expr for c in b.propose(spec, RunState(), n=15)]
    assert pa == pb
