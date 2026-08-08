"""The planted-signal oracle.

Why this file exists (read this before touching the numbers below)
--------------------------------------------------------------------
On real data -- IEEE-CIS included -- nobody knows the ground truth. If the
loop accepts a feature with a +0.003 AUC delta, there is no way to check
whether that delta reflects a genuine, generalisable pattern or whether the
loop is overfitting a noise-band estimate, p-hacking across hundreds of
candidates, or exploiting a leak the validator missed. Every metric we can
compute on IEEE-CIS (recall, precision, AUC lift) measures *something*, but
none of them can be checked against an answer key, because there isn't one.

`make_synthetic` builds a dataset shaped like IEEE-CIS (same kind of time
column, the same heavy-tailed amount column, a card-like high-cardinality id,
an address-like id, a product code, count columns, a pile of pure-noise
distractors) but generates the target from a small, known, explicitly
documented set of feature-engineering-language expressions (the same DSL in
afd/dsl.py the planner proposes from). Because the answer is known here, this
is the *only* place in the framework that can objectively test the discovery
loop end to end: did it find the planted features (recall), did it avoid
hallucinating spurious ones (precision), and does the AUC lift from the
planted features show up only when they are computed via feature engineering
and not from the raw columns alone (proving the signal requires the
transformation, not just correlation with an ID)? `recovery_report` turns
"accepted expressions" into precision/recall against this answer key,
matching through `afd.dsl.canonicalize` so a purely cosmetic difference
(`div(a,b)` vs `a/b`) doesn't get scored as a miss.

Design notes
------------
- Base rate is calibrated (via bisection on a logistic intercept) to land
  near IEEE-CIS's 3.499% positive rate.
- Effect sizes are deliberately modest: this is meant to look like a hard
  real-world discovery problem, not a toy where any model trivially gets
  AUC 0.99. See tests/test_data.py for the measured AUC-with-vs-without gap.
- The four planted relationships are chosen to mirror well-known IEEE-CIS
  fraud patterns: an anomalously large charge relative to a card's own
  history (`ratio_to_mean_by`), rapid repeat use of a card
  (`time_since_prev_by`), card+address combinations that recur suspiciously
  often (`count_by(combine(...))`), and a diurnal (time-of-day) effect
  (`hour_of`).
- Every planted relationship is computed with `afd.dsl.compile_expr` on the
  *observable* columns of the generated frame -- no hidden latent variable is
  smuggled into the label that the DSL could not itself reconstruct. That is
  what makes recall against this answer key meaningful: the features are, by
  construction, expressible and reachable in the restricted language.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import polars as pl

from afd.contracts import DatasetSpec
from afd.data.schema import infer_spec
from afd.dsl import canonicalize, compile_expr

__all__ = ["GroundTruthFeature", "make_synthetic", "recovery_report"]


TARGET = "isFraud"
TIME_COL = "TransactionDT"


@dataclass(frozen=True)
class GroundTruthFeature:
    """One planted relationship: the exact DSL expression that generated part
    of the label, how strongly it was weighted, and a human description.
    """

    expr: str
    effect_size: float
    description: str


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _zscore(x: np.ndarray) -> np.ndarray:
    std = x.std()
    if std == 0:
        return np.zeros_like(x)
    return (x - x.mean()) / std


def _calibrate_intercept(
    logit_no_intercept: np.ndarray, target_rate: float, lo: float = -15.0, hi: float = 15.0
) -> float:
    """Bisection search for the intercept that makes mean(sigmoid(logit)) hit
    `target_rate`. Manual (no scipy dependency) since sigmoid-of-mean-logit is
    monotonic in the intercept, so bisection converges cleanly.
    """
    for _ in range(60):
        mid = (lo + hi) / 2.0
        rate = _sigmoid(logit_no_intercept + mid).mean()
        if rate < target_rate:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def make_synthetic(
    n_rows: int = 100_000,
    seed: int = 0,
    *,
    n_noise: int = 15,
    target_positive_rate: float = 0.03499,
    ratio_weight: float = 1.1,
    gap_weight: float = 0.9,
    velocity_weight: float = 0.7,
    hour_weight: float = 0.6,
    irreducible_noise_std: float = 1.35,
    # A burst term no expanding aggregate can express: the time this card's
    # last five events took. DEFAULT 0.0, which leaves the frame, the target
    # and the answer key bit-identical to every oracle run measured before the
    # window ops existed. Raise it only to test bounded-lookback ops.
    window_weight: float = 0.0,
    n_distractor_keys: int = 0,
    name: str = "synthetic-ieee-like",
) -> tuple[pl.DataFrame, DatasetSpec, list[GroundTruthFeature]]:
    """Generate an IEEE-CIS-shaped frame with a known, DSL-expressible signal.

    Returns
    -------
    (frame, spec, ground_truth)
        frame: polars DataFrame. Columns: TransactionID, TransactionDT
            (seconds, ~182-day span), TransactionAmt (heavy right tail),
            ProductCD (5-level categorical), card_id (a few thousand
            levels, Zipf-skewed frequency, like IEEE-CIS's card1), addr_id
            (a few dozen/hundred levels, like addr1), C1..C5 (Poisson count
            columns), noise_0..noise_{n_noise-1} (pure distractors, no
            relationship to the target whatsoever), isFraud (target).
        spec: DatasetSpec from infer_spec, with target/time/id roles set the
            same way afd.data.ieee.load_ieee sets them.
        ground_truth: list[GroundTruthFeature], the answer key for
            `recovery_report`.

    `irreducible_noise_std` controls how much of the logit is unexplained
    randomness (unmeasured factors) rather than the four planted terms --
    raising it lowers the ceiling on achievable AUC and keeps the problem
    from being trivially easy, matching real fraud data where most signal is
    genuinely hard to find.
    """
    rng = np.random.default_rng(seed)

    # -- id-like categoricals, sized to mirror IEEE-CIS's card1/addr1 ratios --
    # IEEE-CIS: card1 has 13553 distinct values over 590540 rows (~1 per 44
    # rows); addr1 has 333 distinct values over 590540 rows (~1 per 1774).
    n_cards = max(50, n_rows // 40)
    n_addrs = max(20, n_rows // 1800)

    # Zipf-like skew: a few cards/addresses transact far more than most, like
    # real payment data, rather than uniform assignment.
    card_weights = 1.0 / np.arange(1, n_cards + 1) ** 0.7
    card_weights /= card_weights.sum()
    card_id = rng.choice(n_cards, size=n_rows, p=card_weights).astype(np.int64)

    addr_weights = 1.0 / np.arange(1, n_addrs + 1) ** 0.5
    addr_weights /= addr_weights.sum()
    addr_id = rng.choice(n_addrs, size=n_rows, p=addr_weights).astype(np.int64)

    product_codes = np.array(["W", "C", "R", "H", "S"])
    product_p = np.array([0.65, 0.12, 0.10, 0.09, 0.04])
    product_cd = rng.choice(product_codes, size=n_rows, p=product_p)

    # -- time: arrivals over a ~182-day window, like IEEE-CIS's TransactionDT --
    time_span = 182 * 86400
    t = rng.uniform(86400, 86400 + time_span, size=n_rows)

    # -- amount: each card has a latent baseline; the txn amount is that
    # baseline times a right-tailed multiplier. The multiplier (not the
    # baseline) is what makes `ratio_to_mean_by` informative: most
    # transactions land near the card's own norm, a minority spike well above
    # it, and it is exactly that spike the planted term rewards. --
    card_baseline = rng.lognormal(mean=3.0, sigma=0.8, size=n_cards)
    multiplier = rng.lognormal(mean=0.0, sigma=0.45, size=n_rows)
    amt = np.round(card_baseline[card_id] * multiplier, 2)

    # -- count-like columns, structurally like IEEE-CIS's C1..C14. Pure
    # distractors: independent Poisson draws, no relation to the target. --
    counts = {
        f"C{i}": rng.poisson(lam=lam, size=n_rows).astype(np.int64)
        for i, lam in enumerate([1, 2, 3, 1, 2], start=1)
    }

    # -- pure noise distractors, several distributions so a discovery loop
    # can't shortcut by distribution shape alone. --
    noise_cols: dict[str, np.ndarray] = {}
    for i in range(n_noise):
        kind = i % 3
        if kind == 0:
            noise_cols[f"noise_{i}"] = rng.normal(0.0, 1.0, size=n_rows)
        elif kind == 1:
            noise_cols[f"noise_{i}"] = rng.uniform(-1.0, 1.0, size=n_rows)
        else:
            noise_cols[f"noise_{i}"] = rng.lognormal(0.0, 1.0, size=n_rows)

    # -- distractor group keys: high cardinality, zero signal ----------------
    # These exist to falsify the cardinality prior (DESIGN.md item 8). The
    # prior prefers keys with many levels, and the oracle's one signal-bearing
    # key (`card_id`) also happens to have the most levels -- so an oracle
    # without distractors cannot tell "cardinality proxies usefulness" apart
    # from "chases cardinality". A dkey has card_id's shape and no relation to
    # the target whatsoever: if the prior is only cardinality-chasing, the
    # dkeys absorb the reallocated budget and recovery does not improve.
    #
    # Drawn from a separate stream so that at the default of 0 the main rng is
    # untouched and every oracle number measured before this existed still
    # reproduces exactly.
    distractor_cols: dict[str, np.ndarray] = {}
    if n_distractor_keys:
        drng = np.random.default_rng(seed + 10_000)
        for i in range(n_distractor_keys):
            distractor_cols[f"dkey_{i}"] = drng.choice(
                n_cards, size=n_rows, p=card_weights
            ).astype(np.int64)

    frame = pl.DataFrame(
        {
            "TransactionID": np.arange(n_rows, dtype=np.int64),
            TIME_COL: t,
            "TransactionAmt": amt,
            "ProductCD": product_cd,
            "card_id": card_id,
            "addr_id": addr_id,
            **counts,
            **noise_cols,
            **distractor_cols,
        }
    )
    # Sort ascending by time -- required for the temporal DSL ops used below
    # (time_since_prev_by, count_by) to be causally well-defined, and to keep
    # this frame consistent with what afd.data.ieee.load_ieee guarantees.
    frame = frame.sort([TIME_COL, "TransactionID"])
    frame = frame.with_columns(pl.col(TIME_COL).cast(pl.Float64))

    columns = set(frame.columns)

    expr_ratio = "ratio_to_mean_by(TransactionAmt, card_id)"
    expr_gap = "time_since_prev_by(TransactionDT, card_id)"
    expr_velocity = "count_by(combine(card_id, addr_id))"
    expr_hour = "hour_of(TransactionDT)"
    expr_window = "wspan_by(TransactionDT, card_id, 5)"

    def _compute(expr: str) -> np.ndarray:
        s = frame.select(compile_expr(expr, columns, time_col=TIME_COL).alias("f"))["f"]
        return s.to_numpy()

    ratio_val = _compute(expr_ratio)  # amt / card's own mean amt; >=0, heavy right tail
    gap_val = _compute(expr_gap)  # seconds since this card's previous txn; null on first
    velocity_val = _compute(expr_velocity)  # rows sharing this exact (card, addr)
    hour_val = _compute(expr_hour)  # 0..24

    # -- term 1: anomalously large charge vs this card's own norm ------------
    z_ratio = _zscore(np.log1p(np.clip(ratio_val, 0, None)))
    term_ratio = ratio_weight * z_ratio

    # -- term 2: rapid repeat use of the same card (small gap = risky) -------
    # First transaction per card has no previous event (null gap): that carries
    # no rapid-repeat signal, so it contributes 0 rather than being coerced
    # into "a large gap".
    gap_is_null = np.isnan(gap_val)
    gap_filled = np.where(gap_is_null, np.nanmedian(gap_val), gap_val)
    z_gap = _zscore(np.log1p(np.clip(gap_filled, 0, None)))
    term_gap = np.where(gap_is_null, 0.0, -gap_weight * z_gap)

    # -- term 3: card+address combination recurs suspiciously often ----------
    z_velocity = _zscore(np.log1p(velocity_val))
    term_velocity = velocity_weight * z_velocity

    # -- term 4: diurnal effect, peak risk in the early hours -----------------
    diurnal = np.cos(2 * np.pi * (hour_val - 3.0) / 24.0)
    term_hour = hour_weight * diurnal

    # -- term 5 (optional): a burst only a bounded window can see -------------
    # `wspan_by` measures the seconds this card's previous 5 events took. An
    # expanding mean cannot express it: a card with a long quiet history and
    # five charges in two minutes has an ordinary lifetime average and a tiny
    # span. Rows with fewer than 5 earlier events contribute 0 rather than
    # being coerced, for the same reason the null gap does above.
    term_window = np.zeros(n_rows)
    if window_weight:
        span_val = _compute(expr_window)
        span_null = np.isnan(span_val)
        span_filled = np.where(span_null, np.nanmedian(span_val), span_val)
        z_span = _zscore(np.log1p(np.clip(span_filled, 0, None)))
        term_window = np.where(span_null, 0.0, -window_weight * z_span)

    irreducible = rng.normal(0.0, irreducible_noise_std, size=n_rows)
    logit_no_intercept = (
        term_ratio + term_gap + term_velocity + term_hour + term_window + irreducible
    )

    intercept = _calibrate_intercept(logit_no_intercept, target_positive_rate)
    prob = _sigmoid(logit_no_intercept + intercept)
    is_fraud = (rng.random(n_rows) < prob).astype(np.int64)

    frame = frame.with_columns(pl.Series(TARGET, is_fraud))

    ground_truth = [
        GroundTruthFeature(
            expr=expr_ratio,
            effect_size=ratio_weight,
            description=(
                "Charge size relative to this card's own historical mean "
                "(z-scored log ratio); large spikes raise fraud probability."
            ),
        ),
        GroundTruthFeature(
            expr=expr_gap,
            effect_size=-gap_weight,
            description=(
                "Seconds since this card's previous transaction; short gaps "
                "(rapid repeat use) raise fraud probability. First txn per "
                "card (null gap) is neutral."
            ),
        ),
        GroundTruthFeature(
            expr=expr_velocity,
            effect_size=velocity_weight,
            description=(
                "Number of transactions sharing this exact (card, address) "
                "pair; higher recurrence raises fraud probability."
            ),
        ),
        GroundTruthFeature(
            expr=expr_hour,
            effect_size=hour_weight,
            description=(
                "Hour of day (diurnal term, peak risk around hour 3); "
                "modelled as cos(2*pi*(hour-3)/24) inside the generator."
            ),
        ),
    ]
    if window_weight:
        ground_truth.append(
            GroundTruthFeature(
                expr=expr_window,
                effect_size=-window_weight,
                description=(
                    "Seconds spanned by this card's previous 5 transactions; a "
                    "short span (a burst) raises fraud probability. Cards with "
                    "fewer than 5 earlier events are neutral. No expanding "
                    "aggregate can express this."
                ),
            )
        )

    # dkeys are forced rather than left to the heuristic: at 3000 levels in
    # 120k rows they pass the integer ratio rule (0.025 < 0.03) only by
    # accident of `n_rows`, and at a different --rows they would silently
    # become numeric and the falsification apparatus would vanish again.
    force_categorical = {"card_id", "addr_id", "ProductCD"} | set(distractor_cols)
    force_numeric = {f"C{i}" for i in range(1, 6)} | set(noise_cols.keys()) | {"TransactionAmt"}

    spec = infer_spec(
        frame,
        target=TARGET,
        time_col=TIME_COL,
        id_cols=("TransactionID",),
        name=name,
        force_categorical=force_categorical,
        force_numeric=force_numeric,
        notes=(
            f"synthetic, seed={seed}, n_rows={n_rows}, "
            f"target_positive_rate={target_positive_rate}, "
            f"planted_terms={[gt.expr for gt in ground_truth]}"
        ),
    )
    return frame, spec, ground_truth


# A matched pair must rank the rows this similarly before it counts as "the
# same feature found under a different expression". Declared, not tuned: 0.9 is
# "ranks the rows nearly the same", and `tests/test_recovery.py` measures which
# conclusions move across 0.8/0.9/0.95 so the choice is auditable. Sensitivity
# is reported in DESIGN.md rather than hidden in this constant.
_MATCH_RHO = 0.9

# Below this many rows where both columns are non-null, a correlation is not
# worth reading. Causal ops return null for the first row of each key
# (invariant 8), so overlap is never the full frame.
_MIN_OVERLAP = 100


def _rank_correlation(a: np.ndarray, b: np.ndarray) -> float:
    """|Spearman rho| over rows where both columns are present.

    Absolute, because a feature and its negation carry the same information --
    `sub(x, mean)` and `sub(mean, x)` are the same discovery, and a tree model
    cannot tell them apart. Sign here would score a correct find as a miss.
    """
    from scipy import stats

    mask = np.isfinite(a) & np.isfinite(b)
    if int(mask.sum()) < _MIN_OVERLAP:
        return 0.0
    x, y = a[mask], b[mask]
    # A constant column has no ranking, so it correlates with nothing.
    if np.all(x == x[0]) or np.all(y == y[0]):
        return 0.0
    rho = stats.spearmanr(x, y).statistic
    return 0.0 if not np.isfinite(rho) else abs(float(rho))


def _materialise(
    exprs: list[str], frame: pl.DataFrame, spec: DatasetSpec
) -> dict[str, np.ndarray | None]:
    """Compute each expression against the frame. None if it will not compile."""
    columns = set(frame.columns)
    out: dict[str, np.ndarray | None] = {}
    for expr in exprs:
        if expr in out:
            continue
        try:
            series = frame.select(
                compile_expr(expr, columns, spec.time_col).alias("__f")
            )["__f"]
            out[expr] = series.cast(pl.Float64).to_numpy()
        except Exception:
            out[expr] = None
    return out


def recovery_report(
    accepted_exprs: list[str],
    ground_truth: list[GroundTruthFeature],
    frame: pl.DataFrame | None = None,
    spec: DatasetSpec | None = None,
    match_rho: float = _MATCH_RHO,
) -> dict:
    """Score a discovery run's accepted expressions against the answer key.

    Two matching modes, and the difference is DESIGN.md item 6.

    **By value (used when `frame` and `spec` are given).** Each accepted and
    each planted expression is materialised, and pairs are scored by absolute
    Spearman rank correlation. This is the honest test: the question is whether
    the loop found the planted *mechanism*, not whether it wrote it the same
    way. String matching answers the second and reports the first.

    That the string metric is fragile is easy to show: `zscore_by(amt, card)`
    ranks the rows at |rho| = 0.994 against the planted
    `ratio_to_mean_by(amt, card)` -- the same discovery -- and string matching
    scores it a miss.

    What this fix does NOT do is change any number already in DESIGN.md. Both
    modes were run over four recorded oracle runs and agreed on every one.
    DESIGN.md used to say the metric under-credited because a run accepted
    `mean_by(TransactionAmt, card_id)`, "the same card-aggregate mechanism" as
    the planted ratio. Measured, those two rank the rows at **|rho| = 0.001**.
    They share a group key and nothing else: one is a card's typical spend
    level and is constant within the card, the other is this charge's deviation
    from that level. The old claim was a mechanism asserted from a shared
    substring, and it was wrong.

    Pairing is **one-to-one, by maximum-weight bipartite matching**, not greedy
    per-feature best match. The planted features correlate with each other:
    three of the four on this oracle are functions of `card_id` aggregates, so
    one accepted column can score above the bar against several of them.
    Greedy matching lets a single discovery claim two planted features and
    inflates recall. `scipy.optimize.linear_sum_assignment` forbids that.

    **By canonical string (the fallback, when no frame is given).** Kept so the
    function still works without data, and so old callers do not break, but it
    under-credits and the returned `match_mode` says which was used.

    Returns a dict with:
        precision: found / n_accepted (0.0 if nothing was accepted)
        recall:    found / n_planted (0.0 if nothing was planted)
        n_planted, n_accepted, n_found: counts
        found: sorted list of canonical forms that matched a planted feature
        missed: raw `expr` strings of planted features nothing accepted matched
        false_discoveries: raw accepted exprs that matched no planted feature
            (candidates that look real but are NOT known to be planted --
            not necessarily wrong on real data, but on synthetic data with a
            complete answer key, every one of these is worth inspecting)

    Expressions that fail to parse (via canonicalize) are matched on their
    raw string instead of being silently dropped, so a malformed accepted
    expression still shows up as a false discovery rather than disappearing.
    """

    def _safe_canon(expr: str) -> str:
        try:
            return canonicalize(expr)
        except Exception:
            return expr

    gt_by_canon: dict[str, GroundTruthFeature] = {}
    for gt in ground_truth:
        gt_by_canon[_safe_canon(gt.expr)] = gt
    planted = list(gt_by_canon.values())

    n_planted = len(planted)
    n_accepted = len(accepted_exprs)

    if frame is not None and spec is not None:
        pairs = _match_by_value(accepted_exprs, planted, frame, spec, match_rho)
        match_mode = "rank_correlation"
    else:
        pairs = _match_by_canonical(accepted_exprs, planted, _safe_canon)
        match_mode = "canonical_string"

    matched_accepted = {a for a, _, _ in pairs}
    matched_planted = {p for _, p, _ in pairs}
    n_found = len(pairs)

    return {
        "match_mode": match_mode,
        "match_rho": match_rho if match_mode == "rank_correlation" else None,
        "precision": (n_found / n_accepted) if n_accepted else 0.0,
        "recall": (n_found / n_planted) if n_planted else 0.0,
        "n_planted": n_planted,
        "n_accepted": n_accepted,
        "n_found": n_found,
        # Each match names both sides and the evidence for it, so a reader can
        # disagree with the threshold without re-running anything.
        "matches": [
            {"accepted": a, "planted": p, "rho": round(r, 4)}
            for a, p, r in sorted(pairs, key=lambda t: -t[2])
        ],
        "found": sorted(matched_accepted),
        "missed": [gt.expr for gt in planted if gt.expr not in matched_planted],
        "false_discoveries": [
            e for e in accepted_exprs if e not in matched_accepted
        ],
    }


def _match_by_canonical(
    accepted_exprs: list[str],
    planted: list[GroundTruthFeature],
    safe_canon,
) -> list[tuple[str, str, float]]:
    """Exact canonical-form matching. The old behaviour, kept as a fallback."""
    by_canon = {safe_canon(gt.expr): gt.expr for gt in planted}
    seen: set[str] = set()
    pairs = []
    for expr in accepted_exprs:
        c = safe_canon(expr)
        if c in by_canon and by_canon[c] not in seen:
            seen.add(by_canon[c])
            pairs.append((expr, by_canon[c], 1.0))
    return pairs


def _match_by_value(
    accepted_exprs: list[str],
    planted: list[GroundTruthFeature],
    frame: pl.DataFrame,
    spec: DatasetSpec,
    match_rho: float,
) -> list[tuple[str, str, float]]:
    """One-to-one matching on |Spearman rho| between materialised columns."""
    from scipy.optimize import linear_sum_assignment

    acc_cols = _materialise(accepted_exprs, frame, spec)
    gt_cols = _materialise([gt.expr for gt in planted], frame, spec)
    acc = [e for e in acc_cols if acc_cols[e] is not None]
    gts = [gt.expr for gt in planted if gt_cols.get(gt.expr) is not None]
    if not acc or not gts:
        return []

    rho = np.zeros((len(acc), len(gts)))
    for i, a in enumerate(acc):
        for j, g in enumerate(gts):
            rho[i, j] = _rank_correlation(acc_cols[a], gt_cols[g])

    # Maximise total correlation over one-to-one assignments, then keep only
    # the pairs that clear the bar. Thresholding after assignment rather than
    # before is deliberate: it stops a strong pair being broken up to satisfy
    # a weak one.
    rows, cols = linear_sum_assignment(-rho)
    return [
        (acc[i], gts[j], rho[i, j]) for i, j in zip(rows, cols) if rho[i, j] >= match_rho
    ]
