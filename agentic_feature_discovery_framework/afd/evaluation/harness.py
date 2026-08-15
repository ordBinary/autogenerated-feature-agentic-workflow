"""The scorer. Everything downstream of this file trusts its deltas, so this
is the component where being slow and boring is the correct trade.

Three design commitments, each of which exists because the obvious alternative
produces a scorer that reports feature effects that are not there.

**Paired comparison.** For a given (fold, seed), the baseline model and the
with-feature model see the identical rows in the identical order, the identical
fold indices, and the identical LightGBM RNG seed. The only difference between
the two fits is one extra column. Anything else and the reported delta is
partly a reseeding artefact -- on IEEE-CIS the seed-to-seed spread of AUC is
comparable to the effect size of a genuinely good feature, so an unpaired
comparison is not merely noisier, it is uninformative.

To keep the pairing exact we also disable `feature_fraction` and
`bagging_fraction` by default. With column subsampling on, appending an inert
column perturbs which columns each tree draws, so a provably worthless feature
moves the metric. That is a real source of variance in production models but it
is not the feature's effect, and here we are measuring the feature's effect.

**Measured noise, not a threshold.** `calibrate_noise` scores features that are
known to carry nothing but are built the same way real candidates are -- a
shuffled column, a Gaussian column, a group mean over a shuffled key. The high
quantile of |delta| over those is the bar a candidate has to clear. A
hardcoded `+0.001` bar is a guess about a dataset, a fold count, a subsample
size and a model config simultaneously; this is a measurement of the actual
configuration in use.

**Baseline fitted once.** The baseline is a property of (data, folds, seeds,
params), not of the candidate. Refitting it per candidate would add an
independent noise term to every delta and roughly double the run cost.

**Every fit is scored on all metrics; one of them decides.** A fit is the
expensive step and AUC is not the metric a fraud team lives with, so each fit
reports AUC and precision at several review capacities. `config.metric` selects
which one drives deltas, the noise band and the verdict. The others are carried
along and reported, which makes the two readings of the same run comparable
without paying for a second run.
"""

from __future__ import annotations

import hashlib
import json
import time as _time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import polars as pl

from afd.contracts import (
    DatasetSpec,
    EvalResult,
    FeatureCandidate,
    FoldScore,
    Verdict,
)
from afd.dsl import compile_expr
from afd.evaluation.protocol import BaseProtocol, Fold, TemporalProtocol

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

# Kept small and fixed. This is a *comparison* model, not a leaderboard model:
# its job is to have enough capacity to express a feature's contribution and
# enough regularisation that it does not chase fold-specific noise. Early
# stopping is deliberately absent -- stopping on the validation fold makes the
# fold a model-selection set and biases the metric upward, differently for
# baseline and treatment.
DEFAULT_LGBM_PARAMS: dict[str, Any] = {
    "objective": "binary",
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_data_in_leaf": 50,
    "lambda_l2": 1.0,
    "max_bin": 255,
    # Both fractions at 1.0: see module docstring on exact pairing.
    "feature_fraction": 1.0,
    "bagging_fraction": 1.0,
    "verbosity": -1,
    # deterministic + force_row_wise makes multi-threaded histogram
    # construction reproducible; without them LightGBM is not bit-stable
    # across runs and the determinism test fails for reasons unrelated to us.
    "deterministic": True,
    "force_row_wise": True,
    "num_threads": 8,
    # Row subsampling, deliberately re-enabled below the earlier 1.0 default.
    #
    # With BOTH fractions at 1.0 and deterministic=True, LightGBM is a pure
    # function of the data: the seed has no effect and every seed returns a
    # bit-identical AUC. n_seeds then produces duplicate observations that
    # contribute zero variance while still counting toward n, which
    # understates delta_std and inflates snr by roughly sqrt(n_seeds). The
    # framework would systematically overstate its own confidence.
    #
    # The module docstring's argument against subsampling applies to
    # `feature_fraction` only, and it is correct: appending an inert column
    # perturbs which columns each tree draws, so a worthless feature moves
    # the metric. That is why feature_fraction stays at 1.0 above.
    #
    # `bagging_fraction` does not have that problem. Which rows are drawn
    # does not depend on the number of columns, so pairing stays exact while
    # the seed regains a real effect -- which is what n_seeds is averaging
    # over in the first place.
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
}


# Review capacities scored on every fit. 1% of a 120k slice is 1200 alerts
# against roughly 4200 frauds, so recall is capped near 0.29 -- which is the
# situation an actual review queue is in. The 0.5% and 2% values bracket it so
# a result that only holds at one capacity is visible as such.
DEFAULT_CAPACITIES: tuple[float, ...] = (0.005, 0.01, 0.02)


def capacity_metric_name(capacity: float) -> str:
    """Metric key for a review capacity. 0.01 -> 'precision@1pct'."""
    return f"precision@{capacity * 100:g}pct"


def precision_at_capacity(
    y_true: np.ndarray, pred: np.ndarray, capacity: float
) -> float:
    """Fraction of true positives among the top `capacity` share of scores.

    This is what a fraud team gets: the queue holds k alerts, the model fills
    it with its k highest scores, and the number that matters is how many of
    those were worth opening. AUC instead integrates over every threshold,
    including the ones no one will ever operate at.

    Ties are broken by a stable descending sort, so a model that assigns one
    score to a large block of rows gets whatever order the data arrived in
    rather than a favourable one. That is pessimistic and deterministic; a
    random tie-break would add a noise term the harness cannot see.
    """
    n = int(y_true.size)
    k = max(1, int(np.ceil(capacity * n)))
    # Stable sort on the negated score: equal scores keep row order.
    top = np.argsort(-np.asarray(pred, dtype=np.float64), kind="stable")[:k]
    return float(np.sum(y_true[top] > 0) / k)


# Rules for turning |delta| over null features into the accept bar. Compared
# under a pre-registered rule in experiments/band_recall_check.py; the winner
# is the default in HarnessConfig. Kept as a table so an old run can be
# reproduced by name rather than by editing code.
NOISE_ESTIMATORS: dict[str, Any] = {
    "quantile": lambda d, q: float(np.quantile(d, q)),
    "max": lambda d, q: float(np.max(d)),
    "mean_plus_2sd": lambda d, q: float(np.mean(d) + 2.0 * np.std(d, ddof=1)),
    "mean_plus_3sd": lambda d, q: float(np.mean(d) + 3.0 * np.std(d, ddof=1)),
}


@dataclass
class HarnessConfig:
    n_seeds: int = 3
    seed_base: int = 1000
    num_boost_round: int = 200
    subsample_rows: int | None = None
    lgbm_params: dict[str, Any] = field(
        default_factory=lambda: dict(DEFAULT_LGBM_PARAMS)
    )
    runs_dir: str = "runs"
    # Verdict thresholds. min_snr is applied to |delta_mean| / stderr(delta).
    min_snr: float = 2.0
    noise_quantile: float = 0.95

    # How null deltas become the accept bar. Changed from "quantile" to
    # "mean_plus_3sd" on 2026-08-07 by the pre-registered rule in
    # experiments/band_recall_check.py (DESIGN.md item 14).
    #
    # EVERY NUMBER MEASURED BEFORE THAT DATE USED "quantile". The bar moved,
    # so accept decisions moved with it, and results either side of the change
    # are not comparable. Set noise_estimator="quantile" to reproduce an old
    # run; do not mix the two in one comparison.
    #
    # Why: with n_null=8 the sample 0.95 quantile lands near the population's
    # 88th percentile, so the old bar admitted 14.6% of held-out null features
    # on IEEE. mean+3sd admits 3.1%. Measured cost in expected recall over ten
    # held-out oracle seeds: 0.829 -> 0.790, a 4.6% relative loss against a
    # pre-registered allowance of 10%.
    noise_estimator: str = "mean_plus_3sd"
    cache_baseline: bool = True

    # Which metric drives deltas, the noise band and the verdict. "auc" or
    # "precision". Everything in `capacities` is measured either way.
    metric: str = "auc"
    review_capacity: float = 0.01
    capacities: tuple[float, ...] = DEFAULT_CAPACITIES

    def __post_init__(self) -> None:
        if self.metric not in ("auc", "precision"):
            raise ValueError(f"unknown metric {self.metric!r}")
        if self.noise_estimator not in NOISE_ESTIMATORS:
            raise ValueError(
                f"unknown noise_estimator {self.noise_estimator!r}; "
                f"choose from {sorted(NOISE_ESTIMATORS)}"
            )
        self.capacities = tuple(sorted(set(self.capacities) | {self.review_capacity}))
        if not 0.0 < self.review_capacity < 1.0:
            raise ValueError("review_capacity must be a share in (0, 1)")

    @property
    def primary_metric(self) -> str:
        """Name of the metric the accept gate reads."""
        if self.metric == "auc":
            return "auc"
        return capacity_metric_name(self.review_capacity)

    def metric_names(self) -> list[str]:
        return ["auc"] + [capacity_metric_name(c) for c in self.capacities]

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["lgbm_params"] = dict(self.lgbm_params)
        d["capacities"] = list(self.capacities)
        d["primary_metric"] = self.primary_metric
        return d


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _series_to_float(s: pl.Series) -> np.ndarray:
    """Coerce any polars column into a float64 numpy column for LightGBM.

    Strings become categorical physical codes. Those codes are arbitrary
    integers and LightGBM will treat them as ordered, which is a real
    approximation -- but it is applied identically to baseline and treatment,
    and DSL group keys (`combine(...)`) are only ever *used* as keys inside
    aggregations, not fed to the model raw. Nulls become NaN, which LightGBM
    routes natively.
    """
    if s.dtype in (pl.Utf8, pl.String, pl.Categorical, pl.Enum):
        s = s.cast(pl.Categorical).to_physical()
    elif s.dtype == pl.Boolean:
        s = s.cast(pl.Int8)
    arr = s.cast(pl.Float64).to_numpy()
    return np.ascontiguousarray(arr, dtype=np.float64)


def _frame_to_matrix(frame: pl.DataFrame, cols: Sequence[str]) -> np.ndarray:
    if not cols:
        raise ValueError("base matrix needs at least one column")
    return np.column_stack([_series_to_float(frame[c]) for c in cols])


def _hash_array(a: np.ndarray) -> str:
    return hashlib.blake2b(
        np.ascontiguousarray(a).tobytes(), digest_size=16
    ).hexdigest()


# ---------------------------------------------------------------------------
# Harness
# ---------------------------------------------------------------------------


class EvalHarness:
    """Scores one candidate feature against a fixed baseline.

    Lifecycle in a run::

        h = EvalHarness(frame, y, spec, protocol, config)
        h.baseline()                       # once, cached to disk
        band = h.calibrate_noise(n_null=8) # once, per run
        res = h.score_feature(candidate)   # many times
        h.verdict(res, band)
        h.score_holdout(accepted)          # exactly once, at the end
    """

    def __init__(
        self,
        frame: pl.DataFrame,
        y: np.ndarray | pl.Series | Sequence[int],
        spec: DatasetSpec,
        protocol: BaseProtocol | None = None,
        config: HarnessConfig | None = None,
        base_columns: Sequence[str] | None = None,
    ) -> None:
        self.spec = spec
        self.config = config or HarnessConfig()
        self.protocol = protocol or TemporalProtocol()

        y_arr = np.asarray(
            y.to_numpy() if isinstance(y, pl.Series) else y
        ).astype(np.int8)
        if y_arr.size != frame.height:
            raise ValueError("y length does not match frame height")

        # The target must not be reachable from a feature expression. Static
        # validation is supposed to catch that upstream; dropping the column
        # here means a bug upstream cannot turn into a leaked result.
        if spec.target in frame.columns:
            frame = frame.drop(spec.target)

        time_col = spec.time_col
        # Sort ascending by time before anything else. Every temporal op in the
        # DSL (`shift(1).over(...)`) is only backward-looking if the frame is
        # in time order, so this is a correctness precondition, not tidiness.
        if time_col is not None:
            if time_col not in frame.columns:
                raise ValueError(f"time_col {time_col!r} not in frame")
            order = np.argsort(frame[time_col].to_numpy(), kind="stable")
            frame = frame[order]
            y_arr = y_arr[order]

        # Contiguous subsample. A *random* subsample would destroy the density
        # of each group key (a card with 40 transactions becomes a card with 4)
        # and would flatter every velocity/aggregate feature relative to what
        # the full data supports. We take the most recent block: it is the
        # regime a deployed model would face, and it keeps the holdout period
        # intact.
        n_sub = self.config.subsample_rows
        if n_sub is not None and n_sub < frame.height:
            frame = frame[frame.height - n_sub :]
            y_arr = y_arr[y_arr.size - n_sub :]

        self.frame = frame
        self.y = y_arr
        self.time = (
            frame[time_col].to_numpy().astype(np.float64)
            if time_col is not None
            else None
        )
        self.time_col = time_col

        # Base model columns: everything usable per the spec that survived into
        # the frame, unless the caller pinned an explicit list.
        if base_columns is None:
            usable = set(spec.usable_columns())
            base_columns = [c for c in frame.columns if c in usable]
            if not base_columns:
                base_columns = [
                    c for c in frame.columns if c not in (time_col,)
                ]
        self.base_columns = list(base_columns)
        self.base_matrix = _frame_to_matrix(frame, self.base_columns)

        self.folds: list[Fold] = self.protocol.make_folds(
            time=self.time, y=self.y
        )
        self.seeds: list[int] = [
            self.config.seed_base + i for i in range(self.config.n_seeds)
        ]

        self._baseline_all: dict[tuple[int, int], dict[str, float]] | None = None
        self._noise_band: float | None = None
        self._noise_band_ci: tuple[float, float] = (float("nan"), float("nan"))
        self._noise_deltas: list[float] = []
        self.n_fits: int = 0
        self.total_fit_seconds: float = 0.0

    # -- identity / caching -------------------------------------------------

    def fingerprint(self) -> str:
        """Everything the baseline depends on, hashed.

        Includes the actual matrix bytes: a stale cache that silently answers
        for a different subsample is worse than no cache at all.
        """
        payload = json.dumps(
            {
                "dataset": self.spec.name,
                "target": self.spec.target,
                "base_columns": self.base_columns,
                "n_rows": int(self.frame.height),
                "protocol": self.protocol.describe(),
                "folds": [f.describe() for f in self.folds],
                "seeds": self.seeds,
                "params": self.config.lgbm_params,
                "rounds": self.config.num_boost_round,
                "X": _hash_array(self.base_matrix),
                "y": _hash_array(self.y),
            },
            sort_keys=True,
            default=str,
        )
        return hashlib.sha1(payload.encode()).hexdigest()[:16]

    def _baseline_path(self) -> Path:
        d = Path(self.config.runs_dir) / "baseline_cache"
        return d / f"{self.fingerprint()}.json"

    # -- fitting ------------------------------------------------------------

    def _score_predictions(
        self, y_true: np.ndarray, pred: np.ndarray
    ) -> dict[str, float]:
        """Every metric, from one set of predictions.

        Scoring is microseconds against a fit measured in seconds, so there is
        no reason to compute only the metric currently selected. Carrying all
        of them is what lets a run be read as AUC and as precision at capacity
        without being run twice, and it keeps the baseline cache valid when
        `config.metric` changes.
        """
        from sklearn.metrics import roc_auc_score

        out = {"auc": float(roc_auc_score(y_true, pred))}
        for cap in self.config.capacities:
            out[capacity_metric_name(cap)] = precision_at_capacity(y_true, pred, cap)
        return out

    def _fit_metrics(
        self, X: np.ndarray, fold: Fold, seed: int
    ) -> dict[str, float]:
        """Fit on fold.train_idx, score every metric on fold.val_idx.

        All four LightGBM RNG streams are pinned to the same `seed` so that the
        only thing distinguishing a baseline fit from its paired treatment fit
        is the width of X.
        """
        import lightgbm as lgb

        params = dict(self.config.lgbm_params)
        params.update(
            {
                "seed": seed,
                "bagging_seed": seed,
                "feature_fraction_seed": seed,
                "data_random_seed": seed,
                "extra_seed": seed,
                "objective": params.get("objective", "binary"),
            }
        )

        tr, va = fold.train_idx, fold.val_idx
        dtrain = lgb.Dataset(
            X[tr], label=self.y[tr], free_raw_data=False, params=params
        )
        t0 = _time.perf_counter()
        booster = lgb.train(
            params, dtrain, num_boost_round=self.config.num_boost_round
        )
        pred = booster.predict(X[va])
        self.n_fits += 1
        self.total_fit_seconds += _time.perf_counter() - t0
        return self._score_predictions(self.y[va], pred)

    # -- baseline -----------------------------------------------------------

    def baseline_all(self, force: bool = False) -> dict[tuple[int, int], dict[str, float]]:
        """Fit the base model on every (fold, seed) exactly once.

        Cached on the instance and, keyed by `fingerprint()`, to disk. Returns
        {(fold_index, seed): {metric: value}}.

        The fingerprint deliberately does not include `config.metric` or the
        capacities: those change how a fit is *read*, not how it is *made*.
        Switching the accept gate from AUC to precision must not silently
        refit a baseline that is already on disk, or the two readings stop
        being comparable. A cache written by an older single-metric version is
        treated as a miss rather than upgraded, since the fits it recorded
        cannot produce the precision numbers after the fact.
        """
        if self._baseline_all is not None and not force:
            return self._baseline_all

        path = self._baseline_path()
        if self.config.cache_baseline and not force and path.exists():
            raw = json.loads(path.read_text())
            cached = raw.get("scores", {})
            wanted = set(self.config.metric_names())
            usable = cached and all(
                isinstance(v, dict) and wanted <= set(v) for v in cached.values()
            )
            if usable:
                self._baseline_all = {
                    (int(k.split("|")[0]), int(k.split("|")[1])): {
                        m: float(x) for m, x in v.items()
                    }
                    for k, v in cached.items()
                }
                return self._baseline_all

        scores: dict[tuple[int, int], dict[str, float]] = {}
        for fold in self.folds:
            for seed in self.seeds:
                scores[(fold.index, seed)] = self._fit_metrics(
                    self.base_matrix, fold, seed
                )
        self._baseline_all = scores

        if self.config.cache_baseline:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                json.dumps(
                    {
                        "fingerprint": self.fingerprint(),
                        "dataset": self.spec.name,
                        "base_columns": self.base_columns,
                        "protocol": self.protocol.describe(),
                        "config": self.config.to_dict(),
                        "scores": {
                            f"{f}|{s}": v for (f, s), v in scores.items()
                        },
                        "mean": {
                            m: float(np.mean([v[m] for v in scores.values()]))
                            for m in self.config.metric_names()
                        },
                    },
                    indent=2,
                    default=str,
                )
            )
        return self._baseline_all

    def baseline(self, force: bool = False) -> dict[tuple[int, int], float]:
        """The baseline reduced to the metric currently driving the gate."""
        m = self.config.primary_metric
        return {k: v[m] for k, v in self.baseline_all(force=force).items()}

    @property
    def baseline_mean(self) -> float:
        return float(np.mean(list(self.baseline().values())))

    # -- candidate scoring --------------------------------------------------

    def compile_candidate(
        self, candidate: FeatureCandidate | str
    ) -> np.ndarray:
        """Evaluate a candidate expression over the whole prepared frame.

        Note the honest caveat: the transform is computed over the full frame,
        so a non-causal aggregate (`mean_by`) sees rows that fall in the
        validation block. That matches how these features are built in
        practice and is what the temporal-leakage checker in `afd.validate` is
        for; the purged folds here protect the *model fit*, not the transform.
        Nothing in this file silently repairs a leaky expression.
        """
        expr = candidate if isinstance(candidate, str) else candidate.expr
        pl_expr = compile_expr(expr, set(self.frame.columns), self.time_col)
        out = self.frame.select(pl_expr.alias("__cand__"))["__cand__"]
        if out.len() != self.frame.height:
            raise ValueError(
                f"expression {expr!r} produced {out.len()} rows, expected "
                f"{self.frame.height}: aggregations must be windowed (`.over`)"
            )
        return _series_to_float(out)

    def score_feature(
        self,
        candidate: FeatureCandidate | str,
        values: np.ndarray | None = None,
    ) -> EvalResult:
        """Paired baseline-vs-treatment scoring over every (fold, seed).

        `values` lets a caller supply a precomputed column (used by
        `calibrate_noise`, whose null features are not expressible in the DSL).
        """
        base_scores = self.baseline_all()
        primary = self.config.primary_metric
        col = (
            self.compile_candidate(candidate)
            if values is None
            else np.asarray(values, dtype=np.float64)
        )
        if col.size != self.frame.height:
            raise ValueError("candidate column length mismatch")

        # Appended last, so every base column keeps its LightGBM feature index.
        aug = np.column_stack([self.base_matrix, col])

        t0 = _time.perf_counter()
        fold_scores: list[FoldScore] = []
        for fold in self.folds:
            for seed in self.seeds:
                with_feat = self._fit_metrics(aug, fold, seed)
                base = base_scores[(fold.index, seed)]
                fold_scores.append(
                    FoldScore(
                        fold=fold.index,
                        seed=seed,
                        baseline=base[primary],
                        with_feature=with_feat[primary],
                        baseline_metrics=dict(base),
                        with_feature_metrics=dict(with_feat),
                    )
                )
        elapsed = _time.perf_counter() - t0

        deltas = np.array([fs.delta for fs in fold_scores], dtype=np.float64)
        result = EvalResult(
            metric=primary,
            n_folds=len(self.folds),
            n_seeds=len(self.seeds),
            baseline_mean=float(np.mean([fs.baseline for fs in fold_scores])),
            with_feature_mean=float(
                np.mean([fs.with_feature for fs in fold_scores])
            ),
            delta_mean=float(np.mean(deltas)),
            # ddof=1: these folds are a sample of the possible splits, not the
            # population. With one measurement the std is 0 and snr collapses
            # to 0, which correctly reads as "no evidence" rather than
            # "infinite confidence".
            delta_std=float(np.std(deltas, ddof=1)) if deltas.size > 1 else 0.0,
            fold_scores=fold_scores,
            fit_seconds=elapsed,
        )
        if self._noise_band is not None:
            result.noise_band = self._noise_band
            result.verdict = self.verdict(result, self._noise_band)
        if not isinstance(candidate, str):
            candidate.evaluation = result
        return result

    # -- noise calibration --------------------------------------------------

    def _null_columns(self, n_null: int, seed: int = 7) -> list[tuple[str, np.ndarray]]:
        """Build worthless columns that look structurally like real candidates.

        Three shapes, cycled, because the noise a feature injects depends on
        its shape: a high-cardinality float gives a tree many split points to
        overfit, a coarse group statistic gives few. Calibrating on Gaussian
        noise alone would under-estimate the band for aggregate features, which
        is precisely the family the planner proposes most.
        """
        rng = np.random.default_rng(seed)
        n = self.frame.height
        cand_cols = [c for c in self.base_columns] or list(self.frame.columns)
        key_cols = [c for c in self.frame.columns if c != self.time_col]
        out: list[tuple[str, np.ndarray]] = []
        for i in range(n_null):
            kind = i % 3
            if kind == 0:
                src = cand_cols[i % len(cand_cols)]
                col = _series_to_float(self.frame[src])
                col = col[rng.permutation(n)]
                name = f"null_shuffle({src})#{i}"
            elif kind == 1:
                col = rng.standard_normal(n)
                name = f"null_gauss#{i}"
            else:
                num_src = cand_cols[(i + 1) % len(cand_cols)]
                key_src = key_cols[i % len(key_cols)]
                x = _series_to_float(self.frame[num_src])
                keys = _series_to_float(self.frame[key_src])
                keys = keys[rng.permutation(n)]  # destroys any real grouping
                tmp = pl.DataFrame({"x": x, "g": keys})
                col = _series_to_float(
                    tmp.select(pl.col("x").mean().over("g").alias("m"))["m"]
                )
                name = f"null_mean_by({num_src},shuffled {key_src})#{i}"
            out.append((name, np.asarray(col, dtype=np.float64)))
        return out

    def calibrate_noise(self, n_null: int = 8, seed: int = 7) -> float:
        """Score n_null worthless features; return a high quantile of |delta|.

        This is the number every candidate has to beat. It is measured on the
        same folds, seeds, subsample and model config as the candidates, which
        is the only way it can be comparable to them.

        With n_null=8 the 0.95 quantile is essentially the maximum observed.
        That is intentional: the cost of a false accept (a junk feature entering
        the accepted set and contaminating every later comparison) is much
        higher than the cost of a false reject (one more candidate proposed).

        THE BAR IS ITSELF A MEASUREMENT, AND IT IS NOT A PRECISE ONE. Measured
        on the oracle against a 48-null pool (experiments/noise_band_check.py):
        at n_null=8 the band has a **coefficient of variation of 0.21** and a
        95% interval spanning a factor of 2.5, and it admits **14.6% of
        held-out null features**. "0.95 quantile" names the estimator, not the
        false-accept rate -- with 8 draws the sample 0.95 quantile sits near the
        88th percentile of the population, so roughly one worthless feature in
        seven clears it.

        Two consequences, neither of which changes the gate:

        - `band_ci` is now reported beside the band, so no reader has to assume
          the bar is exact. It is a bootstrap over the same 8 deltas, which
          understates the true spread -- resampling 8 points cannot recover a
          tail it never saw. Treat it as a lower bound and the 0.21 CV above as
          the better estimate.
        - Changing the estimator is indicated and is deliberately NOT done here.
          Picking the rule that looks best on oracle numbers already seen is the
          outer-loop selection effect this framework exists to prevent. It needs
          its own pre-registration on a held-out configuration; DESIGN.md item 7
          carries the candidates and the measured trade-off.
        """
        self.baseline()
        deltas: list[float] = []
        self.noise_detail: list[dict[str, Any]] = []
        for name, col in self._null_columns(n_null, seed=seed):
            res = self.score_feature(name, values=col)
            deltas.append(abs(res.delta_mean))
            self.noise_detail.append(
                {
                    "name": name,
                    "delta_mean": res.delta_mean,
                    "delta_std": res.delta_std,
                    "snr": res.snr,
                }
            )
        estimator = NOISE_ESTIMATORS[self.config.noise_estimator]
        band = float(estimator(deltas, self.config.noise_quantile))
        self._noise_deltas = deltas
        self._noise_band = band
        self._noise_band_ci = self._band_interval(deltas)
        return band

    def _band_interval(self, deltas: list[float]) -> tuple[float, float]:
        """Bootstrap 95% interval for the band. No extra model fits.

        Understates the spread, for a reason worth stating rather than hiding:
        a bootstrap resamples the 8 deltas it was given, so it can only see the
        tail those 8 happened to contain. Against a 48-null pool the true CV is
        0.21; this will usually report less. It is here so the bar stops
        looking like a constant, not so it can be quoted as the bar's error.
        """
        if len(deltas) < 2:
            return (float("nan"), float("nan"))
        rng = np.random.default_rng(0)
        arr = np.asarray(deltas)
        draws = rng.choice(len(arr), size=(2000, len(arr)), replace=True)
        estimator = NOISE_ESTIMATORS[self.config.noise_estimator]
        bars = np.array(
            [estimator(row, self.config.noise_quantile) for row in arr[draws]]
        )
        lo, hi = np.percentile(bars, [2.5, 97.5])
        return (float(lo), float(hi))

    @property
    def noise_band_ci(self) -> tuple[float, float]:
        if self._noise_band is None:
            raise RuntimeError("call calibrate_noise() before reading the band")
        return self._noise_band_ci

    @property
    def noise_band(self) -> float:
        if self._noise_band is None:
            raise RuntimeError("call calibrate_noise() before reading the band")
        return self._noise_band

    # -- verdict ------------------------------------------------------------

    def verdict(self, result: EvalResult, noise_band: float | None = None) -> Verdict:
        """Map a measured delta onto the contracts.Verdict enum.

        Rule, in order:

          |delta| <= noise_band            -> NEUTRAL
          delta >  noise_band, snr > 2     -> STRONG
          delta >  noise_band, snr <= 2    -> WEAK
          delta < -noise_band, snr > 2     -> HARMFUL
          otherwise                        -> NEUTRAL

        Deviation from the sketch in contracts.py worth stating: that comment
        reads WEAK as "positive but inside the noise band". Applied literally,
        roughly half of all pure-noise features land WEAK, since a null delta is
        positive half the time -- which makes the calibration pointless. Here
        the band gates *everything*: inside it, a result is by construction
        indistinguishable from junk measured on these exact folds, so it is
        NEUTRAL. WEAK is reserved for "cleared the junk band on the mean, but
        not consistently enough across folds to bank on".
        """
        band = self._noise_band if noise_band is None else noise_band
        if band is None:
            raise RuntimeError("no noise band available; calibrate first")
        result.noise_band = float(band)
        d, snr = result.delta_mean, result.snr
        if abs(d) <= band:
            v = Verdict.NEUTRAL
        elif d > 0:
            v = Verdict.STRONG if snr > self.config.min_snr else Verdict.WEAK
        else:
            v = Verdict.HARMFUL if snr > self.config.min_snr else Verdict.NEUTRAL
        result.verdict = v
        return v

    # -- holdout ------------------------------------------------------------

    def score_holdout(
        self, candidates: Iterable[FeatureCandidate | str]
    ) -> dict[str, Any]:
        """Fit base vs base+accepted on the untouched terminal period, once.

        Delegates the single-use guard to the protocol object, which raises
        HoldoutExhausted on a second call. Returns the honest final delta; the
        validation deltas above it are selection statistics and should never be
        quoted as the result of a run.
        """
        fold = self.protocol.take_holdout(time=self.time, y=self.y)

        cols, names, exprs = [], [], []
        for c in candidates:
            names.append(c if isinstance(c, str) else (c.name or c.expr))
            exprs.append(c if isinstance(c, str) else c.expr)
            cols.append(self.compile_candidate(c))

        # Causality audit of the holdout number itself.
        #
        # Grouped aggregations are materialised over the whole frame, holdout
        # rows included, so a feature like mean_by(amt, card1) carries
        # information from the period it is about to be scored on. The
        # framework already has a detector for this and previously applied it
        # only to validation folds -- that is, everywhere except the one
        # number it asks the reader to trust.
        #
        # This does not make the holdout causal. It makes the contamination
        # visible and quantified, so the number is never quoted without it.
        contamination = self._audit_holdout_causality(exprs, cols)

        aug = (
            np.column_stack([self.base_matrix, *cols]) if cols else self.base_matrix
        )

        base_by_seed, feat_by_seed = {}, {}
        for seed in self.seeds:
            base_by_seed[seed] = self._fit_metrics(self.base_matrix, fold, seed)
            feat_by_seed[seed] = self._fit_metrics(aug, fold, seed)

        def mean_of(d: dict[int, dict[str, float]], metric: str) -> float:
            return float(np.mean([v[metric] for v in d.values()]))

        # The holdout is scored once, so it is scored on everything. Reporting
        # only the gate metric would mean a later question about the other one
        # could not be answered without a second holdout use, which the
        # protocol correctly refuses.
        metrics = {
            m: {
                "baseline": mean_of(base_by_seed, m),
                "with_features": mean_of(feat_by_seed, m),
                "delta": mean_of(feat_by_seed, m) - mean_of(base_by_seed, m),
            }
            for m in self.config.metric_names()
        }
        primary = self.config.primary_metric
        return {
            "n_features": len(cols),
            "features": names,
            "n_train": fold.n_train,
            "n_holdout": fold.n_val,
            "metric": primary,
            # Kept under their original names: AUC is reported whatever the
            # gate metric is, so every run in DESIGN.md stays comparable to
            # every run recorded before the gate became configurable.
            "baseline_auc": metrics["auc"]["baseline"],
            "with_features_auc": metrics["auc"]["with_features"],
            "holdout_delta": metrics[primary]["delta"],
            "metrics": metrics,
            "causality": contamination,
            "per_seed": {
                str(s): {
                    "baseline": base_by_seed[s][primary],
                    "with_features": feat_by_seed[s][primary],
                    "delta": feat_by_seed[s][primary] - base_by_seed[s][primary],
                    "all_metrics": {
                        m: {
                            "baseline": base_by_seed[s][m],
                            "with_features": feat_by_seed[s][m],
                        }
                        for m in self.config.metric_names()
                    },
                }
                for s in self.seeds
            },
            "holdout_window": fold.meta,
        }

    def _audit_holdout_causality(
        self, exprs: list[str], cols: list[np.ndarray]
    ) -> dict[str, Any]:
        """Report, per feature, whether it depends on rows later in time.

        Reuses `validate.leakage.future_information_test` rather than defining
        a second notion of causality: two definitions would eventually
        disagree, and the disagreement would surface as an argument about
        which number was real.

        Severity is reported, never enforced. Full-frame aggregation is the
        convention on IEEE-CIS and rejecting it here would put this framework
        out of step with every published result on the dataset. The position
        taken is that the practice is acceptable and hiding it is not.
        """
        out: dict[str, Any] = {
            "note": (
                "Grouped aggregations are computed over the full frame, so a "
                "non-causal feature has seen the holdout period. The holdout "
                "delta is optimistic by an unmeasured amount when "
                "any_non_causal is true."
            ),
            "any_non_causal": False,
            "features": [],
        }
        if self.time is None or not exprs:
            out["note"] = "No time column; causality test not applicable."
            return out
        try:
            from ..validate.leakage import future_information_test
        except Exception as e:  # pragma: no cover
            out["note"] = f"causality test unavailable: {e}"
            return out

        for expr, col in zip(exprs, cols):
            try:
                r = future_information_test(
                    expr,
                    self.frame,
                    self.spec,
                    full_column=pl.Series(values=col),
                )
                entry = {
                    "expr": expr,
                    "severity": r.get("severity"),
                    "max_frac_changed": r.get("max_frac_changed"),
                }
                if r.get("severity") != "ok":
                    out["any_non_causal"] = True
            except Exception as e:
                entry = {"expr": expr, "severity": "error", "error": str(e)[:200]}
            out["features"].append(entry)
        return out

    # -- reporting ----------------------------------------------------------

    def manifest(self) -> dict[str, Any]:
        """Everything a reviewer needs to reproduce a run's numbers."""
        return {
            "dataset": self.spec.name,
            "target": self.spec.target,
            "n_rows": int(self.frame.height),
            "positive_rate": float(self.y.mean()),
            "base_columns": self.base_columns,
            "time_col": self.time_col,
            "time_range": (
                [float(self.time.min()), float(self.time.max())]
                if self.time is not None
                else None
            ),
            "protocol": self.protocol.describe(),
            "folds": [f.describe() for f in self.folds],
            "seeds": self.seeds,
            "config": self.config.to_dict(),
            "fingerprint": self.fingerprint(),
            "metric": self.config.primary_metric,
            "metrics_scored": self.config.metric_names(),
            "noise_band": self._noise_band,
            "n_fits": self.n_fits,
            "total_fit_seconds": self.total_fit_seconds,
        }
