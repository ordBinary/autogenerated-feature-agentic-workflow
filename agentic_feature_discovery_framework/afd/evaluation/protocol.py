"""Splitting policy for the discovery loop.

Two jobs, both about not lying to ourselves:

1. Produce validation folds that a *backward-looking* feature cannot cheat.
   The loop is allowed to propose features like `time_since_prev_by(...)`
   whose value at row i depends on rows before i. If a training row sits
   immediately before a validation row, the two share a window and the model
   sees a smeared copy of the validation target neighbourhood. A purge gap
   between train end and validation start removes that overlap. One day is
   the default because it comfortably exceeds the horizon of every window op
   in `afd.dsl`.

2. Hold back a period that the loop is only permitted to touch once. The
   search loop optimises against validation by construction -- after fifty
   candidates, validation AUC is a selection statistic, not an estimate. The
   holdout is the only number that survives that. The guard is in code
   (`holdout_uses`) rather than in a README because a convention that costs
   nothing to break will be broken.

Everything here returns integer index arrays into the caller's frame and is
deterministic given a seed. No model, no metric, no data -- only indices.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

DAY_SECONDS = 86_400


class HoldoutExhausted(RuntimeError):
    """Raised when the holdout period is requested more than once per run.

    This is not a recoverable condition. If you hit it, the correct response is
    to start a new run, not to reset the counter -- the second look is exactly
    the thing that turns an honest estimate into a selected one.
    """


class ArmSetMismatch(RuntimeError):
    """Raised when the arms scored are not the arms that were declared.

    A baseline comparison scores several arms on one holdout. The danger is not
    the second `take_holdout` call -- that is already blocked -- it is running
    afd, reading its number, and *then* deciding to add OpenFE. Every arm is
    scored once, every rule is obeyed, and the comparison is still selected,
    because the arm set was chosen with a result in hand.

    So the arm names are fixed before the fold is handed over, and the runner
    must report back the same set. Adding, dropping or renaming one raises.
    """


@dataclass(eq=False)
class Fold:
    """One train/validate index pair.

    `meta` carries the time boundaries for temporal folds so a run manifest can
    show *when* each fold was, which is the first thing anyone asks when a fold
    looks anomalous.
    """

    index: int
    train_idx: np.ndarray
    val_idx: np.ndarray
    meta: dict[str, Any]

    @property
    def n_train(self) -> int:
        return int(self.train_idx.size)

    @property
    def n_val(self) -> int:
        return int(self.val_idx.size)

    def describe(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "n_train": self.n_train,
            "n_val": self.n_val,
            **self.meta,
        }


class BaseProtocol:
    """Shared holdout bookkeeping. Subclasses implement the splitting rule."""

    def __init__(self) -> None:
        self.holdout_uses: int = 0
        # Arm names declared by `take_holdout_for`. None for an ordinary
        # single-arm run, which is every run the CLI makes.
        self.declared_arms: tuple[str, ...] | None = None

    # -- subclass contract --------------------------------------------------

    def make_folds(
        self, time: np.ndarray | None = None, y: np.ndarray | None = None
    ) -> list[Fold]:
        raise NotImplementedError

    def _build_holdout(
        self, time: np.ndarray | None, y: np.ndarray | None
    ) -> Fold:
        raise NotImplementedError

    def describe(self) -> dict[str, Any]:
        raise NotImplementedError

    # -- holdout ------------------------------------------------------------

    def peek_holdout(
        self, time: np.ndarray | None = None, y: np.ndarray | None = None
    ) -> Fold:
        """Return the holdout split WITHOUT consuming the single use.

        Exists so that the harness can report holdout sizes in a manifest, and
        so tests can inspect the geometry. It deliberately does not touch
        `holdout_uses`; nothing that computes a metric may call it.
        """
        return self._build_holdout(time, y)

    def take_holdout(
        self, time: np.ndarray | None = None, y: np.ndarray | None = None
    ) -> Fold:
        """Consume the one permitted look at the holdout period.

        Raises HoldoutExhausted on the second call for the lifetime of this
        object.
        """
        if self.holdout_uses >= 1:
            raise HoldoutExhausted(
                f"holdout already scored {self.holdout_uses}x in this run; "
                "a second look makes the estimate a selected one. Start a new "
                "run (new protocol object) if you genuinely need another."
            )
        fold = self._build_holdout(time, y)
        self.holdout_uses += 1
        return fold

    def take_holdout_for(
        self,
        arms: Sequence[str],
        time: np.ndarray | None = None,
        y: np.ndarray | None = None,
    ) -> Fold:
        """Consume the single holdout use on behalf of a DECLARED set of arms.

        For baseline comparisons (DESIGN.md item 11), where several feature
        generators are scored against each other on one holdout. The single-use
        counter still applies -- one call, for all arms at once.

        Declaring the arms here is the part that matters. `take_holdout` alone
        does not stop the failure this guards: score afd, look at the number,
        decide to add OpenFE, hand the second arm a fresh protocol object. Every
        individual rule is kept and the comparison is still chosen after the
        fact. Pinning the names before the fold is served makes that impossible
        to do quietly, and `confirm_arms` makes it impossible to do at all.
        """
        names = tuple(sorted(set(arms)))
        if len(names) < 2:
            raise ValueError("a comparison needs at least two arms")
        fold = self.take_holdout(time, y)
        self.declared_arms = names
        return fold

    def confirm_arms(self, scored: Sequence[str]) -> None:
        """Assert the arms actually scored are the arms declared. Raises if not.

        Call this after scoring and before reporting. It is the enforcement
        half of `take_holdout_for`: without it the declaration is a comment.
        """
        if self.declared_arms is None:
            raise ArmSetMismatch(
                "no arms were declared; call take_holdout_for() before scoring"
            )
        got = tuple(sorted(set(scored)))
        if got != self.declared_arms:
            raise ArmSetMismatch(
                f"declared arms {self.declared_arms} but scored {got}. "
                "The arm set must be fixed before the holdout is served; "
                "changing it after a result is visible is selection."
            )


# ---------------------------------------------------------------------------
# Temporal
# ---------------------------------------------------------------------------


class TemporalProtocol(BaseProtocol):
    """Purged forward-chaining folds plus a terminal holdout period.

    Layout over the time axis (left = oldest):

        |<---------------- development ---------------->|<-- holdout -->|
        [   b0   |  b1  |  b2  |  b3  |  b4  ]
          train ->| val |                                  fold 0
          train ------->| val |                            fold 1
          train --------------->| val |                    fold 2
          train ---------------------->| val |             fold 3

    with a `purge_seconds` gap chopped off the end of every train block.

    Boundaries are placed at row quantiles of the time axis rather than at even
    time intervals: IEEE-CIS transaction volume is far from uniform over the
    182 days, and even time blocks would give folds with wildly different row
    counts and therefore incomparable AUC variance.
    """

    def __init__(
        self,
        n_folds: int = 3,
        purge_seconds: float = DAY_SECONDS,
        holdout_frac: float = 0.2,
        min_train_frac: float = 0.10,
        seed: int = 0,
    ) -> None:
        super().__init__()
        if n_folds < 1:
            raise ValueError("n_folds must be >= 1")
        if not 0.0 < holdout_frac < 1.0:
            raise ValueError("holdout_frac must be in (0, 1)")
        self.n_folds = n_folds
        self.purge_seconds = float(purge_seconds)
        self.holdout_frac = float(holdout_frac)
        self.min_train_frac = float(min_train_frac)
        self.seed = int(seed)  # unused for splitting; recorded for the manifest

    # -- internals ----------------------------------------------------------

    @staticmethod
    def _as_time(time: np.ndarray | None) -> np.ndarray:
        if time is None:
            raise ValueError("TemporalProtocol requires a time array")
        t = np.asarray(time, dtype=np.float64)
        if t.ndim != 1:
            raise ValueError("time must be 1-D")
        if np.isnan(t).any():
            raise ValueError("time contains nulls; a row with no timestamp "
                             "cannot be placed on either side of a boundary")
        return t

    def _dev_boundary(self, t: np.ndarray) -> float:
        """Time at which the holdout period starts."""
        return float(np.quantile(t, 1.0 - self.holdout_frac))

    # -- folds --------------------------------------------------------------

    def make_folds(
        self, time: np.ndarray | None = None, y: np.ndarray | None = None
    ) -> list[Fold]:
        t = self._as_time(time)
        n = t.size
        holdout_start = self._dev_boundary(t)
        dev_mask = t < holdout_start
        dev_t = t[dev_mask]
        if dev_t.size == 0:
            raise ValueError("no development rows before the holdout boundary")

        # n_folds validation blocks plus one leading block that is train-only,
        # so that fold 0 has something to train on.
        qs = np.linspace(0.0, 1.0, self.n_folds + 2)[1:]
        bounds = [float(np.quantile(dev_t, q)) for q in qs]

        folds: list[Fold] = []
        for k in range(self.n_folds):
            val_start = bounds[k]
            val_end = bounds[k + 1] if k + 1 < len(bounds) else holdout_start
            # Last validation block runs up to the holdout boundary so no dev
            # rows are silently discarded.
            if k == self.n_folds - 1:
                val_end = holdout_start
            train_end = val_start - self.purge_seconds

            train_idx = np.flatnonzero(t < train_end)
            val_idx = np.flatnonzero((t >= val_start) & (t < val_end))

            if train_idx.size < max(1, int(self.min_train_frac * n)):
                raise ValueError(
                    f"fold {k}: only {train_idx.size} training rows after "
                    f"purging {self.purge_seconds:.0f}s. Either the frame is "
                    "too short in time or purge_seconds is too large."
                )
            if val_idx.size == 0:
                raise ValueError(f"fold {k}: empty validation block")
            if y is not None:
                yv = np.asarray(y)[val_idx]
                if np.unique(yv).size < 2:
                    raise ValueError(
                        f"fold {k}: validation block has a single class; "
                        "AUC is undefined. Reduce n_folds or widen the sample."
                    )

            folds.append(
                Fold(
                    index=k,
                    train_idx=train_idx,
                    val_idx=val_idx,
                    meta={
                        "train_end": train_end,
                        "val_start": val_start,
                        "val_end": val_end,
                        "purge_seconds": self.purge_seconds,
                    },
                )
            )
        return folds

    def _build_holdout(
        self, time: np.ndarray | None, y: np.ndarray | None
    ) -> Fold:
        t = self._as_time(time)
        holdout_start = self._dev_boundary(t)
        train_end = holdout_start - self.purge_seconds
        train_idx = np.flatnonzero(t < train_end)
        val_idx = np.flatnonzero(t >= holdout_start)
        if train_idx.size == 0 or val_idx.size == 0:
            raise ValueError("degenerate holdout split")
        return Fold(
            index=-1,
            train_idx=train_idx,
            val_idx=val_idx,
            meta={
                "train_end": train_end,
                "val_start": holdout_start,
                "val_end": float(t.max()) + 1.0,
                "purge_seconds": self.purge_seconds,
                "holdout": True,
            },
        )

    def describe(self) -> dict[str, Any]:
        return {
            "protocol": "TemporalProtocol",
            "n_folds": self.n_folds,
            "purge_seconds": self.purge_seconds,
            "holdout_frac": self.holdout_frac,
            "min_train_frac": self.min_train_frac,
            "seed": self.seed,
            "holdout_uses": self.holdout_uses,
        }


# ---------------------------------------------------------------------------
# Random / stratified
# ---------------------------------------------------------------------------


class RandomProtocol(BaseProtocol):
    """Stratified K-fold, for datasets with no meaningful time axis.

    Included so the harness is not silently tied to IEEE-CIS, but note that on
    a temporal dataset this protocol *will* report better deltas than
    TemporalProtocol for exactly the wrong reason: random folds let a group
    aggregate see the future. Never select it for a frame whose DatasetSpec
    carries a time_col.
    """

    def __init__(
        self,
        n_folds: int = 3,
        holdout_frac: float = 0.2,
        seed: int = 0,
    ) -> None:
        super().__init__()
        if n_folds < 2:
            raise ValueError("stratified K-fold needs n_folds >= 2")
        if not 0.0 < holdout_frac < 1.0:
            raise ValueError("holdout_frac must be in (0, 1)")
        self.n_folds = n_folds
        self.holdout_frac = float(holdout_frac)
        self.seed = int(seed)

    # -- internals ----------------------------------------------------------

    def _holdout_mask(self, y: np.ndarray) -> np.ndarray:
        """Deterministic stratified holdout mask.

        Hand-rolled rather than StratifiedShuffleSplit so that the mask depends
        only on (y, seed, holdout_frac) and not on a scikit-learn version's
        internal shuffling.
        """
        y = np.asarray(y)
        mask = np.zeros(y.size, dtype=bool)
        for cls in np.unique(y):
            idx = np.flatnonzero(y == cls)
            rng = np.random.default_rng([self.seed, int(cls)])
            perm = rng.permutation(idx.size)
            n_hold = int(round(self.holdout_frac * idx.size))
            n_hold = min(max(n_hold, 1), idx.size - 1)
            mask[idx[perm[:n_hold]]] = True
        return mask

    def make_folds(
        self, time: np.ndarray | None = None, y: np.ndarray | None = None
    ) -> list[Fold]:
        if y is None:
            raise ValueError("RandomProtocol requires y for stratification")
        from sklearn.model_selection import StratifiedKFold

        y = np.asarray(y)
        hold = self._holdout_mask(y)
        dev = np.flatnonzero(~hold)
        skf = StratifiedKFold(
            n_splits=self.n_folds, shuffle=True, random_state=self.seed
        )
        folds = []
        for k, (tr, va) in enumerate(skf.split(dev, y[dev])):
            folds.append(
                Fold(
                    index=k,
                    train_idx=dev[tr],
                    val_idx=dev[va],
                    meta={"stratified": True},
                )
            )
        return folds

    def _build_holdout(
        self, time: np.ndarray | None, y: np.ndarray | None
    ) -> Fold:
        if y is None:
            raise ValueError("RandomProtocol requires y for stratification")
        y = np.asarray(y)
        hold = self._holdout_mask(y)
        return Fold(
            index=-1,
            train_idx=np.flatnonzero(~hold),
            val_idx=np.flatnonzero(hold),
            meta={"stratified": True, "holdout": True},
        )

    def describe(self) -> dict[str, Any]:
        return {
            "protocol": "RandomProtocol",
            "n_folds": self.n_folds,
            "holdout_frac": self.holdout_frac,
            "seed": self.seed,
            "holdout_uses": self.holdout_uses,
        }


def protocol_for(spec: Any, **kwargs: Any) -> BaseProtocol:
    """Pick the protocol a DatasetSpec implies.

    Single place where the temporal/non-temporal decision is made, so no caller
    has to remember the rule.
    """
    if getattr(spec, "is_temporal", False):
        return TemporalProtocol(**kwargs)
    kwargs.pop("purge_seconds", None)
    kwargs.pop("min_train_frac", None)
    return RandomProtocol(**kwargs)
