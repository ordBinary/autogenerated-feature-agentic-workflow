"""Evaluation harness: splitting policy and paired scorer.

The rest of the loop should import from here rather than reaching into the
submodules, so that the surface the orchestrator depends on stays small.
"""

from afd.evaluation.harness import (
    DEFAULT_LGBM_PARAMS,
    EvalHarness,
    HarnessConfig,
)
from afd.evaluation.protocol import (
    BaseProtocol,
    Fold,
    HoldoutExhausted,
    RandomProtocol,
    TemporalProtocol,
    protocol_for,
)

__all__ = [
    "BaseProtocol",
    "DEFAULT_LGBM_PARAMS",
    "EvalHarness",
    "Fold",
    "HarnessConfig",
    "HoldoutExhausted",
    "RandomProtocol",
    "TemporalProtocol",
    "protocol_for",
]
