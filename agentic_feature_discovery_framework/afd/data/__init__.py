"""Data layer: schema inference, the IEEE-CIS loader, and the synthetic oracle.

    schema.py      infer_spec()  -- turns a raw frame into a DatasetSpec
    ieee.py        load_ieee()   -- loads/joins/caches the real IEEE-CIS data
    synthetic.py   make_synthetic() -- planted-signal dataset + recovery_report()

Nothing in this package computes a target-conditioned statistic on real data.
See schema.py for why that matters.
"""

from __future__ import annotations

from afd.data.schema import infer_spec
from afd.data.ieee import load_ieee
from afd.data.synthetic import GroundTruthFeature, make_synthetic, recovery_report

__all__ = [
    "infer_spec",
    "load_ieee",
    "make_synthetic",
    "GroundTruthFeature",
    "recovery_report",
]
