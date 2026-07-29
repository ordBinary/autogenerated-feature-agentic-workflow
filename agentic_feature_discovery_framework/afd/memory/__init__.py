"""Append-only feature memory: dedup, learn-from-failure, anti-collapse summary.

Public API:
    MemoryStore              -- afd.memory.store
    summarize_for_planner    -- afd.memory.summarize
    diversity_report         -- afd.memory.summarize
    suggest_underexplored    -- afd.memory.summarize
"""

from __future__ import annotations

from .store import DEFAULT_STORE_DIR, STREAMS, MemoryStore
from .summarize import diversity_report, suggest_underexplored, summarize_for_planner

__all__ = [
    "MemoryStore",
    "DEFAULT_STORE_DIR",
    "STREAMS",
    "summarize_for_planner",
    "diversity_report",
    "suggest_underexplored",
]
