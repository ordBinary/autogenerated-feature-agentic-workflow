"""Append-only memory store for the feature-discovery loop.

The previous design (three flat JSON arrays, one of them literally storing
bare failed feature *names*) had three defects this module exists to fix:

  (a) No dedup key -> the loop rediscovers and re-evaluates the same feature
      forever, burning its evaluation budget on repeats.
  (b) Failures with no traceback/reason -> the highest-value learning signal
      in the system (why something died) was thrown away.
  (c) No structural separation between "worked" and "didn't work" -> nothing
      stopped a naive consumer from feeding only successes back to the
      planner, which is the direct cause of mode collapse (see summarize.py).

Design here:

  * Three append-only JSONL streams -- accepted / rejected / evaluated
    (evaluated-but-not-accepted) -- under `<base_dir>/{stream}.jsonl`.
    Append-only because a research run must stay auditable after the fact:
    nothing is ever rewritten or deleted, only appended.
  * Dedup is keyed by `FeatureCandidate.fingerprint`, which is derived from
    the *canonical* form of the expression (see afd.dsl.canonicalize), so
    `a+b` and `b + a` collapse to one record. If a candidate reaches
    `record()` without `canonical` set, it is canonicalized on the fly.
  * Load-on-init builds an in-memory fingerprint index so `seen()` is O(1)
    -- the orchestrator calls this on every proposed candidate, every
    iteration.
  * Loading tolerates a truncated last line (the classic "crashed mid-write"
    failure mode): bad lines are counted and skipped, never raised.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

from afd.contracts import FeatureCandidate, Stage
from afd.dsl import canonicalize

# Repo-root/memory/store, computed relative to this file so the module works
# regardless of the caller's cwd.
DEFAULT_STORE_DIR = Path(__file__).resolve().parents[2] / "memory" / "store"

STREAMS: tuple[str, ...] = ("accepted", "rejected", "evaluated")

# Load order matters only if the same fingerprint somehow appears in more
# than one stream (e.g. a candidate re-evaluated and promoted after an
# earlier rejection). Later entries win in the unified index, so we load in
# roughly "most authoritative last" order: evaluated, then rejected, then
# accepted.
_LOAD_ORDER: tuple[str, ...] = ("evaluated", "rejected", "accepted")


class MemoryStore:
    """Append-only, dedup-aware, corruption-tolerant feature memory.

    Public API:
        MemoryStore(base_dir: str | Path | None = None)
        record(candidate: FeatureCandidate) -> dict
        seen(candidate_or_expr: FeatureCandidate | str) -> bool
        lookup(fingerprint: str) -> dict | None
        records(stream: str | None = None) -> list[dict]
        stats() -> dict
    """

    def __init__(self, base_dir: str | Path | None = None) -> None:
        self.base_dir = Path(base_dir) if base_dir is not None else DEFAULT_STORE_DIR
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self._paths: dict[str, Path] = {
            s: self.base_dir / f"{s}.jsonl" for s in STREAMS
        }
        # fingerprint -> record dict, unified across streams.
        self._index: dict[str, dict[str, Any]] = {}
        self._bad_lines: dict[str, int] = {s: 0 for s in STREAMS}
        self._loaded_counts: dict[str, int] = {s: 0 for s in STREAMS}
        self._load()

    # -- loading -------------------------------------------------------

    def _load(self) -> None:
        for stream in _LOAD_ORDER:
            path = self._paths[stream]
            if not path.exists():
                continue
            with path.open("r", encoding="utf-8") as f:
                for raw_line in f:
                    line = raw_line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        # Truncated/corrupt line (e.g. a crashed run cut off
                        # mid-write). Count it, don't raise.
                        self._bad_lines[stream] += 1
                        continue
                    fp = rec.get("fingerprint")
                    if not fp:
                        self._bad_lines[stream] += 1
                        continue
                    rec["_stream"] = stream
                    self._index[fp] = rec
                    self._loaded_counts[stream] += 1

    # -- fingerprinting --------------------------------------------------

    def _fingerprint_of(self, candidate_or_expr: "FeatureCandidate | str") -> str:
        if isinstance(candidate_or_expr, FeatureCandidate):
            basis = candidate_or_expr.canonical
            if not basis:
                try:
                    basis = canonicalize(candidate_or_expr.expr)
                except Exception:
                    basis = candidate_or_expr.expr
        else:
            expr = str(candidate_or_expr)
            try:
                basis = canonicalize(expr)
            except Exception:
                basis = expr
        return hashlib.sha1(basis.encode("utf-8")).hexdigest()[:16]

    # -- public API --------------------------------------------------------

    def seen(self, candidate_or_expr: "FeatureCandidate | str") -> bool:
        """True if this candidate (by canonical fingerprint) is already on record.

        Works across runs (backed by disk) and across formatting/spelling
        variants (backed by afd.dsl.canonicalize). Canonicalizes on the fly
        if the candidate hasn't been through static validation yet.
        """
        return self._fingerprint_of(candidate_or_expr) in self._index

    def lookup(self, fingerprint: str) -> dict[str, Any] | None:
        """Return the stored record for a fingerprint, or None."""
        return self._index.get(fingerprint)

    def records(self, stream: str | None = None) -> list[dict[str, Any]]:
        """All records, optionally filtered to one stream, oldest first.

        `stream` is one of "accepted" | "rejected" | "evaluated".
        """
        if stream is not None and stream not in STREAMS:
            raise ValueError(f"unknown stream {stream!r}; expected one of {STREAMS}")
        out = [
            rec
            for rec in self._index.values()
            if stream is None or rec.get("_stream") == stream
        ]
        out.sort(key=lambda r: r.get("recorded_at", 0.0))
        return out

    def record(self, candidate: FeatureCandidate) -> dict[str, Any]:
        """Append a terminal candidate (EVALUATED, ACCEPTED or REJECTED).

        Canonicalizes `candidate.canonical` on the fly if it is not already
        set (best-effort; falls back to the raw expression if it doesn't
        parse, matching FeatureCandidate.fingerprint's own fallback).
        """
        if not candidate.canonical:
            try:
                candidate.canonical = canonicalize(candidate.expr)
            except Exception:
                pass

        stream = self._route(candidate)
        fp = candidate.fingerprint
        payload = {
            "recorded_at": time.time(),
            "fingerprint": fp,
            "candidate": candidate.to_dict(),
        }

        path = self._paths[stream]
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(payload, default=str) + "\n")

        indexed = dict(payload)
        indexed["_stream"] = stream
        self._index[fp] = indexed
        self._loaded_counts[stream] += 1
        return indexed

    @staticmethod
    def _route(candidate: FeatureCandidate) -> str:
        if candidate.stage == Stage.REJECTED:
            return "rejected"
        if candidate.stage == Stage.ACCEPTED:
            return "accepted"
        if candidate.stage == Stage.EVALUATED:
            return "evaluated"
        raise ValueError(
            f"MemoryStore.record: candidate stage {candidate.stage!r} is not "
            "terminal; only EVALUATED, ACCEPTED, or REJECTED candidates are "
            "recorded to memory"
        )

    def stats(self) -> dict[str, Any]:
        """Counts by reject reason / verdict, acceptance rate, eval seconds spent.

        This is the run's report card -- what the orchestrator logs and what
        a human reviews after the fact.
        """
        by_reason: Counter = Counter()
        by_verdict: Counter = Counter()
        total_fit_seconds = 0.0
        counts = {s: 0 for s in STREAMS}

        for rec in self._index.values():
            stream = rec.get("_stream")
            if stream in counts:
                counts[stream] += 1
            cand = rec.get("candidate", {})
            if stream == "rejected":
                reason = cand.get("reject_reason") or "unknown"
                by_reason[reason] += 1
            ev = cand.get("evaluation")
            if ev:
                verdict = ev.get("verdict")
                if verdict:
                    by_verdict[verdict] += 1
                total_fit_seconds += float(ev.get("fit_seconds") or 0.0)

        total = sum(counts.values())
        accepted = counts.get("accepted", 0)
        acceptance_rate = accepted / total if total else 0.0

        return {
            "counts_by_stream": counts,
            "total_records": total,
            "by_reject_reason": dict(by_reason),
            "by_verdict": dict(by_verdict),
            "acceptance_rate": acceptance_rate,
            "total_fit_seconds": total_fit_seconds,
            "bad_lines": dict(self._bad_lines),
        }
