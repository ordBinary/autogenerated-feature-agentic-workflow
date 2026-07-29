"""What the planner is allowed to see, and why it's shaped this way.

ANTI-COLLAPSE REASONING (read this before changing anything below)
--------------------------------------------------------------------
A feature-discovery loop that feeds its planner a raw list of past
successes will mode-collapse: an LLM planner conditioned on "these five
`count_by(uid)` variants all scored well" will propose a sixth, seventh and
eighth `count_by(uid)` variant, because that is the locally-highest-
probability continuation of the pattern it's been shown. Left alone, the
loop stops exploring and spends its whole budget re-deriving one winning
family. That is mode collapse, and it is the single biggest failure mode
of automated feature search -- more damaging than any individual bad
feature, because it silently caps the ceiling of the whole run.

This module fights that on three fronts:

  1. `summarize_for_planner` never dumps the accepted list alone. Every
     digest pairs "what worked" with a *grouped* failure digest ("6
     rejected CONSTANT, all count_by(<near-unique key>)") so the planner
     sees the boundary of the winning family, not just its interior. A
     lesson ("don't key on near-unique ids") generalizes; a list of dead
     expression strings does not.
  2. `diversity_report` turns "are we collapsing?" into a number instead of
     a vibe, by measuring concentration (Herfindahl index) and normalized
     entropy of accepted features over (root op, columns touched). The
     orchestrator can threshold on this to force an exploration step,
     independent of what any prompt says.
  3. `suggest_underexplored` inverts the usual "show me what worked" query
     into "show me what memory has *barely touched*" -- ops and columns
     from the registry/spec with the fewest accepted hits -- and hands it
     to the planner as an explicit nudge. This is the direct countermeasure
     to (1): instead of hoping the planner infers it should diversify, we
     tell it where the unexplored mass is.

All three functions are read-only over a MemoryStore; none of them mutate
it.
"""

from __future__ import annotations

import ast
import math
from collections import Counter, defaultdict
from typing import Any

from afd.dsl import OPS

from .store import MemoryStore

# ---------------------------------------------------------------------------
# Small AST helpers -- classify an expression by its root operation and by
# the columns it touches, without pulling in afd.validate (owned elsewhere)
# or re-executing anything. Mirrors the argument-walking shape of
# afd.dsl.Compiler._node / afd.dsl._canon, but only collects, never builds.
# ---------------------------------------------------------------------------


def _parse(expr: str) -> ast.AST | None:
    if not expr:
        return None
    try:
        return ast.parse(expr, mode="eval").body
    except SyntaxError:
        return None


def _root_op(node: ast.AST | None) -> str:
    if node is None:
        return "unparseable"
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        return node.func.id
    if isinstance(node, ast.BinOp):
        sym = {
            ast.Add: "add",
            ast.Sub: "sub",
            ast.Mult: "mul",
            ast.Div: "div",
            ast.Mod: "mod",
        }.get(type(node.op))
        return sym or "binop"
    if isinstance(node, ast.UnaryOp):
        return "neg"
    if isinstance(node, ast.Name):
        return "raw_column"
    if isinstance(node, ast.Constant):
        return "constant"
    return "other"


def _columns_touched(node: ast.AST | None) -> set[str]:
    """Names referenced as *arguments*, not as function/op identifiers.

    A naive `ast.walk` would also pick up e.g. `count_by` itself as a Name
    node (it's `node.func` in the Call), which would misreport it as a
    column. This only descends into argument/operand positions.
    """
    cols: set[str] = set()

    def _walk(n: ast.AST | None) -> None:
        if n is None:
            return
        if isinstance(n, ast.Name):
            cols.add(n.id)
        elif isinstance(n, ast.UnaryOp):
            _walk(n.operand)
        elif isinstance(n, ast.BinOp):
            _walk(n.left)
            _walk(n.right)
        elif isinstance(n, ast.Call):
            for a in n.args:
                _walk(a)
        # ast.Constant and anything else contribute no column names.

    _walk(node)
    return cols


def _expr_of(candidate: dict[str, Any]) -> str:
    return candidate.get("canonical") or candidate.get("expr") or ""


# ---------------------------------------------------------------------------
# diversity_report
# ---------------------------------------------------------------------------


def _concentration(counts: Counter) -> dict[str, Any]:
    total = sum(counts.values())
    n_distinct = len(counts)
    if total == 0:
        return {"counts": {}, "n_distinct": 0, "hhi": 0.0, "normalized_entropy": 0.0}

    probs = [c / total for c in counts.values()]
    hhi = sum(p * p for p in probs)  # 1/n_distinct (uniform) .. 1.0 (collapsed)
    if n_distinct > 1:
        entropy = -sum(p * math.log(p) for p in probs if p > 0)
        normalized_entropy = entropy / math.log(n_distinct)  # 0 .. 1
    else:
        # A single observed category is definitionally zero diversity,
        # regardless of how many times it was repeated.
        normalized_entropy = 0.0

    return {
        "counts": dict(counts),
        "n_distinct": n_distinct,
        "hhi": hhi,
        "normalized_entropy": normalized_entropy,
    }


def diversity_report(store: MemoryStore) -> dict[str, Any]:
    """Quantify mode collapse over the accepted-feature population.

    Returns op-level and column-level concentration (Herfindahl index, 0..1,
    higher = more collapsed) and normalized entropy (0..1, higher = more
    diverse) over accepted features' (root op, columns touched).
    """
    accepted = store.records("accepted")
    op_counts: Counter = Counter()
    col_counts: Counter = Counter()

    for rec in accepted:
        cand = rec.get("candidate", {})
        node = _parse(_expr_of(cand))
        op_counts[_root_op(node)] += 1
        for col in _columns_touched(node):
            col_counts[col] += 1

    return {
        "n_accepted": len(accepted),
        "op": _concentration(op_counts),
        "column": _concentration(col_counts),
    }


# ---------------------------------------------------------------------------
# suggest_underexplored
# ---------------------------------------------------------------------------


def suggest_underexplored(store: MemoryStore, spec: Any = None, k: int = 5) -> list[str]:
    """Ops and columns barely represented among accepted features.

    Explicit exploration hints for the planner: the direct countermeasure to
    mode collapse described in the module docstring. Zero-count ops/columns
    are surfaced first; ties broken by op cost (cheap ops first) or name.
    """
    div = diversity_report(store)
    op_counts: dict[str, int] = div["op"]["counts"]
    col_counts: dict[str, int] = div["column"]["counts"]

    ranked_ops = sorted(OPS.keys(), key=lambda o: (op_counts.get(o, 0), OPS[o].cost, o))

    usable_cols: list[str] = []
    if spec is not None:
        try:
            usable_cols = list(spec.usable_columns())
        except AttributeError:
            usable_cols = []
    ranked_cols = sorted(usable_cols, key=lambda c: (col_counts.get(c, 0), c))

    hints: list[str] = []
    oi = ci = 0
    while len(hints) < k and (oi < len(ranked_ops) or ci < len(ranked_cols)):
        if oi < len(ranked_ops):
            op = ranked_ops[oi]
            oi += 1
            n = op_counts.get(op, 0)
            hints.append(
                f"op '{op}' -- {n} accepted feature(s) use it so far ({OPS[op].doc})"
            )
            if len(hints) >= k:
                break
        if ci < len(ranked_cols):
            col = ranked_cols[ci]
            ci += 1
            n = col_counts.get(col, 0)
            hints.append(f"column '{col}' -- appears in {n} accepted feature(s) so far")

    return hints[:k]


# ---------------------------------------------------------------------------
# summarize_for_planner
# ---------------------------------------------------------------------------

_CHARS_PER_TOKEN_APPROX = 4  # rough stdlib-only heuristic, no tokenizer dependency


def summarize_for_planner(
    store: MemoryStore, spec: Any = None, max_tokens_approx: int = 1500
) -> str:
    """Bounded text digest of memory for the planner prompt.

    Structure (see module docstring for why it's shaped this way):
      1. headline counts
      2. top accepted features by measured lift
      3. failure digest, GROUPED by RejectReason with representative examples
      4. a bounded, most-recent "do not propose again" list

    The whole thing is hard-clamped to approximately `max_tokens_approx`
    tokens (chars / 4) regardless of how many records are in the store.
    """
    max_chars = max_tokens_approx * _CHARS_PER_TOKEN_APPROX

    accepted = store.records("accepted")
    rejected = store.records("rejected")
    evaluated = store.records("evaluated")
    st = store.stats()

    lines: list[str] = []
    lines.append("=== MEMORY DIGEST ===")
    lines.append(
        f"{st['total_records']} candidates on record: {len(accepted)} accepted, "
        f"{len(rejected)} rejected, {len(evaluated)} evaluated-not-accepted "
        f"(acceptance rate {st['acceptance_rate']:.1%})."
    )

    # -- 1. top accepted -----------------------------------------------
    lines.append("")
    lines.append("-- TOP ACCEPTED FEATURES (by measured lift) --")

    def _delta(rec: dict[str, Any]) -> float:
        ev = rec.get("candidate", {}).get("evaluation") or {}
        return ev.get("delta_mean", 0.0)

    top_accepted = sorted(accepted, key=_delta, reverse=True)[:8]
    if not top_accepted:
        lines.append("  (none yet)")
    for rec in top_accepted:
        cand = rec.get("candidate", {})
        ev = cand.get("evaluation") or {}
        lines.append(
            f"  {cand.get('expr')}  delta={ev.get('delta_mean', 0.0):+.5f} "
            f"(+/-{ev.get('delta_std', 0.0):.5f})  verdict={ev.get('verdict')}"
        )

    # -- 2. grouped failure digest ---------------------------------------
    lines.append("")
    lines.append("-- FAILURE PATTERNS (grouped -- learn the shape, don't repeat it) --")

    by_reason: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in rejected:
        reason = rec.get("candidate", {}).get("reject_reason") or "unknown"
        by_reason[reason].append(rec)

    if not by_reason:
        lines.append("  (none yet)")
    for reason, recs in sorted(by_reason.items(), key=lambda kv: -len(kv[1])):
        exprs = [r.get("candidate", {}).get("expr", "") for r in recs]
        op_shape = Counter(_root_op(_parse(e)) for e in exprs)
        dominant_op, dominant_n = op_shape.most_common(1)[0] if op_shape else (None, 0)
        examples = exprs[-2:]
        if dominant_op and dominant_op not in ("other", "unparseable") and dominant_n / len(exprs) >= 0.5:
            lines.append(
                f"  {len(recs)} rejected {reason}, mostly of the form "
                f"{dominant_op}(...) -- e.g. {', '.join(examples)}"
            )
        else:
            lines.append(f"  {len(recs)} rejected {reason} -- e.g. {', '.join(examples)}")
        detail = next(
            (r.get("candidate", {}).get("reject_detail") for r in recs if r.get("candidate", {}).get("reject_detail")),
            "",
        )
        if detail:
            first_line = detail.splitlines()[0][:160] if detail else ""
            lines.append(f"    detail: {first_line}")

    # -- 3. do-not-propose-again list -------------------------------------
    lines.append("")
    lines.append("-- DO NOT PROPOSE THESE AGAIN (most recent) --")
    already_tried = sorted(
        [*rejected, *evaluated], key=lambda r: r.get("recorded_at", 0.0), reverse=True
    )[:20]
    if not already_tried:
        lines.append("  (none yet)")
    for rec in already_tried:
        cand = rec.get("candidate", {})
        fp = cand.get("fingerprint") or rec.get("fingerprint") or ""
        lines.append(f"  [{fp[:10]}] {cand.get('expr')}")

    text = "\n".join(lines)
    if len(text) > max_chars:
        marker = "\n...[truncated to fit budget]"
        text = text[: max(0, max_chars - len(marker))] + marker
    return text
