"""Zero-cost rejection: everything we can prove wrong without touching data.

This module is the cheap end of the validator. It runs in microseconds and it
is the only place in the pipeline that can reject a candidate *before* any I/O,
so it should catch as much as it possibly can.

Order of checks matters and is deliberate:

  1. parse            -> PARSE_ERROR
  2. node allowlist   -> DISALLOWED_SYNTAX   (incl. dunders, attributes, subscripts)
  3. target reference -> TARGET_REFERENCE
  4. name resolution  -> UNKNOWN_COLUMN
  5. op/arity/kinds   -> DISALLOWED_SYNTAX with a typed detail message
  6. degeneracy       -> DISALLOWED_SYNTAX / CONSTANT

Check 3 runs before check 4 on purpose. The target is not in
`spec.usable_columns()`, so a naive implementation reports `isFraud` as an
UNKNOWN_COLUMN -- which is technically true, is a much weaker signal for the
planner, and hides the single failure mode that would invalidate the entire
research result. Target reference is the most important check in this file:
it is the difference between a research result and a bug.

Two notes on the reject reasons chosen here:

* A bare column name (`TransactionAmt`) is DISALLOWED_SYNTAX, not CONSTANT.
  It is a well-formed expression; it just is not a *new* feature, and telling
  the planner "this is not a new feature" is the useful signal.
* Statically provable no-ops (`div(x, x)`, `x - x`, `combine(a, a)`) are
  CONSTANT, because that is exactly what the dynamic stage would have reported
  after paying for an execution. Reusing the reason keeps the failure taxonomy
  the planner learns from small.
"""

from __future__ import annotations

import ast
from typing import Iterable

from ..contracts import DatasetSpec, FeatureCandidate, RejectReason, Stage
from ..dsl import CAT, CONST, NUM, OPS, TIME, CompileError, canonicalize

__all__ = [
    "validate_static",
    "estimate_cost",
    "referenced_columns",
    "StaticError",
    "ALLOWED_NODES",
]


# ---------------------------------------------------------------------------
# Grammar allowlist
# ---------------------------------------------------------------------------

# An allowlist, never a blocklist. A blocklist of dangerous constructs is a
# losing game (`x.__class__`, `x[0].__globals__`, walrus, f-strings, ...);
# an allowlist means a new Python syntax feature is rejected by default.
ALLOWED_NODES: tuple[type[ast.AST], ...] = (
    ast.Expression,
    ast.Name,
    ast.Constant,
    ast.BinOp,
    ast.UnaryOp,
    ast.Call,
    ast.Load,
    # arithmetic operators only
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.Mod,
    ast.USub,
    ast.UAdd,
)

# BinOp operators we can canonicalise and compile.
_BINOP_NAMES = {
    ast.Add: "add",
    ast.Sub: "sub",
    ast.Mult: "mul",
    ast.Div: "div",
    ast.Mod: "mod",
}

# Ops that are variadic in the compiler (one builder, several arities).
_VARIADIC = {"combine": (2, 8), "combine3": (2, 8)}


class StaticError(Exception):
    """Internal control-flow: carries the reason/detail out of the walker."""

    def __init__(self, reason: RejectReason, detail: str) -> None:
        super().__init__(detail)
        self.reason = reason
        self.detail = detail


# ---------------------------------------------------------------------------
# Column kinds
# ---------------------------------------------------------------------------


def _column_kinds(spec: DatasetSpec) -> dict[str, str]:
    """Map every *usable* column name to a DSL argument kind.

    The dataset spec is the authority, not the physical dtype. `card1` is an
    Int64 on disk but is a client identifier, and grouping by a genuinely
    continuous column is a modelling error we want to reject -- so what the
    schema agent declared is what we type-check against.

    The time column is included even though `usable_columns()` excludes it
    (its role is "time", not "feature"): `hour_of(TransactionDT)` is the whole
    point of having a time column, and every temporal op takes it as an
    argument.
    """
    kinds: dict[str, str] = {}
    for name in spec.usable_columns():
        col = spec.by_name(name)
        dtype = col.dtype if col else "numeric"
        if dtype == "categorical":
            kinds[name] = CAT
        elif dtype == "datetime":
            kinds[name] = TIME
        else:  # numeric, bool, anything unknown -> numeric
            kinds[name] = NUM
    if spec.time_col:
        kinds[spec.time_col] = TIME
    return kinds


def _target_names(spec: DatasetSpec) -> set[str]:
    """Every spelling of the target we refuse to see in an expression."""
    names = {spec.target}
    names |= {c.name for c in spec.columns if c.role == "target"}
    return {n for n in names if n}


def _kind_ok(expected: str, actual: str) -> bool:
    """Is `actual` acceptable where `expected` is required?

    The only widening allowed is TIME/CONST -> NUM: the time column is a
    numeric second count and arithmetic on it is meaningful. Notably NUM does
    *not* widen to CAT, which is what makes `count_by(TransactionAmt)` a
    static rejection.
    """
    if expected == NUM:
        return actual in (NUM, TIME, CONST)
    if expected == CAT:
        return actual == CAT
    if expected == TIME:
        return actual == TIME
    if expected == CONST:
        return actual == CONST
    return False


# ---------------------------------------------------------------------------
# Walk 1: node allowlist + dunder/name hygiene
# ---------------------------------------------------------------------------


def _check_nodes(tree: ast.AST, targets: set[str]) -> None:
    for node in ast.walk(tree):
        if not isinstance(node, ALLOWED_NODES):
            raise StaticError(
                RejectReason.DISALLOWED_SYNTAX,
                f"{type(node).__name__} is not part of the feature language; "
                f"expressions are calls to registry ops over column names only",
            )

        if isinstance(node, ast.Name):
            if "__" in node.id:
                raise StaticError(
                    RejectReason.DISALLOWED_SYNTAX,
                    f"dunder name {node.id!r} is never a column",
                )

        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name):
                raise StaticError(
                    RejectReason.DISALLOWED_SYNTAX,
                    "only direct calls to registry ops are allowed",
                )
            if node.keywords:
                raise StaticError(
                    RejectReason.DISALLOWED_SYNTAX,
                    f"{node.func.id}(...) was given keyword arguments; "
                    "the feature language is positional only",
                )

        if isinstance(node, ast.BinOp) and type(node.op) not in _BINOP_NAMES:
            raise StaticError(
                RejectReason.DISALLOWED_SYNTAX,
                f"operator {type(node.op).__name__} is not supported",
            )

        if isinstance(node, ast.Constant) and not isinstance(
            node.value, (int, float, str)
        ):
            raise StaticError(
                RejectReason.DISALLOWED_SYNTAX,
                f"literal {node.value!r} has an unsupported type",
            )

    # Target check is its own pass so that it wins over anything else a Name
    # could be wrong about.
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            if node.id in targets or node.id.lower() in {t.lower() for t in targets}:
                raise StaticError(
                    RejectReason.TARGET_REFERENCE,
                    f"expression references the target column {node.id!r}. "
                    "Features may never read the target, directly or nested "
                    "inside an aggregation -- that is leakage by construction.",
                )


# ---------------------------------------------------------------------------
# Walk 2: name resolution, op signatures, kind inference
# ---------------------------------------------------------------------------


def _infer(node: ast.AST, kinds: dict[str, str]) -> str:
    """Return the DSL kind of a sub-expression, raising StaticError if ill-typed."""
    if isinstance(node, ast.Name):
        kind = kinds.get(node.id)
        if kind is None:
            raise StaticError(
                RejectReason.UNKNOWN_COLUMN,
                f"{node.id!r} is not a usable column in this dataset",
            )
        return kind

    if isinstance(node, ast.Constant):
        return CONST

    if isinstance(node, ast.UnaryOp):
        inner = _infer(node.operand, kinds)
        if not _kind_ok(NUM, inner):
            raise StaticError(
                RejectReason.DISALLOWED_SYNTAX,
                f"unary minus applied to a {inner} sub-expression",
            )
        return NUM

    if isinstance(node, ast.BinOp):
        sym = _BINOP_NAMES[type(node.op)]
        left = _infer(node.left, kinds)
        right = _infer(node.right, kinds)
        for side, kind in (("left", left), ("right", right)):
            if not _kind_ok(NUM, kind):
                raise StaticError(
                    RejectReason.DISALLOWED_SYNTAX,
                    f"{sym}: {side} operand is {kind}, expected numeric. "
                    "Categorical columns are group keys, not arithmetic operands.",
                )
        return NUM

    if isinstance(node, ast.Call):
        name = node.func.id  # type: ignore[union-attr]  # checked in _check_nodes
        op = OPS.get(name)
        if op is None:
            raise StaticError(
                RejectReason.DISALLOWED_SYNTAX,
                f"unknown op {name!r}; the language is exactly {len(OPS)} ops "
                f"(see afd.dsl.OPS)",
            )

        n = len(node.args)
        if name in _VARIADIC:
            lo, hi = _VARIADIC[name]
            if not lo <= n <= hi:
                raise StaticError(
                    RejectReason.DISALLOWED_SYNTAX,
                    f"{name} takes between {lo} and {hi} args, got {n}",
                )
            expected_kinds = (op.arg_kinds[0],) * n
        else:
            if n != op.arity:
                raise StaticError(
                    RejectReason.DISALLOWED_SYNTAX,
                    f"{name} takes {op.arity} args ({', '.join(op.arg_kinds)}), "
                    f"got {n}",
                )
            expected_kinds = op.arg_kinds

        for i, (arg, expected) in enumerate(zip(node.args, expected_kinds)):
            actual = _infer(arg, kinds)
            if not _kind_ok(expected, actual):
                raise StaticError(
                    RejectReason.DISALLOWED_SYNTAX,
                    _kind_message(name, i, expected, actual, arg),
                )
        return op.returns

    # Unreachable: _check_nodes already rejected everything else.
    raise StaticError(
        RejectReason.DISALLOWED_SYNTAX,
        f"unsupported node {type(node).__name__}",
    )


def _kind_message(
    op_name: str, index: int, expected: str, actual: str, arg: ast.AST
) -> str:
    """A detail string a planner can actually learn from."""
    shown = _src(arg)
    op = OPS[op_name]
    base = (
        f"{op_name} arg {index} ({shown!r}) is {actual}, expected {expected}; "
        f"signature is {op_name}({', '.join(op.arg_kinds)})"
    )
    if expected == CAT and actual in (NUM, TIME):
        return (
            base + ". Group keys must be categorical columns -- grouping by a "
            "continuous column produces one row per group and no signal."
        )
    if expected == NUM and actual == CAT:
        return (
            base + ". Categorical columns cannot be aggregated numerically; "
            "use them as the group key argument instead."
        )
    if expected == TIME:
        return base + ". Only the dataset's time column satisfies `time`."
    if expected == CONST:
        return base + ". This argument must be a literal number."
    return base


def _src(node: ast.AST) -> str:
    try:
        return ast.unparse(node)
    except Exception:  # pragma: no cover - unparse is total for our node set
        return type(node).__name__


# ---------------------------------------------------------------------------
# Walk 3: degeneracy
# ---------------------------------------------------------------------------

# Ops/operators that collapse to a constant when both arguments are the same
# expression, and what they collapse to.
_SELF_CONSTANT = {"div": "1", "sub": "0", "mod": "0"}


def _check_degenerate(tree: ast.Expression) -> None:
    body = tree.body

    if isinstance(body, ast.Name):
        raise StaticError(
            RejectReason.DISALLOWED_SYNTAX,
            f"{body.id!r} is a bare column reference, not a new feature. "
            "The baseline model already has every raw column.",
        )
    if isinstance(body, ast.Constant):
        raise StaticError(
            RejectReason.DISALLOWED_SYNTAX,
            "a literal is not a feature",
        )

    for node in ast.walk(tree):
        pair: tuple[str, ast.AST, ast.AST] | None = None
        if isinstance(node, ast.BinOp):
            pair = (_BINOP_NAMES[type(node.op)], node.left, node.right)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in _VARIADIC and len(node.args) >= 2:
                keys = [_canon_or_src(a) for a in node.args]
                if len(set(keys)) == 1:
                    raise StaticError(
                        RejectReason.CONSTANT,
                        f"{node.func.id}({', '.join(_src(a) for a in node.args)}) "
                        "repeats the same key; the composite key is identical to "
                        "the single key.",
                    )
            elif len(node.args) == 2:
                pair = (node.func.id, node.args[0], node.args[1])
        if pair is None:
            continue
        name, left, right = pair
        if name not in _SELF_CONSTANT:
            continue
        if _canon_or_src(left) == _canon_or_src(right):
            raise StaticError(
                RejectReason.CONSTANT,
                f"{name}({_src(left)}, {_src(right)}) is identically "
                f"{_SELF_CONSTANT[name]} -- a self-referential no-op.",
            )


def _canon_or_src(node: ast.AST) -> str:
    try:
        return canonicalize(_src(node))
    except Exception:
        return _src(node)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def validate_static(
    candidate: FeatureCandidate, spec: DatasetSpec
) -> FeatureCandidate:
    """Statically validate a candidate against a dataset spec.

    Mutates and returns the candidate: either rejected with a reason and a
    detail string the planner can learn from, or advanced to
    `Stage.STATIC_OK` with `candidate.canonical` filled in.
    """
    expr = candidate.expr

    if not isinstance(expr, str) or not expr.strip():
        return candidate.reject(RejectReason.PARSE_ERROR, "empty expression")

    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as e:
        return candidate.reject(
            RejectReason.PARSE_ERROR, f"{type(e).__name__}: {e}"
        )
    except (ValueError, MemoryError, RecursionError) as e:
        # ast.parse raises ValueError on e.g. embedded NUL bytes.
        return candidate.reject(
            RejectReason.PARSE_ERROR, f"{type(e).__name__}: {e}"
        )

    candidate.stage = Stage.PARSED

    try:
        _check_nodes(tree, _target_names(spec))
        _infer(tree.body, _column_kinds(spec))
        _check_degenerate(tree)
    except StaticError as e:
        return candidate.reject(e.reason, e.detail)
    except RecursionError:
        return candidate.reject(
            RejectReason.DISALLOWED_SYNTAX, "expression nesting is too deep"
        )

    try:
        candidate.canonical = canonicalize(expr)
    except (ValueError, CompileError) as e:  # pragma: no cover - defensive
        return candidate.reject(
            RejectReason.PARSE_ERROR, f"canonicalisation failed: {e}"
        )

    candidate.stats["est_cost"] = estimate_cost(expr)
    return candidate.advance(Stage.STATIC_OK)


def estimate_cost(expr: str) -> int:
    """Sum the registry cost hints for every op in `expr`.

    Grouped and temporal ops materialise a window and are several times more
    expensive than elementwise arithmetic, so the orchestrator uses this to
    skip expensive candidates when its compute budget is nearly spent. Cheap
    enough to call on unvalidated input; raises CompileError only if the
    expression does not parse.
    """
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as e:
        raise CompileError(f"cannot cost un-parseable expression: {e}") from e

    total = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            op = OPS.get(node.func.id)
            total += op.cost if op is not None else 1
        elif isinstance(node, (ast.BinOp, ast.UnaryOp)):
            total += 1
    return total


def referenced_columns(expr: str) -> list[str]:
    """Column names an expression reads, in first-appearance order.

    Used by the dynamic stage to ship only the needed columns to the worker
    process instead of pickling a 394-column frame.
    """
    tree = ast.parse(expr, mode="eval")
    # Every Name that appears as the callee of a Call is an op, not a column.
    callee_ids = {
        id(n.func)
        for n in ast.walk(tree)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
    }
    seen: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and id(node) not in callee_ids:
            if node.id not in seen:
                seen.append(node.id)
    return seen


def validate_many(
    candidates: Iterable[FeatureCandidate], spec: DatasetSpec
) -> list[FeatureCandidate]:
    """Convenience: static-validate a batch, preserving order."""
    return [validate_static(c, spec) for c in candidates]
