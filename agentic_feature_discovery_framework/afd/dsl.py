"""The feature expression language: one registry, three consumers.

Design decision worth stating plainly, because it shapes everything else:
a feature is a *restricted expression*, not free-form Python.

The alternative -- letting an LLM emit arbitrary pandas code and exec'ing it --
is more expressive but gives up three things this framework needs:

  1. Static checkability. We can reject a bad feature in microseconds instead
     of discovering it after a two-minute model fit.
  2. Canonicalisation. `a/b` and `(a) / (b)` must collapse to one memory
     record, otherwise the loop rediscovers the same feature forever.
  3. A meaningful safety boundary. No imports, no attribute access, no
     dunders, no I/O -- enforced by construction rather than by a blocklist.

The registry below is the single source of truth. The validator checks against
it, the compiler executes from it, and the planner samples from it. Adding an
op means adding one entry here and nothing else.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from typing import Callable

import polars as pl

# Argument kinds the planner and validator reason about.
NUM = "numeric"  # a numeric-valued sub-expression
CAT = "categorical"  # a group key (categorical-valued sub-expression)
TIME = "time"  # the dataset's time column
CONST = "const"  # a literal


@dataclass(frozen=True)
class Op:
    """One operation in the language."""

    name: str
    arg_kinds: tuple[str, ...]
    returns: str
    build: Callable[..., pl.Expr]
    doc: str
    # Ops that look backwards in time. These are legal but force the temporal
    # leakage checker to prove the frame is time-sorted first.
    temporal: bool = False
    # True when the op's value for a row depends only on rows at or before it.
    # A non-causal op is still useful and is conventional on IEEE-CIS, but it
    # cannot be computed at prediction time in a live system, and it lets a
    # feature see the period it is about to be scored on. Fraud deployment is
    # strictly causal, so this flag is what `--ops causal` filters on.
    causal: bool = True
    # Cost hint: grouped ops materialise a window and are much more expensive
    # than elementwise ones. The planner uses this to stay inside budget.
    cost: int = 1

    @property
    def arity(self) -> int:
        return len(self.arg_kinds)


def _safe_div(a: pl.Expr, b: pl.Expr) -> pl.Expr:
    """Division that yields null rather than inf on a zero denominator.

    inf silently poisons downstream aggregations and LightGBM handles it
    inconsistently across versions, so we normalise it away at the source.
    """
    return pl.when(b == 0).then(None).otherwise(a / b)


def _combine(*cols: pl.Expr) -> pl.Expr:
    """Build a composite group key.

    This is the workhorse for IEEE-CIS-style UID features: the strongest known
    hand-built features on that dataset are aggregations over a synthetic
    client id assembled from card/addr/date columns. Nulls are mapped to a
    sentinel so that two distinct null-bearing rows do not collapse together.
    """
    parts = [c.cast(pl.Utf8).fill_null("\x00") for c in cols]
    return pl.concat_str(parts, separator="\x1f")


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

OPS: dict[str, Op] = {}


def _reg(op: Op) -> None:
    OPS[op.name] = op


# -- elementwise numeric ----------------------------------------------------

_reg(Op("log1p", (NUM,), NUM, lambda x: (x.abs() + 1).log() * x.sign(),
        "Signed log1p; compresses the heavy right tail of monetary amounts."))
_reg(Op("sqrt_abs", (NUM,), NUM, lambda x: x.abs().sqrt() * x.sign(),
        "Signed square root; milder compression than log1p."))
_reg(Op("abs", (NUM,), NUM, lambda x: x.abs(), "Absolute value."))
_reg(Op("frac", (NUM,), NUM, lambda x: x - x.floor(),
        "Fractional part. On transaction amounts this separates round-number "
        "purchases from cent-precision ones, which differ in fraud rate."))
_reg(Op("is_null", (NUM,), NUM, lambda x: x.is_null().cast(pl.Int8),
        "Null indicator. Missingness is itself predictive in IEEE-CIS."))
_reg(Op("round_to", (NUM, CONST), NUM, lambda x, k: (x / k).round() * k,
        "Round to a multiple of k."))
_reg(Op("fillna", (NUM, CONST), NUM, lambda x, v: x.fill_null(v),
        "Replace nulls with a constant."))

# -- binary numeric ---------------------------------------------------------

_reg(Op("add", (NUM, NUM), NUM, lambda a, b: a + b, "Sum."))
_reg(Op("sub", (NUM, NUM), NUM, lambda a, b: a - b, "Difference."))
_reg(Op("mul", (NUM, NUM), NUM, lambda a, b: a * b, "Product."))
_reg(Op("div", (NUM, NUM), NUM, _safe_div, "Ratio, null-safe on zero."))

# -- group keys -------------------------------------------------------------

_reg(Op("combine", (CAT, CAT), CAT, _combine, cost=2,
        doc="Composite group key from two categoricals."))
_reg(Op("combine3", (CAT, CAT, CAT), CAT, _combine, cost=3,
        doc="Composite group key from three categoricals."))

# -- grouped aggregations ---------------------------------------------------
# None of these touch the target, so they are target-leakage-free by
# construction. That is deliberate: target encoding is the single most common
# way an automated loop fools itself, so the language simply cannot express it.

_reg(Op("count_by", (CAT,), NUM, lambda g: pl.len().over(g), cost=4,
        causal=False, doc="Rows sharing this key. Velocity signal."))
_reg(Op("freq", (CAT,), NUM, lambda g: pl.len().over(g) / pl.len(), cost=4,
        causal=False, doc="Share of rows with this key."))
_reg(Op("mean_by", (NUM, CAT), NUM, lambda x, g: x.mean().over(g), cost=4,
        causal=False, doc="Group mean of x."))
_reg(Op("std_by", (NUM, CAT), NUM, lambda x, g: x.std().over(g), cost=4,
        causal=False, doc="Group standard deviation of x."))
_reg(Op("max_by", (NUM, CAT), NUM, lambda x, g: x.max().over(g), cost=4,
        causal=False, doc="Group maximum of x."))
_reg(Op("min_by", (NUM, CAT), NUM, lambda x, g: x.min().over(g), cost=4,
        causal=False, doc="Group minimum of x."))
_reg(Op("nunique_by", (NUM, CAT), NUM, lambda x, g: x.n_unique().over(g), cost=5,
        causal=False, doc="Distinct values of x within the group."))
_reg(Op("ratio_to_mean_by", (NUM, CAT), NUM,
        lambda x, g: _safe_div(x, x.mean().over(g)), cost=4, causal=False,
        doc="How anomalous this row's x is versus its group. The classic "
            "'this charge is 8x this card's normal spend' feature."))
_reg(Op("zscore_by", (NUM, CAT), NUM,
        lambda x, g: _safe_div(x - x.mean().over(g), x.std().over(g)), cost=5,
        causal=False, doc="Standardised deviation from group mean."))
_reg(Op("rank_by", (NUM, CAT), NUM,
        lambda x, g: x.rank("average").over(g), cost=5, causal=False,
        doc="Rank of x within its group."))


# -- causal grouped aggregations --------------------------------------------
#
# Expanding within-group statistics over STRICTLY EARLIER rows of the same key.
# These are the deployable forms: at prediction time a live system knows the
# history of a card, not its future, so `mean_by` is not computable and
# `cmean_by` is.
#
# Two consequences worth stating.
#
# First, they are weaker. A whole-frame group mean is estimated from every row
# of the group; an expanding mean starts at null and is noisy for a while. Some
# of the lift that full-frame aggregation shows on IEEE-CIS is the estimate
# being better than any deployed system could have. That difference is not a
# bug in these ops, it is the part of the published numbers that does not ship.
#
# Second, the first row of every group is null by construction: there is no
# earlier row to aggregate. That is correct and must not be filled with a
# group statistic, which would reintroduce the leak.
#
# Implementation note: prior-sum is computed as `cum_sum().over(g) - x` rather
# than `shift(1).cum_sum().over(g)` because the leading null of a shift
# propagates through cum_sum in some polars versions, and the subtraction form
# has no boundary case.


def _prior_n(g: pl.Expr) -> pl.Expr:
    """Count of strictly earlier rows sharing the key."""
    return pl.int_range(pl.len()).over(g)


def _cmean(x: pl.Expr, g: pl.Expr) -> pl.Expr:
    n = _prior_n(g)
    prior_sum = x.cum_sum().over(g) - x
    return pl.when(n == 0).then(None).otherwise(prior_sum / n)


def _cvar(x: pl.Expr, g: pl.Expr) -> pl.Expr:
    """Sample variance over earlier rows. Null until two rows exist."""
    n = _prior_n(g)
    s = x.cum_sum().over(g) - x
    ss = (x**2).cum_sum().over(g) - x**2
    var = (ss - (s**2) / n) / (n - 1)
    # Catastrophic cancellation can produce a small negative; clamp it.
    return pl.when(n < 2).then(None).otherwise(pl.max_horizontal(var, pl.lit(0.0)))


_reg(Op("cmean_by", (NUM, CAT), NUM, _cmean, cost=5, temporal=True,
        doc="Mean of x over this key's EARLIER rows. Causal form of mean_by."))
_reg(Op("cstd_by", (NUM, CAT), NUM,
        lambda x, g: _cvar(x, g).sqrt(), cost=6, temporal=True,
        doc="Standard deviation over this key's earlier rows."))
_reg(Op("cmax_by", (NUM, CAT), NUM,
        lambda x, g: x.shift(1).cum_max().over(g), cost=5, temporal=True,
        doc="Largest earlier value of x for this key."))
_reg(Op("cmin_by", (NUM, CAT), NUM,
        lambda x, g: x.shift(1).cum_min().over(g), cost=5, temporal=True,
        doc="Smallest earlier value of x for this key."))
_reg(Op("cratio_to_mean_by", (NUM, CAT), NUM,
        lambda x, g: _safe_div(x, _cmean(x, g)), cost=5, temporal=True,
        doc="This row's x against the key's earlier average. The deployable "
            "form of 'this charge is 8x this card's normal spend'."))
_reg(Op("czscore_by", (NUM, CAT), NUM,
        lambda x, g: _safe_div(x - _cmean(x, g), _cvar(x, g).sqrt()),
        cost=6, temporal=True,
        doc="Standardised deviation from the key's earlier mean."))

# -- temporal ---------------------------------------------------------------
# Strictly backward-looking. shift(1) over a frame sorted ascending by time
# can only ever see earlier rows, which is what makes these safe.

_reg(Op("time_since_prev_by", (TIME, CAT), NUM,
        lambda t, g: t - t.shift(1).over(g), cost=5, temporal=True,
        doc="Seconds since this key's previous event. Rapid repeat activity "
            "on one card is a core fraud signal."))
_reg(Op("delta_prev_by", (NUM, CAT), NUM,
        lambda x, g: x - x.shift(1).over(g), cost=5, temporal=True,
        doc="Change in x since this key's previous event."))
_reg(Op("cum_count_by", (CAT,), NUM,
        lambda g: pl.int_range(pl.len()).over(g), cost=5, temporal=True,
        doc="How many earlier events this key already had. Unlike count_by "
            "this is causal and safe under a rolling deployment."))

# -- bounded lookback (rolling windows) --------------------------------------
#
# The causal aggregates above expand: they see every earlier row of the key.
# These see the previous k and no more. In fraud that is the whole point of a
# velocity feature -- a card with two years of quiet history and four charges
# in ninety seconds has an unremarkable expanding mean and a violent recent
# one, and the expanding form averages the burst away.
#
# EVERY ONE OF THESE SHIFTS BY ONE ROW WITHIN THE KEY BEFORE THE WINDOW OPENS.
# A rolling window is the easiest place in this language to put a leak back,
# because an inclusive or centred window reads as correct and is not. The
# shift(1) is what makes the statistic strictly historical; `min_samples=1`
# then keeps a short history usable rather than null, while the first row of
# each key stays null because there is nothing to shift into it (invariant 8).
#
# Windows are by ROW COUNT, not by elapsed time. Time-bounded windows ("this
# card's last 24 hours") need a group_by-rolling join, which does not exist in
# the `over()` expression form the compiler emits. `wspan_by` recovers most of
# what they offer from the other side: it measures the time the last k events
# took, so a burst shows up as a small span.


def _wshift(x: pl.Expr, g: pl.Expr) -> pl.Expr:
    return x.shift(1).over(g)


_reg(Op("wmean_by", (NUM, CAT, CONST), NUM,
        lambda x, g, k: _wshift(x, g).rolling_mean(int(k), min_samples=1).over(g),
        cost=6, temporal=True,
        doc="Mean of x over this key's previous k rows. Bounded form of "
            "cmean_by: recent behaviour, not lifetime behaviour."))
_reg(Op("wstd_by", (NUM, CAT, CONST), NUM,
        lambda x, g, k: _wshift(x, g).rolling_std(int(k), min_samples=2).over(g),
        cost=7, temporal=True,
        doc="Standard deviation of x over this key's previous k rows."))
_reg(Op("wmax_by", (NUM, CAT, CONST), NUM,
        lambda x, g, k: _wshift(x, g).rolling_max(int(k), min_samples=1).over(g),
        cost=6, temporal=True,
        doc="Largest x among this key's previous k rows."))
_reg(Op("wratio_to_mean_by", (NUM, CAT, CONST), NUM,
        lambda x, g, k: _safe_div(
            x, _wshift(x, g).rolling_mean(int(k), min_samples=1).over(g)),
        cost=6, temporal=True,
        doc="This charge against the key's last k charges. The deployable, "
            "burst-sensitive form of 'this is 8x normal for this card'."))
_reg(Op("wspan_by", (TIME, CAT, CONST), NUM,
        lambda t, g, k: t - _wshift(t, g).rolling_min(int(k), min_samples=1).over(g),
        cost=6, temporal=True,
        doc="Seconds spanned by this key's previous k events. A short span is "
            "a burst -- k transactions on one card in a couple of minutes."))

WINDOW_OPS = frozenset(
    {"wmean_by", "wstd_by", "wmax_by", "wratio_to_mean_by", "wspan_by"}
)

# -- binning (withheld) ------------------------------------------------------
#
# The one op family the roadmap listed as "open and untouched" (DESIGN.md item
# 9). It closes a real gap: a continuous column cannot be a group key today, so
# a signal that lives in "which amount band" or "which hour band" is unreachable
# except as a raw numeric a tree must re-split every time. `qbin` buckets a
# numeric into k quantile bins and returns it AS A CATEGORICAL, so it composes
# with `combine`, `count_by`, `cmean_by` and the rest -- a band becomes a key.
#
# Domain-free on purpose: quantile binning is a primitive, not a fraud hint, so
# it carries none of the contamination risk that blocks putting domain knowledge
# in the planner prompt (see DESIGN.md item 9, "the prompt is not mine to
# write"). It is WITHHELD from the default op set exactly like WINDOW_OPS, and
# adopting it obliges a headline re-measurement.
#
# NON-CAUSAL: the bin edges are the whole column's quantiles, so a row's bucket
# depends on the full distribution, not only on earlier rows. That is fine for a
# static transform but it is not deployable as-is, so `--ops causal` excludes it.
# k is TWO values, not the four the window ops carry: item 9 measured that the
# window family scattered over 27.9 forms per run because each op multiplied by
# four window sizes, and never resolved. Two bands -- coarse quartiles and finer
# deciles -- cover the useful range without paying that dilution again.


def _qbin(x: pl.Expr, k) -> pl.Expr:
    k = int(k)
    # Rank-based rather than qcut: qcut raises on duplicate quantile edges (a
    # column with a common value spanning a bin boundary), which real amount and
    # count columns have constantly. Rank spreads ties deterministically, so
    # every k is buildable. Bucket 0..k-1; nulls keep their own label, as
    # `combine` does, rather than collapsing into bucket 0.
    r = x.rank("ordinal")  # 1..n over non-null rows
    bucket = (((r - 1) * k) / pl.len()).floor().cast(pl.Int32)
    return (
        pl.when(x.is_null())
        .then(pl.lit("\x00"))
        .otherwise(bucket.cast(pl.Utf8))
    )


_reg(Op("qbin", (NUM, CONST), CAT, _qbin, cost=4, causal=False,
        doc="Quantile-bucket a numeric column into k bands, as a group key. "
            "Turns 'which amount/hour band' into something aggregatable."))

BINNING_OPS = frozenset({"qbin"})

# Everything withheld from the default op set. The CLI and every control-arm
# experiment exclude this, so a headline run's behaviour is unchanged until a
# measured decision adopts a family. Adding a family here is the one edit that
# keeps a new op registered-but-inert.
WITHHELD_OPS = WINDOW_OPS | BINNING_OPS

# -- datetime ---------------------------------------------------------------
# IEEE-CIS TransactionDT is seconds from an arbitrary epoch, so these are
# arithmetic rather than calendar operations.

_reg(Op("hour_of", (TIME,), NUM, lambda t: (t / 3600) % 24, cost=1,
        doc="Hour of day. Fraud is strongly diurnal."))
_reg(Op("dow_of", (TIME,), NUM, lambda t: (t / 86400) % 7, cost=1,
        doc="Day of week."))
_reg(Op("day_of", (TIME,), NUM, lambda t: (t / 86400).floor(), cost=1,
        doc="Absolute day index."))
_reg(Op("day_offset", (TIME, NUM), CAT,
        lambda t, d: ((t / 86400).floor() - d).cast(pl.Utf8), cost=2,
        doc="Registration-date proxy: current day minus a days-since column. "
            "Constant per client, so it is the key ingredient of UID keys."))


TEMPORAL_OPS = frozenset(n for n, o in OPS.items() if o.temporal)
GROUP_OPS = frozenset(n for n, o in OPS.items() if o.cost >= 4)
CAUSAL_OPS = frozenset(n for n, o in OPS.items() if o.causal)
NON_CAUSAL_OPS = frozenset(n for n, o in OPS.items() if not o.causal)


def is_causal(expr: str) -> bool:
    """True when every op in `expr` depends only on rows at or before its own.

    Used by the planner to stay inside the deployable subset, and by the
    reporting layer to say whether a quoted number could survive production.
    """
    import re as _re

    return not any(
        tok in NON_CAUSAL_OPS for tok in _re.findall(r"([A-Za-z_]\w*)\s*\(", expr)
    )


# ---------------------------------------------------------------------------
# Compiler: AST -> polars expression
# ---------------------------------------------------------------------------


class CompileError(ValueError):
    """Raised when an expression cannot be turned into a polars expression."""


class Compiler:
    """Turns a validated expression string into a polars Expr.

    The compiler assumes the expression already passed static validation, but
    re-checks node types anyway. Defence in depth is cheap here and the cost of
    being wrong is executing attacker-shaped input.
    """

    def __init__(self, columns: set[str], time_col: str | None = None) -> None:
        self.columns = columns
        self.time_col = time_col

    def compile(self, expr: str) -> pl.Expr:
        try:
            tree = ast.parse(expr, mode="eval")
        except SyntaxError as e:
            raise CompileError(f"syntax error: {e}") from e
        return self._node(tree.body)

    def _node(self, node: ast.AST) -> pl.Expr:
        if isinstance(node, ast.Name):
            if node.id not in self.columns:
                raise CompileError(f"unknown column {node.id!r}")
            return pl.col(node.id)

        if isinstance(node, ast.Constant):
            if isinstance(node.value, (int, float)):
                return pl.lit(node.value)
            if isinstance(node.value, str):
                return pl.lit(node.value)
            raise CompileError(f"unsupported literal {node.value!r}")

        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -self._node(node.operand)

        if isinstance(node, ast.BinOp):
            left, right = self._node(node.left), self._node(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                return _safe_div(left, right)
            if isinstance(node.op, ast.Mod):
                return left % right
            raise CompileError(f"unsupported operator {type(node.op).__name__}")

        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name):
                raise CompileError("only direct calls to registry ops allowed")
            name = node.func.id
            op = OPS.get(name)
            if op is None:
                raise CompileError(f"unknown op {name!r}")
            if node.keywords:
                raise CompileError("keyword arguments are not supported")
            # combine/combine3 share one builder and accept variable arity.
            if name not in ("combine", "combine3") and len(node.args) != op.arity:
                raise CompileError(
                    f"{name} takes {op.arity} args, got {len(node.args)}"
                )
            # CONST arguments are passed as plain Python numbers, not as
            # `pl.lit`. Arithmetic ops do not care, but the rolling-window ops
            # need a real int for their window size -- polars will not take an
            # Expr there.
            args = [
                a.value
                if (i < len(op.arg_kinds) and op.arg_kinds[i] == CONST
                    and isinstance(a, ast.Constant))
                else self._node(a)
                for i, a in enumerate(node.args)
            ]
            try:
                return op.build(*args)
            except Exception as e:  # pragma: no cover - registry bug
                raise CompileError(f"failed to build {name}: {e}") from e

        raise CompileError(f"unsupported syntax node {type(node).__name__}")


def compile_expr(expr: str, columns: set[str], time_col: str | None = None) -> pl.Expr:
    """Convenience wrapper around Compiler."""
    return Compiler(columns, time_col).compile(expr)


# ---------------------------------------------------------------------------
# Canonicalisation
# ---------------------------------------------------------------------------

# Ops whose arguments may be reordered without changing the result. Sorting
# their arguments is what makes add(a,b) and add(b,a) one memory record.
_COMMUTATIVE = {"add", "mul", "combine", "combine3"}


def canonicalize(expr: str) -> str:
    """Return a normalised string form of an expression.

    Two expressions that compute the same thing should produce the same
    canonical string, so that the memory store can refuse to relearn a feature
    it has already tried. This is a *conservative* normaliser: it collapses
    formatting, operator-vs-function spellings, and commutative argument order.
    It does not attempt algebraic identities -- proving `a*2` equals `a+a` is
    not worth the risk of wrongly merging two distinct records.
    """
    tree = ast.parse(expr, mode="eval")
    return _canon(tree.body)


def _canon(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Constant):
        if isinstance(node.value, float) and node.value.is_integer():
            return str(int(node.value))
        return repr(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return f"neg({_canon(node.operand)})"
    if isinstance(node, ast.BinOp):
        sym = {
            ast.Add: "add", ast.Sub: "sub", ast.Mult: "mul",
            ast.Div: "div", ast.Mod: "mod",
        }.get(type(node.op))
        if sym is None:
            raise ValueError(f"uncanonicalisable operator {type(node.op).__name__}")
        args = [_canon(node.left), _canon(node.right)]
        if sym in _COMMUTATIVE:
            args.sort()
        return f"{sym}({','.join(args)})"
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name):
            raise ValueError("uncanonicalisable call")
        args = [_canon(a) for a in node.args]
        if node.func.id in _COMMUTATIVE:
            args.sort()
        return f"{node.func.id}({','.join(args)})"
    raise ValueError(f"uncanonicalisable node {type(node).__name__}")


def op_summary() -> str:
    """Human/LLM-readable listing of the language. Used in planner prompts."""
    lines = []
    for name, op in sorted(OPS.items()):
        sig = ", ".join(op.arg_kinds)
        lines.append(f"{name}({sig}) -> {op.returns}: {op.doc}")
    return "\n".join(lines)
