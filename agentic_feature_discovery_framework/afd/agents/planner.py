"""Planners: the agents that decide which features to try.

Two implementations, and the relationship between them is the experiment.

`TemplatePlanner` samples type-correct expressions from the op registry. It has
no language model, no domain knowledge and no idea what fraud is. It is the
control arm.

`LLMPlanner` prompts a language model with the schema, the op registry and a
digest of what has already been tried.

The research claim of this framework is only ever "LLM planning beats random
type-correct sampling under an equal evaluation budget". Without the control
arm that claim cannot be made, because a loop that evaluates 200 random
features on IEEE-CIS will also find some that work -- the dataset is generous.
Most published AutoFE results omit this comparison, which is precisely why they
are hard to trust.
"""

from __future__ import annotations

import json
import math
import random
import re
from dataclasses import dataclass
from typing import Callable, Protocol

from ..contracts import DatasetSpec, FeatureCandidate, RunState
from ..dsl import CAT, CONST, NUM, OPS, TIME, canonicalize, compile_expr, op_summary

# Constants each op is willing to take as a literal argument. Keeping this
# table small is deliberate: an unbounded literal space lets the sampler waste
# its budget exploring `round_to(x, 37)` variants that differ only by noise.
_CONST_CHOICES: dict[str, list[float]] = {
    "round_to": [1, 5, 10, 50, 100],
    "fillna": [0, -1, -999],
    # Window lengths. Four values spanning "the last few" to "the last few
    # dozen"; more would spend budget separating k=5 from k=6, which no
    # dataset will resolve.
    **{op: [3, 5, 10, 25] for op in
       ("wmean_by", "wstd_by", "wmax_by", "wratio_to_mean_by", "wspan_by")},
    # Quantile-bin counts. Deliberately TWO, not four: the window family's four
    # sizes scattered it over 27.9 forms per run and never resolved (DESIGN.md
    # item 9). Quartiles and deciles span coarse-to-fine bands; separating k=10
    # from k=12 is the same budget waste.
    "qbin": [4, 10],
}
_DEFAULT_CONSTS = [0, 1, 10]

# How many group keys are drawn per slot before one is chosen by weight.
# Small on purpose: this is a prior, not a filter. A hard filter would bar
# whole neighbourhoods of the search space, which is the failure mode the
# `_weight` comment below already warns about.
_KEY_TRIES = 6


# Rows per group at which a group statistic is half trusted. Ten is a plain
# statement about aggregates, chosen without reference to any run's outcome.
#
# What it does and does not decide, measured in tests/test_key_prior.py: across
# k = 5..30 the coarse flags always lose to entity keys and near-unique keys
# always lose to everything -- the two defects this prior exists to fix. But
# which *entity* key wins is k-sensitive: at k=5 an 8290-level key outranks a
# 266-level one, at k>=10 it does not, because 8290 levels in 120k rows is 14
# rows each and an expanding statistic over ~7 earlier rows is thin. So k is a
# declared choice, not a free parameter that happens to be 10.
_RELIABILITY_ROWS = 10.0


def key_prior_weight(n_unique: int, n_rows: int) -> float:
    """Prior weight for a group key with `n_unique` levels over `n_rows` rows.

    Two-sided, and each side was put here by a measured defect in a *different*
    dataset. Neither side names a column, so this stays domain-free and both
    planner arms can have it.

    `log2(c)` -- a key can carry at most log2(c) bits about the row it labels.
    On IEEE-CIS the sampler picks uniformly over 46 categoricals, most of them
    3-level M/id flag columns, so `card1` (8290 levels) was proposed 0.55 times
    per 30 candidates. The waste there is keys that are too *coarse*.

    `m / (m + k)`, m = n/c rows per group -- how much of a group statistic is
    real rather than sampling noise. This is the standard shrinkage weight, and
    at m = 1 it is near zero because `mean_by(x, key)` over a singleton group
    returns x itself. On the synthetic oracle 15% of proposed keys were
    near-unique, almost all `day_offset(TransactionDT, <continuous>)`.

    THE FIRST VERSION OF THIS FUNCTION WAS WRONG AND THE ERROR IS INSTRUCTIVE.
    It used `(1 - c/n)` for the second term. That is the right *quantity* --
    it is exactly the non-null fraction of a causal expanding statistic
    (invariant 8) -- but it decays far too slowly to offset log2(c) growing.
    The product peaked at c/n = 0.098, i.e. the function rated a key that
    groups ten rows *above* `card_id`, and rated a key at c/n = 0.5 above
    `addr_id`. It promoted precisely the waste it was written to suppress, and
    the free diagnostic in experiments/key_prior_check.py duly showed the
    near-unique share going up rather than down. Falsified analytically before
    it was ever run. `m/(m+k)` decays like 1/c instead of linearly, which is
    fast enough.

    Zero at both ends: a constant key (c <= 1) groups nothing, a unique key
    (c >= n) groups every row alone.

    This is target-free -- permuting the target column does not change any
    n_unique -- so it does not touch invariant 4.
    """
    if n_unique <= 1 or n_unique >= n_rows or n_rows <= 1:
        return 0.0
    rows_per_group = n_rows / n_unique
    reliability = rows_per_group / (rows_per_group + _RELIABILITY_ROWS)
    return math.log2(n_unique) * reliability


def frame_key_cardinality(frame, spec: DatasetSpec) -> Callable[[str], int]:
    """Exact distinct-value count of a group-key expression, memoised.

    Counted on the same frame the run evaluates on, never on a subsample.
    Item 5 in DESIGN.md is the same bug in the opposite direction: a key that
    looks near-unique in a 50k slice is not near-unique in 150k, and estimating
    c/n from a subsample would put that error inside the fix for item 8.
    A run proposes on the order of a hundred distinct keys, so exact counting
    is affordable.
    """
    columns = set(frame.columns)
    cache: dict[str, int] = {}

    def cardinality(expr: str) -> int:
        if expr not in cache:
            try:
                compiled = compile_expr(expr, columns, spec.time_col)
                cache[expr] = int(frame.select(compiled.alias("__k"))["__k"].n_unique())
            except Exception:
                # An expression the compiler rejects is about to be dropped by
                # the validator anyway; weight 0 keeps it out of the sample.
                cache[expr] = 0
        return cache[expr]

    return cardinality


def _null_adjusted_icc(x, g) -> float:
    """Max one-way ICC of x under grouping g, minus its sampling floor.

    A random grouping into k levels over n rows carries E[ICC] = (k-1)/(n-1) by
    sampling alone, so RAW ICC rises with cardinality and a unique key floors at
    1.0 -- which would re-create the near-unique-key waste `key_prior_weight`
    was written to suppress (DESIGN.md item 8, and the same error its first
    version made). The null-adjusted form (icc - null)/(1 - null) subtracts that
    floor: real structure stays high, noise at any cardinality sits near 0.
    Target-free: g and x are group keys and feature columns, never the target.
    """
    import numpy as np

    x = np.asarray(x, dtype=np.float64)
    grand = x.mean()
    total_ss = float(((x - grand) ** 2).sum())
    if total_ss == 0.0:
        return 0.0
    order = np.argsort(g, kind="stable")
    gs, xs = np.asarray(g)[order], x[order]
    _, starts = np.unique(gs, return_index=True)
    sums = np.add.reduceat(xs, starts)
    counts = np.diff(np.append(starts, len(xs)))
    means = sums / counts
    raw = float((counts * (means - grand) ** 2).sum()) / total_ss
    k, n = len(starts), len(xs)
    null = (k - 1) / (n - 1) if n > 1 else 0.0
    return (raw - null) / (1 - null) if null < 1 else 0.0


def frame_key_structure(frame, spec: DatasetSpec) -> Callable[[str], float]:
    """Null-adjusted within-key structure of a group-key expression, memoised.

    The item-8 successor statistic (DESIGN.md): max over numeric columns of the
    null-adjusted ICC under the key. It distinguishes a key whose signal lives in
    a numeric level (`card_id` drives TransactionAmt) from a cardinality-matched
    decoy or a near-unique key -- the discrimination the cardinality prior alone
    could not make. Blind to keys whose signal is event co-occurrence rather than
    a numeric level (`addr_id`); that limit is stated in DESIGN.md and is why the
    weighting is additive, not multiplicative.

    Counted on the full run frame, never a subsample (item 5). Target-free: the
    target column is excluded, so permuting it changes nothing (invariant 4).
    """
    columns = set(frame.columns)
    numeric = [c for c in spec.numeric()
               if c not in (spec.time_col, spec.target)]
    col_arrays = {c: frame[c].to_numpy() for c in numeric}
    cache: dict[str, float] = {}

    def structure(expr: str) -> float:
        if expr not in cache:
            try:
                compiled = compile_expr(expr, columns, spec.time_col)
                g = frame.select(compiled.alias("__k"))["__k"].to_numpy()
                cache[expr] = max(
                    (_null_adjusted_icc(col_arrays[c], g) for c in numeric),
                    default=0.0,
                )
            except Exception:
                cache[expr] = 0.0
        return cache[expr]

    return structure


class Planner(Protocol):
    """What the orchestrator requires of any planner."""

    name: str

    def propose(
        self,
        spec: DatasetSpec,
        state: RunState,
        memory_digest: str = "",
        n: int = 10,
    ) -> list[FeatureCandidate]:
        ...


# ---------------------------------------------------------------------------
# Control arm
# ---------------------------------------------------------------------------


@dataclass
class TemplatePlanner:
    """Type-directed random sampling over the op registry.

    Generation is type-driven rather than string-driven: to build a NUM the
    sampler picks an op that returns NUM and then recursively fills its
    argument kinds. Every expression it emits is therefore well-typed by
    construction, so the static validator's type check only ever fires on
    LLM output -- which is exactly the diagnostic we want from it.
    """

    seed: int = 0
    max_depth: int = 3
    name: str = "planner.template.v1"

    # Set by the orchestrator from the critic's refine targets, to steer
    # sampling toward columns that have already measured well.
    column_bias: tuple[str, ...] = ()

    # Restrict sampling to operations computable at prediction time. Set this
    # for any result that is meant to describe a deployable system: a fraud
    # model in production cannot use a whole-frame group mean.
    causal_only: bool = False

    # Cardinality-aware prior over group keys (DESIGN.md item 8). Off unless a
    # cardinality function is supplied -- see `frame_key_cardinality`. When it
    # is None the generator takes exactly the code path it took before the
    # prior existed and consumes the rng in the same order, so every oracle
    # number measured so far stays reproducible as the control.
    key_cardinality: Callable[[str], int] | None = None

    # Within-key-structure prior (DESIGN.md item 8 successor). An ADDITIVE boost
    # on the cardinality weight: weight *= (1 + structure_beta * icc_adj). Only
    # active when BOTH this and key_cardinality are set -- the successor is
    # "shape PLUS structure", not structure alone. Additive, not multiplicative,
    # so a real key with ~zero adjusted structure (a velocity key like addr_id)
    # keeps its cardinality weight rather than being zeroed. beta is fixed here,
    # not tuned: picking it to make a run look good is the selection this
    # framework exists to prevent. When None the code path is the cardinality
    # prior's exactly, so item 8's arms still reproduce.
    key_structure: Callable[[str], float] | None = None
    structure_beta: float = 4.0

    # Op names withheld from sampling. This exists so a control arm can be run
    # against a registry that has grown, without deleting the new ops from
    # `afd/dsl.py` and putting them back -- which would make the two arms
    # differ by a code edit rather than by one setting (protocol rule 3).
    exclude_ops: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        self._rng = random.Random(self.seed)

    # -- public ------------------------------------------------------------

    def propose(
        self,
        spec: DatasetSpec,
        state: RunState,
        memory_digest: str = "",
        n: int = 10,
    ) -> list[FeatureCandidate]:
        """Emit up to n distinct, well-typed candidates.

        `memory_digest` is ignored -- that asymmetry is the point of the
        control arm. Duplicate suppression still applies, since re-proposing
        an expression already seen this run would waste budget without
        testing anything.
        """
        numeric = spec.numeric()
        categorical = spec.categorical()
        if not numeric:
            return []

        out: list[FeatureCandidate] = []
        seen_local: set[str] = set()
        # Bounded attempts: the sampler can stall when a schema admits few
        # legal expressions, and an unbounded while-loop would hang the run.
        for _ in range(n * 40):
            if len(out) >= n:
                break
            expr = self._gen(NUM, spec, numeric, categorical, depth=0)
            if expr is None:
                continue
            try:
                canon = canonicalize(expr)
            except ValueError:
                continue
            if canon in seen_local or canon in state.seen_canonical:
                continue
            if self._degenerate(expr, canon):
                continue
            seen_local.add(canon)
            out.append(
                FeatureCandidate(
                    expr=expr,
                    hypothesis="(random type-correct sample; no hypothesis)",
                    proposed_by=self.name,
                    iteration=state.iteration,
                )
            )
        return out

    def refine(
        self, parent: FeatureCandidate, spec: DatasetSpec, n: int = 3
    ) -> list[FeatureCandidate]:
        """Mutate an accepted feature into near neighbours.

        This is the concrete form of "the critic proposes refinements": rather
        than free-associating, it perturbs one leaf of a expression that already
        measured well. Cheap, and it exploits the fact that good features tend
        to come in families (swap card1 for card2, wrap in a ratio).
        """
        numeric, categorical = spec.numeric(), spec.categorical()
        out: list[FeatureCandidate] = []
        for _ in range(n * 10):
            if len(out) >= n:
                break
            expr = self._mutate(parent.expr, numeric, categorical)
            if expr is None or expr == parent.expr:
                continue
            try:
                canonicalize(expr)
            except ValueError:
                continue
            out.append(
                FeatureCandidate(
                    expr=expr,
                    hypothesis=f"refinement of {parent.expr}",
                    proposed_by=f"{self.name}.refine",
                    parent_id=parent.id,
                )
            )
        return out

    # -- generation --------------------------------------------------------

    def _weight(self, op_name: str) -> float:
        # Mild cost preference (1/sqrt) rather than a strong one (1/cost).
        # The strong version starves the grouped-aggregation ops, which on
        # IEEE-CIS are the family the best known hand-built features live in.
        # A control arm that is structurally barred from the good
        # neighbourhood would make the LLM arm look better than it is, so the
        # comparison would be rigged before it started.
        return 1.0 / max(OPS[op_name].cost, 1) ** 0.5

    def _pick_col(self, pool: list[str]) -> str:
        biased = [c for c in pool if c in self.column_bias]
        if biased and self._rng.random() < 0.5:
            return self._rng.choice(biased)
        return self._rng.choice(pool)

    def _gen(
        self,
        kind: str,
        spec: DatasetSpec,
        numeric: list[str],
        categorical: list[str],
        depth: int,
    ) -> str | None:
        if kind == TIME:
            return spec.time_col

        if kind == CONST:
            return None  # handled by the caller, which knows the op

        if kind == CAT and self.key_cardinality is not None:
            return self._gen_key(spec, numeric, categorical, depth)

        return self._gen_raw(kind, spec, numeric, categorical, depth)

    def _gen_key(
        self,
        spec: DatasetSpec,
        numeric: list[str],
        categorical: list[str],
        depth: int,
    ) -> str | None:
        """Draw `_KEY_TRIES` keys the old way, then pick one weighted by the prior.

        Sampling the candidates from the unchanged generator and reweighting
        them, rather than filtering the pool, is what lets the prior cover keys
        the sampler *builds* -- `combine(card1, addr1)`,
        `day_offset(TransactionDT, D1)` -- with no per-op cardinality table. On
        the oracle the built keys are where the near-unique waste lives: 48% of
        them sit above c/n = 0.10 against 0% of the bare columns.

        If every draw weighs zero the schema has no usable key at this depth;
        return the first one and let the evaluator reject it, since returning
        None would throw away the whole enclosing expression.
        """
        assert self.key_cardinality is not None
        drawn: list[str] = []
        weights: list[float] = []
        for _ in range(_KEY_TRIES):
            expr = self._gen_raw(CAT, spec, numeric, categorical, depth)
            if expr is None:
                continue
            drawn.append(expr)
            w = key_prior_weight(self.key_cardinality(expr), spec.n_rows)
            if self.key_structure is not None:
                # Additive boost: high adjusted structure lifts a key, ~zero
                # leaves it at its cardinality weight (see the field comment).
                w *= 1.0 + self.structure_beta * self.key_structure(expr)
            weights.append(w)
        if not drawn:
            return None
        if sum(weights) <= 0:
            return drawn[0]
        return self._rng.choices(drawn, weights=weights, k=1)[0]

    def _gen_raw(
        self,
        kind: str,
        spec: DatasetSpec,
        numeric: list[str],
        categorical: list[str],
        depth: int,
    ) -> str | None:
        at_leaf = depth >= self.max_depth
        if kind == NUM:
            pool = numeric
            # Bias toward terminating: deep trees are expensive to evaluate
            # and rarely more predictive than shallow ones.
            if at_leaf or self._rng.random() < 0.35 + 0.2 * depth:
                return self._pick_col(pool) if pool else None
        else:  # CAT
            pool = categorical
            if at_leaf or not pool:
                return self._pick_col(pool) if pool else None
            if self._rng.random() < 0.55:
                return self._pick_col(pool)

        candidates = [
            name
            for name, op in OPS.items()
            if op.returns == kind
            and (op.arg_kinds != (TIME,) or spec.time_col)
            and not (TIME in op.arg_kinds and not spec.time_col)
            and not (CAT in op.arg_kinds and not categorical)
            and (op.causal or not self.causal_only)
            and name not in self.exclude_ops
        ]
        if not candidates:
            return self._pick_col(pool) if pool else None

        weights = [self._weight(c) for c in candidates]
        op_name = self._rng.choices(candidates, weights=weights, k=1)[0]
        op = OPS[op_name]

        args: list[str] = []
        for ak in op.arg_kinds:
            if ak == CONST:
                choices = _CONST_CHOICES.get(op_name, _DEFAULT_CONSTS)
                args.append(str(self._rng.choice(choices)))
                continue
            sub = self._gen(ak, spec, numeric, categorical, depth + 1)
            if sub is None:
                return None
            args.append(sub)
        return f"{op_name}({', '.join(args)})"

    def _mutate(
        self, expr: str, numeric: list[str], categorical: list[str]
    ) -> str | None:
        """Swap one column identifier for another of plausibly the same kind."""
        names = sorted(set(re.findall(r"\b[A-Za-z_]\w*\b", expr)) - set(OPS))
        cols = [n for n in names if n in numeric or n in categorical]
        if not cols:
            return None
        target = self._rng.choice(cols)
        pool = numeric if target in numeric else categorical
        alts = [c for c in pool if c != target]
        if not alts:
            return None
        repl = self._rng.choice(alts)
        return re.sub(rf"\b{re.escape(target)}\b", repl, expr, count=1)

    @staticmethod
    def _degenerate(expr: str, canon: str) -> bool:
        """Cheap pre-filter for expressions the validator would reject anyway.

        Catching these here keeps the rejection log meaningful: it should
        record features that failed for interesting reasons, not a flood of
        `div(x, x)` the sampler produced by accident.
        """
        if "(" not in expr:
            return True  # a bare column is not a new feature
        # combine(x, x) is x with extra steps: same levels, same grouping. The
        # cardinality prior rates it exactly as highly as x, so without this it
        # became 126 of 4622 sampled keys. Canonical dedup does not catch it --
        # the canonical string differs from the bare column's.
        for m in re.finditer(r"combine3?\(([^(),]+),\s*([^(),]+)\)", canon):
            if m.group(1).strip() == m.group(2).strip():
                return True
        for fn in ("div", "sub"):
            for m in re.finditer(rf"{fn}\(([^(),]+),\s*([^(),]+)\)", canon):
                if m.group(1).strip() == m.group(2).strip():
                    return True
        return False


# ---------------------------------------------------------------------------
# LLM arm
# ---------------------------------------------------------------------------

_PROMPT = """You are proposing candidate features for a tabular {task} problem.

## Dataset
{schema}

## Feature language
Features MUST be single expressions in this restricted language. No Python, no
imports, no attribute access, no assignment. Available operations:

{ops}

Column names are used as bare identifiers. The time column is `{time_col}`.
{domain}
## What has already been tried
{memory}

## Your task
Propose {n} NEW candidate features. Requirements:
- Each must be a valid expression in the language above, well-typed
  (numeric args where numeric is expected, categorical args as group keys).
- Do NOT reference the target column `{target}` in any way.
- Do NOT repeat anything listed under "already tried".
- Prefer features that encode a mechanism you can state in one sentence.
  A hypothesis you cannot justify is a random sample with extra steps.

Return ONLY a JSON array, no prose:
[{{"hypothesis": "one sentence on why this should predict the target",
   "expr": "the expression"}}]
"""


@dataclass
class LLMPlanner:
    """Prompts a language model, then hands output to the same validator.

    The planner is given no more information than the control arm: schema,
    op registry, and memory. In particular it never sees target-conditioned
    statistics -- see the comment in afd/data/schema.py. If the LLM were shown
    per-column correlations with the target it would trivially "discover" the
    best features and the comparison would be meaningless.
    """

    client: Callable[[str], str]
    name: str = "planner.llm.v1"
    task: str = "binary classification (fraud detection)"
    # Optional domain-knowledge block spliced into the prompt (DESIGN.md item 9,
    # "the domain-knowledge prompt is not mine to write"). Default empty, which
    # renders a BYTE-IDENTICAL prompt to the pre-domain arm -- item 10's numbers
    # are the empty-guidance control and must not move. When set, the text is
    # placed VERBATIM: it must be authored by a source that never saw the oracle
    # answer key (see experiments/domain_guidance_v1.txt for the provenance rule),
    # and this planner does not edit or select from it.
    domain_guidance: str = ""

    def propose(
        self,
        spec: DatasetSpec,
        state: RunState,
        memory_digest: str = "",
        n: int = 10,
    ) -> list[FeatureCandidate]:
        domain = (
            ""
            if not self.domain_guidance.strip()
            else "\n## Domain guidance (transaction fraud)\n"
                 "Prefer feature families of these kinds:\n"
                 f"{self.domain_guidance.strip()}\n"
        )
        prompt = _PROMPT.format(
            task=self.task,
            schema=spec.to_prompt_json(),
            ops=op_summary(),
            time_col=spec.time_col or "(none)",
            domain=domain,
            memory=memory_digest or "(nothing yet -- this is the first iteration)",
            n=n,
            target=spec.target,
        )
        raw = self.client(prompt)
        state.n_llm_calls += 1
        return [
            FeatureCandidate(
                expr=item["expr"],
                hypothesis=item.get("hypothesis", ""),
                proposed_by=self.name,
                iteration=state.iteration,
            )
            for item in parse_llm_features(raw)
        ]


def parse_llm_features(raw: str) -> list[dict]:
    """Extract the feature list from a model response.

    Tolerant by design: a planner that throws away a whole batch because the
    model wrapped its JSON in a code fence is a planner that silently wastes
    budget. Malformed individual entries are dropped, not raised on.
    """
    text = raw.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fence:
        text = fence.group(1).strip()
    start, end = text.find("["), text.rfind("]")
    if start == -1 or end == -1 or end < start:
        return []
    try:
        data = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return []
    if not isinstance(data, list):
        return []
    out = []
    for item in data:
        if isinstance(item, dict) and isinstance(item.get("expr"), str):
            out.append(item)
    return out


def anthropic_client(
    model: str = "claude-sonnet-5", max_tokens: int = 4096
) -> Callable[[str], str]:
    """Build an LLM client backed by the Anthropic API.

    Sonnet is the default rather than Opus because the planner is the highest
    call-volume component in the loop and the task -- emit well-formed
    expressions against a fixed grammar -- is not reasoning-limited. Pass
    model="claude-opus-5" when studying whether planning quality is the
    bottleneck.

    Imported lazily so the framework runs end-to-end with the control arm on a
    machine that has no API key and no SDK installed.
    """

    def call(prompt: str) -> str:
        try:
            import anthropic
        except ImportError as e:  # pragma: no cover
            raise RuntimeError(
                "anthropic SDK not installed; use TemplatePlanner or "
                "`pip install anthropic`"
            ) from e
        client = anthropic.Anthropic()
        msg = client.messages.create(
            model=model,
            max_tokens=max_tokens,
            messages=[{"role": "user", "content": prompt}],
        )
        return "".join(b.text for b in msg.content if b.type == "text")

    return call
