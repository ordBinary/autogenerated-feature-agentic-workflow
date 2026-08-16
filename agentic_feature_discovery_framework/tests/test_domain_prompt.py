"""The LLM-domain arm splices a domain block into the prompt (DESIGN.md item 9).

Two things must hold or item 10's numbers stop being a valid control:
  1. With no guidance the prompt is BYTE-IDENTICAL to the pre-domain arm.
  2. With guidance the ONLY change is the inserted block -- schema, op list,
     memory and target sections do not move.
"""

from __future__ import annotations

import pytest

from afd.agents.planner import LLMPlanner
from afd.contracts import RunState
from afd.data.synthetic import make_synthetic

GUIDANCE = "- aggregate over an entity key\n- ratios to a group mean"


@pytest.fixture(scope="module")
def spec():
    _, s, _ = make_synthetic(n_rows=3000, seed=1)
    return s


def _prompt(spec, guidance: str) -> str:
    seen = {}

    def client(p: str) -> str:
        seen["p"] = p
        return "[]"

    LLMPlanner(client=client, domain_guidance=guidance).propose(spec, RunState(), n=7)
    return seen["p"]


def test_empty_guidance_leaves_no_trace(spec):
    p = _prompt(spec, "")
    assert "Domain guidance" not in p
    # the time-column line is followed directly by the next section, no block,
    # no extra blank line
    assert "`.\n\n## What has already been tried" in p


def test_whitespace_guidance_is_treated_as_empty(spec):
    assert _prompt(spec, "   \n  ") == _prompt(spec, "")


def test_guidance_is_the_only_change(spec):
    empty = _prompt(spec, GUIDANCE.join(("", "")))  # ensure a fresh string
    empty = _prompt(spec, "")
    withg = _prompt(spec, GUIDANCE)

    assert GUIDANCE in withg
    # withg must be exactly empty with the block spliced in front of the
    # "already tried" section -- nothing else may differ.
    block = ("\n\n## Domain guidance (transaction fraud)\n"
             "Prefer feature families of these kinds:\n" + GUIDANCE + "\n")
    reconstructed = empty.replace(
        "\n\n## What has already been tried",
        block + "\n## What has already been tried",
        1,
    )
    assert withg == reconstructed


def test_guidance_placed_verbatim(spec):
    """No editing or reordering: the block carries the text exactly as given."""
    text = "- one\n- two\n- three"
    p = _prompt(spec, text)
    assert text in p
