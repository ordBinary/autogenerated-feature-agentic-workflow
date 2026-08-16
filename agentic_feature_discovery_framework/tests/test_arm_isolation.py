"""Each arm of a comparison must get its OWN memory store.

Regression test for the confound that retracted the domain-arm result (DESIGN.md
item 9): `_accepted_exprs` built the store from a per-seed token shared across
arms, so the arm that ran second inherited the first arm's "do not propose again"
list and was forbidden from re-proposing its accepts. The fix threads `arm` into
the store path; these tests pin it without running any fits.
"""

from __future__ import annotations

import types

import pytest

from experiments.llm_arm import _accepted_exprs


class _FakeStore:
    made: list[str] = []

    def __init__(self, path, *a, **k):
        _FakeStore.made.append(str(path))


class _FakeOrch:
    def __init__(self, *a, **k):
        pass

    def run(self):
        return types.SimpleNamespace(accepted=[])


@pytest.fixture(autouse=True)
def _patch(monkeypatch):
    _FakeStore.made = []
    # _accepted_exprs imports these names inside the function body, so patch them
    # on their defining modules (bind happens at call time).
    monkeypatch.setattr("afd.memory.store.MemoryStore", _FakeStore)
    monkeypatch.setattr("afd.orchestrator.Orchestrator", _FakeOrch)
    monkeypatch.setattr("afd.evaluation.harness.EvalHarness", lambda *a, **k: None)
    monkeypatch.setattr("afd.evaluation.protocol.TemporalProtocol", lambda *a, **k: None)
    monkeypatch.setattr("afd.agents.critic.RuleCritic", lambda *a, **k: None)


def test_arm_is_required_keyword():
    with pytest.raises(TypeError):
        _accepted_exprs(None, None, None, 5, object(), "tok")  # no arm=


def test_two_arms_get_distinct_store_paths():
    _accepted_exprs(None, None, None, 5, object(), "tok", arm="control")
    _accepted_exprs(None, None, None, 5, object(), "tok", arm="llm")
    assert len(_FakeStore.made) == 2
    assert _FakeStore.made[0] != _FakeStore.made[1], _FakeStore.made
    # same seed + token; the arm tag is the only thing separating the two stores
    assert _FakeStore.made[0].endswith("mem_5_control")
    assert _FakeStore.made[1].endswith("mem_5_llm")
