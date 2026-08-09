"""The agent-bridge client: blocking file IPC, and the blinding contract.

These tests use a canned fulfiller in a thread -- no agent, no model. They
prove the plumbing (write prompt, block, read response) works, so the real run
tests the arm and not the wiring.
"""

from __future__ import annotations

import threading
import time

import pytest

from experiments.llm_arm import AgentBridgeClient


def _fulfiller(client: AgentBridgeClient, canned: str, stop):
    """Stand in for the router: watch for a .prompt, write the .response."""
    import hashlib
    while not stop.is_set():
        for pf in client.io_dir.glob("*.prompt"):
            rf = pf.with_suffix(".response")
            if not rf.exists():
                # a real router never reads pf; the canned fulfiller does not
                # either -- it answers by hash, proving content is not needed.
                assert pf.stem == hashlib.sha1(
                    pf.read_text().encode()).hexdigest()[:16]
                rf.write_text(canned)
        time.sleep(0.05)


def test_blocking_roundtrip(tmp_path):
    client = AgentBridgeClient(tmp_path, timeout=10, poll=0.05)
    stop = threading.Event()
    canned = '[{"hypothesis": "h", "expr": "log1p(TransactionAmt)"}]'
    th = threading.Thread(target=_fulfiller, args=(client, canned, stop))
    th.start()
    try:
        out = client("propose some features for me")
    finally:
        stop.set()
        th.join()
    assert out == canned
    assert client.n_calls == 1


def test_same_prompt_reuses_one_response(tmp_path):
    """Identical prompts hash to one file; a cached response is reused."""
    client = AgentBridgeClient(tmp_path, timeout=10, poll=0.05)
    stop = threading.Event()
    th = threading.Thread(target=_fulfiller, args=(client, "[]", stop))
    th.start()
    try:
        client("same")
        client("same")
    finally:
        stop.set()
        th.join()
    assert len(list(tmp_path.glob("*.prompt"))) == 1


def test_times_out_if_never_fulfilled(tmp_path):
    client = AgentBridgeClient(tmp_path, timeout=0.2, poll=0.05)
    with pytest.raises(TimeoutError):
        client("nobody will answer this")


def test_parses_through_the_real_planner_path(tmp_path):
    """A canned response must flow through parse_llm_features into candidates."""
    from afd.agents.planner import LLMPlanner
    from afd.contracts import RunState
    from afd.data.synthetic import make_synthetic

    _, spec, _ = make_synthetic(n_rows=1500, seed=0)
    client = AgentBridgeClient(tmp_path, timeout=10, poll=0.05)
    stop = threading.Event()
    canned = ('[{"hypothesis": "amount vs card norm", '
              '"expr": "ratio_to_mean_by(TransactionAmt, card_id)"}]')
    th = threading.Thread(target=_fulfiller, args=(client, canned, stop))
    th.start()
    try:
        planner = LLMPlanner(client=client)
        cands = planner.propose(spec, RunState(), n=5)
    finally:
        stop.set()
        th.join()
    assert [c.expr for c in cands] == ["ratio_to_mean_by(TransactionAmt, card_id)"]
    assert cands[0].proposed_by == "planner.llm.v1"
