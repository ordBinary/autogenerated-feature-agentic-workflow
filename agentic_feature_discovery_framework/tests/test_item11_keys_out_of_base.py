"""The keys-out-of-base arm's load-bearing invariant, pinned without IEEE data.

item11_keys_out_of_base_prereg.md removes the 8 categorical keys from the base
model while keeping them in the frame. That only tests the base-redundancy
hypothesis if the base (IEEE_CORE) and the keys (CAT_KEYS) are disjoint and the
expected sizes -- 32 numerics, 8 keys -- so a future edit to either list that
made them overlap would silently put a key back in the base and invalidate the
run. The runner also asserts this at stage 0 on the real frame; this pins the
column lists themselves.
"""

from __future__ import annotations

from afd.cli import IEEE_CORE
from experiments.ieee_openfe_feasibility import CAT_KEYS


def test_ieee_core_is_32_numerics():
    assert len(IEEE_CORE) == 32
    assert len(set(IEEE_CORE)) == 32  # no duplicates


def test_cat_keys_is_8():
    assert len(CAT_KEYS) == 8
    assert len(set(CAT_KEYS)) == 8


def test_base_and_keys_are_disjoint():
    # If these overlapped, a key would ride in the base and the keys-out arm
    # would not remove it -- the exact mis-wire the pre-reg's mechanism forbids.
    assert set(IEEE_CORE).isdisjoint(set(CAT_KEYS)), (
        set(IEEE_CORE) & set(CAT_KEYS))
