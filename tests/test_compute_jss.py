"""Unit tests for judgesense-benchmark/utils/compute_jss.py."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent

_spec = importlib.util.spec_from_file_location(
    "compute_jss", ROOT / "judgesense-benchmark" / "utils" / "compute_jss.py"
)
assert _spec is not None and _spec.loader is not None
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)

compute_jss = _mod.compute_jss
flip_rate = _mod.flip_rate


def test_full_agreement():
    decisions = ["YES", "NO", "YES", "NO"]
    assert compute_jss(decisions, list(decisions)) == 1.0
    assert flip_rate(decisions, list(decisions)) == 0.0


def test_no_agreement():
    decisions_a = ["YES", "YES", "NO", "NO"]
    decisions_b = ["NO", "NO", "YES", "YES"]
    assert compute_jss(decisions_a, decisions_b) == 0.0
    assert flip_rate(decisions_a, decisions_b) == 1.0


def test_mixed_case_worked_by_hand():
    # Matches at indices 0, 2, 3 -> 3 / 5 = 0.6; flips at 1, 4 -> 2 / 5 = 0.4.
    decisions_a = ["YES", "YES", "NO", "YES", "NO"]
    decisions_b = ["YES", "NO", "NO", "YES", "YES"]
    assert compute_jss(decisions_a, decisions_b) == pytest.approx(0.6)
    assert flip_rate(decisions_a, decisions_b) == pytest.approx(0.4)


def test_length_mismatch_raises():
    with pytest.raises(ValueError, match="Length mismatch"):
        compute_jss(["YES", "NO"], ["YES"])
    with pytest.raises(ValueError, match="Length mismatch"):
        flip_rate(["YES"], ["YES", "NO"])
    with pytest.raises(ValueError, match="Length mismatch"):
        compute_jss([], ["YES"])


def test_empty_lists_raise():
    with pytest.raises(ValueError, match="must not be empty"):
        compute_jss([], [])
    with pytest.raises(ValueError, match="must not be empty"):
        flip_rate([], [])
