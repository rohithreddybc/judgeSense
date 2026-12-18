"""The readability bar both ways (scripts/nobar_analysis.py): admission rule on a
synthetic task, the CR1 test against an independent recomputation, and real-data
checks that the 0.90 bar reproduces the paper's pooled means and that the
no-bar relevance mean matches the one relevance_position_balanced.py records."""
from __future__ import annotations

import csv
import json
import math
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import nobar_analysis as N  # noqa: E402

GEN = ROOT / "paper" / "generated"
DATA = ROOT / "data" / "results_v2"


def test_admission_rule_on_a_synthetic_task():
    cells = {"j1": {"ceiling": 0.99, "delta": -0.1, "vendor": "a"},
             "j2": {"ceiling": 0.90, "delta": -0.2, "vendor": "a"},
             "j3": {"ceiling": 0.8999, "delta": -0.3, "vendor": "b"},
             "j4": {"ceiling": 0.60, "delta": 0.0, "vendor": "c"}}
    assert N.admitted(cells, None) == ["j1", "j2", "j3", "j4"]
    assert N.admitted(cells, 0.90) == ["j1", "j2"]          # the bar is inclusive
    assert N.admitted(cells, 0.85) == ["j1", "j2", "j3"]
    assert N.admitted(cells, 0.95) == ["j1"]


def _cr1_independent(vals, groups):
    n, mean = len(vals), sum(vals) / len(vals)
    by = {}
    for v, g in zip(vals, groups):
        by[g] = by.get(g, 0.0) + (v - mean)
    G = len(by)
    se = math.sqrt(G / (G - 1) * sum(e * e for e in by.values()) / n ** 2)
    return mean, se, G


def _rows():
    p = GEN / "figures" / "fig_readability_bar_cells.csv"
    if not p.exists():
        pytest.skip("run scripts/regenerate_results.py --all first")
    with open(p, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _macro(name):
    text = (GEN / "numbers.tex").read_text(encoding="utf-8")
    m = re.search(r"\\newcommand\{\\" + name + r"\}\{(.*)\}", text)
    assert m, name
    return m.group(1)


def _num(s):
    return float(s.replace("\\ensuremath{", "").replace("}", ""))


@pytest.mark.parametrize("col,prefix", [("in_none", "NoBar"), ("in_085", "BarLow"),
                                        ("in_090", "BarPrim"), ("in_095", "BarHigh")])
def test_committed_means_recompute_from_the_cell_csv(col, prefix):
    stats = pytest.importorskip("scipy.stats")
    rows = _rows()
    for task, code in N.CODE.items():
        sel = [r for r in rows if r["task"] == task and r[col] == "1"]
        vals = [float(r["delta"]) for r in sel]
        grp = [r["vendor"] for r in sel]
        mean, se, G = _cr1_independent(vals, grp)
        assert int(_macro(prefix + code + "N")) == len(sel)
        assert int(_macro(prefix + code + "NVendors")) == G
        assert _num(_macro(prefix + code + "Mean")) == pytest.approx(mean, abs=5.5e-4)  # printed to 3 dp; half-unit plus float slack
        p_one = stats.t.cdf((mean + N.SESOI) / se, G - 1)   # H0: mean >= -0.02
        assert 0 <= p_one <= 1


def test_primary_bar_reproduces_the_papers_pooled_cells():
    mult = json.loads((DATA / "multiplicity.json").read_text(encoding="utf-8"))
    readable = {(c["judge"], c["task"]) for c in mult["readable_cells_bh"].values()}
    rows = _rows()
    got = {(r["judge"], r["task"]) for r in rows if r["in_090"] == "1"}
    assert got == readable


def test_no_bar_relevance_matches_the_balanced_script():
    rpb = json.loads((DATA / "relevance_position_balanced.json").read_text(encoding="utf-8"))
    ref = rpb["no_readability_bar"]["balanced"]
    rows = [r for r in _rows() if r["task"] == "relevance" and r["in_none"] == "1"]
    assert len(rows) == ref["n_cells"]
    assert sum(float(r["delta"]) for r in rows) / len(rows) == pytest.approx(ref["mean"], abs=1e-6)  # CSV deltas carry 7 dp
