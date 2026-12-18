"""Referee round 2 analyses (scripts/r2_analyses.py): the confirmatory test as
fixed, position-balanced preference, format-matched template pairs, the agent
harness cells and the spreads.

Each check recomputes from a source the module does not use for that number,
or from an identity the numbers must satisfy."""
from __future__ import annotations

import csv
import itertools
import json
import re
import statistics
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

import r2_analyses as R2  # noqa: E402

GEN = ROOT / "paper" / "generated"
FIG = GEN / "figures"


def _csv(name):
    p = FIG / name
    if not p.exists():
        pytest.skip(f"{name} not generated; run scripts/regenerate_results.py --all")
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _macro(name):
    text = (GEN / "numbers.tex").read_text(encoding="utf-8")
    m = re.search(r"\\newcommand\{\\" + name + r"\}\{(\\ensuremath\{([^}]*)\}|[^}]*)\}", text)
    assert m, name
    return m.group(2) if m.group(2) is not None else m.group(1)


# --------------------------------------------------------------------------
def test_template_constraint_classes_match_the_templates():
    from src import dataset_builder_v2 as DB
    for task in ("relevance", "preference"):
        for i, text in enumerate(DB.TEMPLATES[task]):
            tid = f"T{i + 1}"
            line = text.split("\n")[0]
            constrained = bool(re.search(r"A or B only|must be A or B", line))
            assert constrained == (tid in R2.CONSTRAINED), (task, tid, line)


def test_matched_pairs_are_the_within_class_pairs():
    ts = ("T1", "T2", "T3", "T4", "T5")
    within = {p for p in itertools.combinations(ts, 2)
              if (p[0] in R2.CONSTRAINED) == (p[1] in R2.CONSTRAINED)}
    assert within == set(R2.MATCHED_PAIRS)
    assert len(within) == 4


def test_confirmatory_counts_from_the_cell_table():
    rows = _csv("fig_delta_cells.csv")
    conf = {r["task"]: r for r in _csv("fig_confirmatory_cells.csv")}
    for task in R2.TASKS:
        cells = [r for r in rows if r["task"] == task and r["delta"] not in ("", None)]
        below = sum(1 for r in cells if float(r["ci_hi"]) < 0)
        above = sum(1 for r in cells if float(r["ci_lo"]) > 0)
        c = conf[task]
        assert int(c["n_cells"]) == len(cells)
        assert int(c["interval_below_0"]) == below
        assert int(c["interval_above_0"]) == above
        assert int(c["interval_spans_0"]) == len(cells) - below - above
        readable = [r for r in cells if r["readable"] == "true"]
        assert int(c["n_readable"]) == len(readable)
        assert int(c["readable_below_0"]) == sum(1 for r in readable if float(r["ci_hi"]) < 0)
    assert int(_macro("ConfNCells")) == sum(int(conf[t]["n_cells"]) for t in R2.TASKS) == 98


def test_balanced_preference_is_the_mean_of_the_two_positions():
    rows = _csv("fig_pref_balanced_cells.csv")
    assert rows
    for r in rows:
        a, b, bal = float(r["delta_at_a"]), float(r["delta_at_b"]), float(r["delta_balanced"])
        assert abs(bal - (a + b) / 2) < 1e-6, r["judge"]  # CSV values carry 6 decimals


def test_balanced_preference_pool_and_original_order_reproduce():
    rows = _csv("fig_pref_balanced_cells.csv")
    pooled = _csv("fig_pref_balanced.csv")[0]
    vals = [float(r["delta_balanced"]) for r in rows]
    assert abs(statistics.fmean(vals) - float(pooled["mean"])) < 1e-6
    assert int(pooled["n_judges"]) == len(rows)
    ms = json.loads((ROOT / "data" / "results_v2" / "metrics_summary.json").read_text(encoding="utf-8"))
    for r in rows:
        paper = ms[r["judge"]]["preference"]["jss_repeat_delta"]["delta"]
        assert abs(float(r["delta_original"]) - paper) < 1e-6, r["judge"]
    # the referee's shortcut: both-order JSS minus the ceiling, from metrics_summary
    short = statistics.fmean(ms[r["judge"]]["preference"]["jss_strict"]
                             - ms[r["judge"]]["preference"]["jss_repeat_delta"]["jss_rep"] for r in rows)
    assert abs(short - float(pooled["mean"])) < 0.002


def test_balanced_preference_tier_follows_the_rule():
    p = _csv("fig_pref_balanced.csv")[0]
    tests = all(float(p[k]) < 0.05 for k in ("holm_adj_sesoi_cr1", "holm_adj_sesoi_cr2",
                                              "holm_adj_sesoi_wild", "holm_adj_sesoi_drop"))
    if not tests:
        assert p["tier"] == "fragile"
    elif int(p["loo_reject"]) == int(p["loo_fits"]):
        assert p["tier"] == "robust"
    else:
        assert p["tier"] in ("vendor-sensitive", "fragile")


def test_format_matched_item_counts():
    rows = {(r["task"], r["subset"]): r for r in _csv("fig_format_matched.csv")}
    assert int(rows[("relevance", "matched")]["n_items"]) == 100
    assert int(rows[("relevance", "unmatched")]["n_items"]) == 150
    assert int(rows[("preference", "matched")]["n_items"]) == 52
    assert int(rows[("preference", "unmatched")]["n_items"]) == 78
    v2 = ROOT / "data" / "v2"
    for task in ("relevance", "preference"):
        tm = R2._pair_templates(v2, task)
        n = sum(1 for a, b in set(tm.values()) if tuple(sorted((a, b))) in R2.MATCHED_PAIRS)
        assert n == 4


def test_harness_cells_recomputed():
    import regenerate_results as RR
    ms = json.loads((ROOT / "data" / "results_v2" / "metrics_summary.json").read_text(encoding="utf-8"))
    for task in R2.TASKS:
        recs = RR._records(R2.HARNESS_DIR / f"{R2.HARNESS_JUDGE}_{task}.jsonl", None)
        h = RR.metrics_for_cell(recs, task)["jss_repeat_delta"]
        code = R2.CODE[task]
        assert abs(float(_macro("Harness" + code + "Delta")) - h["delta"]) < 0.0006
        assert abs(float(_macro("Harness" + code + "Ceiling")) - h["jss_rep"]) < 0.0006
        api = ms[R2.API_JUDGE][task]["jss_repeat_delta"]
        assert h["delta"] > api["delta"]


def test_spreads_over_the_sixteen():
    rows = _csv("fig_paired_judges.csv") if (FIG / "fig_paired_judges.csv").exists() else None
    if rows is None:
        pytest.skip("fig_paired_judges.csv absent")
    assert int(_macro("SpreadNFull")) == 16
    for t in R2.TASKS:
        assert float(_macro("SpreadFull" + R2.CODE[t])) <= float(_macro("SpreadAll" + R2.CODE[t])) + 1e-9
