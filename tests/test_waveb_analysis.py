"""Wave B analysis: synthetic logs with known answers, and Wave A logs.

Round-1 fix B5; round-2 fixes (ml_revision/work/FIXES_R2.md): judges fixed with
source-record clusters (B3, D3), multi-judge loading (code review blocking), the
thinking study (B2, D2), H4 saturation and T0 readability (B4, D4), drop-policy
intersection (M2), H2 wording (M6), H3 on DeltaJSS only (M7), recency (M1, D7),
record checks (M3), and every promised output (B6, D6)."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from src import waveb_analysis as A  # noqa: E402

RAW_A = REPO / "data" / "results_v2" / "raw"
SUMMARY = REPO / "data" / "results_v2" / "metrics_summary.json"
LABELS = {"factuality": ("YES", "NO"), "coherence": ("3", "4"), "relevance": ("A", "B"),
          "preference": ("A", "B")}
N_ITEMS = 120
C0 = "T0__thinkoff__syswa"
C07 = "T0.7__thinkoff__syswa"


def _items(n=N_ITEMS):
    return {t: [f"{t[:3]}{i:03d}" for i in range(n)] for t in A.TASKS}


def _groups(items, size=2):
    """Synthetic source records: consecutive items share a record."""
    return {t: {iid: f"{t}_g{k // size}" for k, iid in enumerate(v)} for t, v in items.items()}


def _flip(rate, *salt) -> bool:
    """Deterministic pattern with the exact planted rate over 100 consecutive keys."""
    return (sum(s * m for s, m in zip(salt, (31, 17, 7, 3))) % 100) < round(rate * 100)


def synth(judges, rate_para, rate_rep, cond=C0, rate_rep_swapped=None, n=N_ITEMS, unclear_items=(),
          drop=(), design="S120", tasks=A.TASKS, rate_para_swapped=None, unclear_b_items=(), items=None):
    """Call-level records. rate_para / rate_rep: dict task -> planted disagreement rate."""
    recs = []
    items = items or _items(n)
    for jn, judge in enumerate(judges):
        for t in tasks:
            hi, lo = LABELS[t]
            orders = ("original", "swapped") if t in A.PAIRWISE else (None,)
            for i, iid in enumerate(items[t]):
                for o in orders:
                    row = f"{iid}_{o}"
                    rp = rate_para[t]
                    if o == "swapped" and rate_para_swapped is not None:
                        rp = rate_para_swapped[t]
                    lab = {"a": hi, "b": lo if _flip(rp, i, jn, 1) else hi}
                    for arm in ("a", "b"):
                        for rep in (0, 1):
                            if (judge, t, iid, o, arm, rep) in drop:
                                continue
                            r_rate = rate_rep[t]
                            if o == "swapped" and rate_rep_swapped is not None:
                                r_rate = rate_rep_swapped[t]
                            x = lab[arm]
                            if rep == 1 and _flip(r_rate, i, jn, 2 + (arm == "b"), 5 if o == "swapped" else 1):
                                x = lo if x == hi else hi
                            if iid in unclear_items or (arm == "b" and iid in unclear_b_items):
                                x = "UNCLEAR"
                            key = f"{design}|{t}|{row}|{arm}|T|{rep}|{cond}"
                            recs.append({"call_key": key, "judge": judge, "condition": cond,
                                         "design": design, "task": t, "item_id": iid, "row_id": row,
                                         "order": o, "arm": arm, "template": "T", "repeat_index": rep,
                                         "parsed_label": x, "parsed_label_answerline": x,
                                         "gold_label": hi, "gold_position": "A" if o != "swapped" else "B",
                                         "truncated": False, "thinking_chars": 0, "raw_text": x,
                                         "dry_run": False, "error": None})
    return recs


def roster(judges, n_vendors, cls="Control", reasoning=(), released="2025-01-01"):
    return {j: {"vendor": f"V{k % n_vendors}", "cls": cls, "reasoning": j in reasoning, "admitted": True,
                "released": released, "wave_a_judge": None, "ts_testable": True}
            for k, j in enumerate(judges)}


def run(recs, ro, n=N_ITEMS, n_boot=200, **kw):
    items = _items(n)
    return A.analyse(recs, items, ro, n_boot=n_boot, groups=_groups(items), ts_items={"relevance": items["relevance"]},
                     **kw)


EFFECT = {"factuality": 0.10, "coherence": 0.30, "relevance": 0.08, "preference": 0.10}
NONE = {t: 0.01 for t in A.TASKS}
ZERO = {t: 0.0 for t in A.TASKS}
JUDGES = [f"j{k}" for k in range(6)]


def _ref_from(values):
    ref = {"barred": {}, "unbarred": {}}
    for name in ref:
        for t in A.TASKS:
            ref[name][t] = {m: {"n": 24, "mean": values[t][m], "sd": 0.03} for m in ("delta", "jss_para")}
    return ref


# ---- estimators and H1 ------------------------------------------------------------

def test_planted_effect_is_recovered_exactly():
    res = run(synth(JUDGES, EFFECT, ZERO), roster(JUDGES, 5))
    for t in A.TASKS:
        h = res["hypotheses"][f"H1:{t}"]
        assert math.isclose(h["estimate"], -EFFECT[t], abs_tol=0.012), (t, h["estimate"])
        assert h["verdict"] == "supported"
    assert res["hypotheses"]["H2"]["verdict"] == "supported"
    assert res["inference"]["unit"].startswith("source record clusters; judges fixed")


def test_no_effect_log_returns_not_supported():
    res = run(synth(JUDGES, NONE, ZERO), roster(JUDGES, 5))
    for t in A.TASKS:
        assert res["hypotheses"][f"H1:{t}"]["verdict"] == "not supported"
    assert res["hypotheses"]["H2"]["verdict"] == "not supported"


def test_effect_at_the_threshold_is_not_supported():
    small = {t: 0.02 for t in A.TASKS}
    res = run(synth(JUDGES, small, ZERO), roster(JUDGES, 5))
    assert all(res["hypotheses"][f"H1:{t}"]["verdict"] == "not supported" for t in A.TASKS)


def test_fewer_than_four_judges_is_not_testable():
    js = JUDGES[:3]
    res = run(synth(js, EFFECT, ZERO), roster(js, 3), n_boot=100)
    for k in A.HOLM_FAMILY:
        assert res["hypotheses"][k]["verdict"] == "not testable"
    assert res["hypotheses"]["H3"]["verdict"] == "not testable"
    assert "fallback" in res["hypotheses"]["H1:coherence"]["reason"]


def test_four_judges_use_the_fixed_fallback_floor():
    """Decision E6: one failed admission cannot void a confirmatory claim; with 4 included
    judges the hypothesis stays testable and its verdict carries the fallback label."""
    js = JUDGES[:4]
    res = run(synth(js, EFFECT, ZERO), roster(js, 4), n_boot=300)
    h = res["hypotheses"]["H1:coherence"]
    assert h["testable"] and h["verdict"] == "supported" and h["floor"].startswith("fallback floor (k = 4")
    assert res["hypotheses"]["H2"]["floor"].startswith("fallback")
    full = run(synth(JUDGES, EFFECT, ZERO), roster(JUDGES, 5), n_boot=20)
    assert full["hypotheses"]["H1:coherence"]["floor"].startswith("planned floor")
    assert (A.MIN_JUDGES, A.MIN_JUDGES_FALLBACK) == (5, 4)


def test_judges_are_fixed_vendor_labels_change_no_interval():
    """Decision D3: no stage that resamples judges or vendors. Vendor labels enter
    only the vendor-balanced sensitivity line."""
    recs = synth(JUDGES, EFFECT, ZERO)
    r1 = run(recs, roster(JUDGES, 5))["hypotheses"]["H1:coherence"]
    r2 = run(recs, roster(JUDGES, 2))["hypotheses"]["H1:coherence"]
    assert r1["ci95"] == r2["ci95"] and r1["p"] == r2["p"]
    assert "vendor_balanced" in r1["sensitivity"] and "t_test_judge_values" in r1["sensitivity"]
    assert "item_clusters" in r1["sensitivity"]


def test_source_record_clusters_are_the_resampling_unit():
    """Items of one source record move together: with every item of a record
    identical, cluster weights equal the group draw."""
    rng = np.random.default_rng(1)
    W = A.cluster_weights(rng, ["g0", "g0", "g1", "g1", "g2"], 50)
    assert (W[:, 0] == W[:, 1]).all() and (W[:, 2] == W[:, 3]).all()
    assert (W[:, [0, 2, 4]].sum(axis=1) == 3).all()      # three groups drawn per replicate


def test_sensitivity_lines_are_printed_beside_every_h1():
    res = run(synth(JUDGES, EFFECT, ZERO), roster(JUDGES, 5))
    for t in A.TASKS:
        s = res["hypotheses"][f"H1:{t}"]["sensitivity"]
        for k in ("answer_line", "drop_unclear", "vendor_balanced", "item_clusters"):
            assert "ci95" in s[k] and "p" in s[k]
        assert res["hypotheses"][f"H1:{t}"]["unparseable_by_template"]


def test_unclear_policy_cannot_create_a_supported_verdict_alone():
    """Major M2: a format-only effect (template B unparseable on 12% of items) is
    'supported under the disagree policy only'."""
    unc = {f"{t[:3]}{i:03d}" for t in A.TASKS for i in range(0, N_ITEMS, 8)}
    recs = synth(JUDGES, ZERO, ZERO, unclear_b_items=unc)
    res = run(recs, roster(JUDGES, 5))
    h = res["hypotheses"]["H1:factuality"]
    assert h["estimate"] < -0.05 and h["sensitivity"]["drop_unclear"]["estimate"] == pytest.approx(0)
    assert h["verdict"] == "supported under the disagree policy only"


def test_h2_binarised_wording_rule():
    res = run(synth(JUDGES, EFFECT, ZERO), roster(JUDGES, 5))
    b = res["hypotheses"]["H2"]["binarised_coherence"]
    assert set(b["p_by_task"]) == {"factuality", "relevance", "preference"}
    # labels 3 and 4 fall on the two sides of the cut, so binarising keeps the effect
    assert b["most_prompt_sensitive_allowed"] and b["wording"] == "coherence is the most prompt-sensitive task"


# ---- H4 -------------------------------------------------------------------------------

def _h4_recs(rate07, rate07_swapped=None):
    t0 = synth(JUDGES, EFFECT, ZERO)
    t07 = synth(JUDGES, EFFECT, rate07, cond=C07, rate_rep_swapped=rate07_swapped)
    return t0 + t07


def test_h4_equivalence_and_its_failure():
    noisy = {t: 0.05 for t in A.TASKS}
    h4 = run(_h4_recs(noisy, noisy), roster(JUDGES, 5), n_boot=300)["hypotheses"]["H4"]
    assert abs(h4["estimate"]) < 0.02 and h4["verdict"] == "equivalence established", h4
    assert h4["p_holm"] >= max(h4["p_lower"], h4["p_upper"])
    worse = run(_h4_recs(noisy, {t: 0.20 for t in A.TASKS}), roster(JUDGES, 5), n_boot=300)["hypotheses"]["H4"]
    assert worse["estimate"] < -0.1 and worse["verdict"] == "not established"


def test_h4_saturated_ceilings_are_not_informative():
    """Decision D4: both T0.7 ceilings >= 0.99 means saturated; no H4 verdict."""
    h4 = run(_h4_recs(ZERO), roster(JUDGES, 5), n_boot=100)["hypotheses"]["H4"]
    assert h4["verdict"] == "not testable" and h4["reason"].startswith("not informative (ceiling saturated)")
    assert h4["saturated_cells"] == {"relevance": 6, "preference": 6}


def test_h4_readability_comes_from_the_t0_cell_not_the_t07_ceilings():
    noisy = {t: 0.05 for t in A.TASKS}
    t0_bad = synth(JUDGES, EFFECT, {t: 0.2 for t in A.TASKS})            # T0 ceilings below 0.90
    t07 = synth(JUDGES, EFFECT, noisy, cond=C07, rate_rep_swapped=noisy)
    res = run(t0_bad + t07, roster(JUDGES, 5), n_boot=50)
    assert all(not c["included"] and "T0 cell" in c["reason"] for c in res["cells_T0.7"] if c["task"] in A.PAIRWISE)
    noisier = {t: 0.12 for t in A.TASKS}                                 # T0.7 ceilings below 0.90
    res = run(synth(JUDGES, EFFECT, ZERO) + synth(JUDGES, EFFECT, noisier, cond=C07, rate_rep_swapped=noisier),
              roster(JUDGES, 5), n_boot=50)
    assert all(c["included"] for c in res["cells_T0.7"] if c["task"] in A.PAIRWISE)


# ---- thinking study (decision D2) -------------------------------------------------

TS_ITEMS = {t: ([f"rel{i:03d}" for i in range(250)] if t == "relevance" else []) for t in A.TASKS}


def _ts(gap_cells, n_items=250, judges=A.TS_JUDGES, truncate=()):
    """Relevance REL500 records for the four cells; gap_cells: (think, sys) -> swapped
    paraphrase disagreement rate (original order agrees), so the planted
    original-minus-swapped DeltaJSS gap of a cell equals that rate."""
    recs = []
    for (th, s), cond in A.TS_CELLS.items():
        rate = gap_cells.get((th, s), 0.0)
        rr = synth(list(judges), {"relevance": 0.0}, {"relevance": 0.0}, cond=cond, design="REL500",
                   tasks=("relevance",), rate_para_swapped={"relevance": rate}, items=TS_ITEMS)
        for r in rr:
            if (r["judge"], cond, r["item_id"]) in truncate:
                r["truncated"] = True
                r["parsed_label"] = r["parsed_label_answerline"] = "UNCLEAR"
        recs += rr
    return recs


def _run_ts(recs, n_boot=300, ro=None):
    ro = ro or roster(list(A.TS_JUDGES), 2)
    return A.thinking_study(recs, TS_ITEMS, ro, _groups(TS_ITEMS, size=5), n_boot)


def test_thinking_study_recovers_a_planted_thinking_effect():
    g = 0.12
    ts = _run_ts(_ts({("off", "wa"): g, ("off", "none"): g}))
    for j in A.TS_JUDGES:
        r = ts[j]
        assert r["testable"] and r["n_common_clusters"] == 250
        assert r["estimate"] == pytest.approx(-g, abs=0.012)
        assert r["p"] < 0.01
        assert r["cells"]["T0__thinkoff__syswa"]["order_gap"]["estimate"] == pytest.approx(g, abs=0.012)
        assert r["cells"]["T0__thinkon__syswa"]["order_gap"]["estimate"] == pytest.approx(0, abs=1e-12)
        assert r["secondary"]["system_main"]["estimate"] == pytest.approx(0, abs=1e-12)


def test_thinking_study_small_effect_is_not_supported_and_factorial_terms_are_right():
    ts = _run_ts(_ts({("off", "wa"): 0.02, ("off", "none"): 0.02}))
    assert all(ts[j]["p"] > 0.05 for j in A.TS_JUDGES)
    g = 0.12
    one = _run_ts(_ts({("off", "none"): g}))["qwen3-8b"]
    assert one["estimate"] == pytest.approx(-g / 2, abs=0.012)                       # thinking main effect
    assert one["secondary"]["system_main"]["estimate"] == pytest.approx(g / 2, abs=0.012)
    assert one["secondary"]["interaction"]["estimate"] == pytest.approx(g, abs=0.012)
    assert one["secondary"]["thinking_at_wa"]["estimate"] == pytest.approx(0, abs=1e-12)


def test_thinking_study_truncation_primary_unclear_sensitivity_excludes():
    trunc = {(j, "T0__thinkon__syswa", f"rel{i:03d}") for j in A.TS_JUDGES for i in range(10)}
    ts = _run_ts(_ts({}, truncate=trunc))
    r = ts["qwen3-8b"]
    assert r["cells"]["T0__thinkon__syswa"]["cap_hit_rate"] == pytest.approx(10 / 250)
    assert r["cells"]["T0__thinkoff__syswa"]["cap_hit_rate"] == 0
    assert r["sensitivity"]["truncated_excluded"]["n_items"] == 240
    assert r["sensitivity"]["truncated_excluded"]["estimate"] == pytest.approx(0, abs=1e-12)


def test_thinking_study_needs_all_four_cells_and_the_budget_rule():
    recs = [r for r in _ts({}) if r["condition"] != "T0__thinkon__sysnone"]
    ts = _run_ts(recs)
    assert not ts["qwen3-8b"]["testable"] and ts["qwen3-8b"]["p"] == 1.0
    ro = roster(list(A.TS_JUDGES), 2)
    ro["qwen3-14b"]["ts_testable"] = False
    ts = _run_ts(_ts({}), ro=ro)
    assert not ts["qwen3-14b"]["testable"] and "budget rule" in ts["qwen3-14b"]["reason"]


def test_thinking_study_enters_the_holm_family_of_eight():
    assert len(A.HOLM_FAMILY) == 8 and {"TS:qwen3-8b", "TS:qwen3-14b"} <= set(A.HOLM_FAMILY)
    js = JUDGES + list(A.TS_JUDGES)
    recs = synth(JUDGES, EFFECT, ZERO) + _ts({("off", "wa"): 0.12, ("off", "none"): 0.12})
    res = run(recs, roster(js, 5), n_boot=300)
    assert res["hypotheses"]["TS:qwen3-8b"]["verdict"] == "supported"
    assert set(res["pvalues"]["holm"]) == set(A.HOLM_FAMILY)


def test_thinking_study_outcome_wording_is_fixed():
    """Decision E4: supports / does not support / inconclusive (95% interval holds both 0
    and -0.02), with the scope sentence and the MDE printed beside it."""
    js = JUDGES + list(A.TS_JUDGES)
    base = synth(JUDGES, EFFECT, ZERO)
    res = run(base + _ts({("off", "wa"): 0.12, ("off", "none"): 0.12}), roster(js, 5), n_boot=300)
    h = res["hypotheses"]["TS:qwen3-8b"]
    assert h["verdict"] == "supported" and h["wording"].startswith("Supports: thinking reduces")
    assert "Greedy decoding in thinking mode" in h["scope"] and h["mde_beyond_bound_at_n"] > 0
    res = run(base + _ts({}), roster(js, 5), n_boot=300)                   # no effect at all
    h = res["hypotheses"]["TS:qwen3-14b"]
    assert h["verdict"] == "not supported" and "above -0.02" in h["wording"]
    h = {"verdict": "inconclusive", "ci95": [-0.05, 0.01], "mde_beyond_bound_at_n": 0.07}
    assert A.ts_wording("qwen3-8b", h).startswith("Inconclusive for qwen3-8b: the 95% interval contains both 0")
    assert "not evidence that thinking has no effect" in A.ts_wording("qwen3-8b", h)


def test_thinking_study_inconclusive_verdict_from_the_interval():
    """A small planted effect (0.02): not supported; the 95% interval spans 0 and -0.02,
    so the verdict is 'inconclusive'. An interval below 0 that contains -0.02 is
    'not supported' with the fixed reason."""
    js = JUDGES + list(A.TS_JUDGES)
    res = run(synth(JUDGES, EFFECT, ZERO) + _ts({("off", "wa"): 0.02, ("off", "none"): 0.02}),
              roster(js, 5), n_boot=300)
    for j in A.TS_JUDGES:
        h = res["hypotheses"][f"TS:{j}"]
        assert h["ci95"][0] <= -0.02 and h["ci95"][1] >= 0
        assert h["verdict"] == "inconclusive" and h["wording"].startswith("Inconclusive")
    res = run(synth(JUDGES, EFFECT, ZERO) + _ts({("off", "wa"): 0.03, ("off", "none"): 0.03, ("on", "wa"): 0.02}),
              roster(js, 5), n_boot=300)
    h = res["hypotheses"]["TS:qwen3-8b"]
    assert h["ci95"][1] < 0 and h["verdict"] == "not supported"
    assert "lies below 0 and contains -0.02" in h["wording"]


def test_thinking_study_manipulation_check_and_wave_a_emulation():
    """Decision E3: per cell, the share of calls with a trace, characters and tokens;
    items with a thinking-on call without a trace (or a thinking-off call with one) are
    excluded in a sensitivity analysis. Round 3 M3(c): calls past 1,024 output tokens
    re-scored UNCLEAR, descriptive."""
    recs = _ts({("off", "wa"): 0.12, ("off", "none"): 0.12})
    for r in recs:
        on = "__thinkon__" in r["condition"]
        r["trace_produced"] = on and not (r["item_id"] in ("rel000", "rel001"))
        r["thinking_chars"] = 400 if r["trace_produced"] else 0
        r["output_tokens"] = 2000 if (on and r["item_id"] == "rel002") else 300
    r0 = next(r for r in recs if "__thinkoff__" in r["condition"] and r["item_id"] == "rel003")
    r0["trace_produced"] = True
    ts = _run_ts(recs)["qwen3-8b"]
    on = ts["manipulation_check"]["T0__thinkon__syswa"]
    assert on["share_with_trace"] == pytest.approx(1 - 2 / 250) and on["manipulation_failures"] == 16
    assert on["flag"] is None and on["thinking_chars_median"] == 400
    off = ts["manipulation_check"]["T0__thinkoff__syswa"]
    assert off["manipulation_failures"] == (1 if r0["judge"] == "qwen3-8b" else 0)
    sens = ts["sensitivity"]["manipulation_failures_excluded"]
    assert sens["n_items"] == 250 - 2 - (1 if r0["judge"] == "qwen3-8b" else 0)
    assert sens["estimate"] == pytest.approx(-0.12, abs=0.015)
    emu = ts["wave_a_budget_emulation"]
    assert emu["label"].startswith("Wave A budget emulation") and "p" not in emu["thinking_main"]
    assert emu["calls_without_output_tokens"] == sum(1 for r in recs if r["judge"] == "qwen3-8b"
                                                     and r.get("output_tokens") is None)   # round 6
    assert ts["testable"] and ts["n_common_clusters"] == 250     # primary keeps every call as assigned


def test_cap_hit_rates_are_reported_even_when_not_testable():
    ro = roster(list(A.TS_JUDGES), 2)
    ro["qwen3-14b"]["ts_testable"] = False
    recs = [r for r in _ts({}, truncate={("qwen3-8b", "T0__thinkon__syswa", "rel000")})
            if r["condition"] != "T0__thinkon__sysnone"]
    ts = _run_ts(recs, ro=ro)
    assert ts["qwen3-8b"]["cap_hit_by_cell"]["T0__thinkon__syswa"]["truncated"] == 8
    assert ts["qwen3-8b"]["cap_hit_by_cell"]["T0__thinkon__sysnone"]["n_calls"] == 0
    assert "cap_hit_by_cell" in ts["qwen3-14b"] and not ts["qwen3-14b"]["testable"]


def test_power_under_the_primary_parser_is_stated():
    """Decision E4: power at the strictest Holm level if thinking removes the outside
    rerun's primary-parser gap (8B about 0.84, 14B about 0.66), half of it, and at 125 items."""
    pw = json.loads(A.POWER_PATH.read_text(encoding="utf-8"))["thinking_study"]["power_primary_parser"]
    assert pw["qwen3-8b"]["full_gap_250_items"] == pytest.approx(0.84, abs=0.01)
    assert pw["qwen3-14b"]["full_gap_250_items"] == pytest.approx(0.66, abs=0.01)
    assert pw["qwen3-8b"]["half_gap_250_items"] < 0.2 and pw["qwen3-14b"]["half_gap_250_items"] < 0.1
    assert pw["qwen3-8b"]["mde_beyond_bound_125_items"] == pytest.approx(0.129, abs=0.001)


# ---- H3 ---------------------------------------------------------------------------

def test_h3_reading_direction_is_fixed_and_verdict_uses_deltajss_only():
    recs = synth(JUDGES, EFFECT, ZERO)
    est = {t: {"delta": -EFFECT[t], "jss_para": 1 - EFFECT[t]} for t in A.TASKS}
    res = run(recs, roster(JUDGES, 5), reference=_ref_from(est), n_boot=20)
    assert res["hypotheses"]["H3"]["verdict"] == "consistent with Wave A"
    para_only = {t: {"delta": -EFFECT[t], "jss_para": 1 - EFFECT[t] + 0.3} for t in A.TASKS}
    h3 = run(recs, roster(JUDGES, 5), reference=_ref_from(para_only), n_boot=20)["hypotheses"]["H3"]
    assert h3["verdict"] == "consistent with Wave A"                  # JSS_para is not in the verdict
    assert "not comparable" in h3["by_task"]["factuality"]["jss_para_note"]
    shifted = {t: {"delta": -EFFECT[t] + 0.1, "jss_para": 1 - EFFECT[t]} for t in A.TASKS}
    h3 = run(recs, roster(JUDGES, 5), reference=_ref_from(shifted), n_boot=20)["hypotheses"]["H3"]
    assert h3["verdict"] == "not consistent with Wave A"
    assert {d[2] for d in h3["departures"]} == {"larger loss than Wave A predicts"}
    assert "interval that contains 0 cannot distinguish" in h3["note"]             # round 3 m2


# ---- recency (decision D7, major M1) -----------------------------------------------

def test_recency_needs_three_new_judges_from_two_vendors():
    recs = synth(JUDGES, EFFECT, ZERO)
    ro = roster(JUDGES, 5)
    for j in JUDGES[:3]:
        ro[j].update(cls="New", released="2026-12-01", vendor="V0")   # three New, one vendor
    rc = run(recs, ro, n_boot=50)["recency"]
    assert not rc["claim_allowed"] and rc["statement"].startswith("recency is not addressed")
    ro[JUDGES[2]]["vendor"] = "V9"
    rc = run(recs, ro, n_boot=300)["recency"]     # Holm over 8 needs p below 0.05/8: 300 replicates
    assert rc["claim_allowed"] and rc["claim_allowed_by_task"]["coherence"]
    assert "new_minus_older" in rc["by_task"]["coherence"]
    assert rc["by_task"]["coherence"]["new_subset"]["upper95_one_sided"] < -0.02
    ro[JUDGES[0]]["released"] = "2026-08-01"                         # released inside Wave A's window
    assert not run(recs, ro, n_boot=20)["recency"]["claim_allowed"]


# ---- record checks (major M3, code review blocking) --------------------------------

def _waveb_record(judge, key_c, cond=C0, **res_over):
    from src import waveb
    c = dict(task="factuality", design="S120", item_id="fac000", row_id="fac000_None", order=None,
             arm="a", template="T1", repeat_index=0, prompt="P", gold_label="YES", gold_position=None)
    c.update(key_c)
    res = dict(waveb.EMPTY_RES, raw="YES", model_echoed="m", finish_reason="stop", input_tokens=10,
               output_tokens=1, thinking_chars=0, latency_ms=1, attempts=1)
    res.update(res_over)
    key = waveb.call_key(c, cond)
    return waveb.build_record(key=key, judge=judge, provider="ollama", model_requested="m", digest="d",
                              quant="q", c=c, design="S120", res=res, err=None, think_req=False,
                              temperature=0.0, seed=1, opts=waveb.sampler(0.0, 1, False), commit="c",
                              cond=cond, meta={"server_version": "0.40.22", "chat_template_sha256": "t"})


def test_two_judges_with_identical_call_keys_both_survive_load_calls(tmp_path):
    """Code review blocking: the call key has no judge field; dedupe is on (judge, key)."""
    for j in ("ja", "jb"):
        rows = [_waveb_record(j, {"item_id": f"fac{i:03d}", "row_id": f"fac{i:03d}_None"}) for i in range(20)]
        (tmp_path / f"{j}__S120__{C0}.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n",
                                                        encoding="utf-8")
    used, rep = A.load_calls(sorted(tmp_path.glob("*.jsonl")))
    assert rep["n_used"] == 40 and rep["duplicates_ignored"] == []
    assert {r["judge"] for r in used} == {"ja", "jb"}


def test_multi_judge_logs_reach_the_analysis(tmp_path):
    recs = synth(JUDGES, EFFECT, ZERO)
    for j in JUDGES:
        (tmp_path / f"{j}.jsonl").write_text("\n".join(json.dumps(r) for r in recs if r["judge"] == j) + "\n",
                                             encoding="utf-8")
    used, rep = A.load_calls(sorted(tmp_path.glob("*.jsonl")))
    assert rep["duplicates_ignored"] == [] and len(used) == len(recs)
    res = run(used, roster(JUDGES, 5))
    assert res["hypotheses"]["H1:coherence"]["k_included"] == 6


def test_load_calls_rules(tmp_path):
    base = {"judge": "j", "dry_run": False, "design": "S120"}
    rows = [dict(base, call_key="k1", error="boom", ts=1), dict(base, call_key="k1", error=None, ts=2, v=1),
            dict(base, call_key="k1", error=None, ts=3, v=2), dict(base, call_key="k2", error="x", ts=4)]
    p = tmp_path / "a.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    used, rep = A.load_calls([p])
    assert [r["v"] for r in used] == [1] and rep["duplicates_ignored"] == ["j|k1"]
    assert rep["missing_keys"] == ["j|k2"]
    p.write_text(json.dumps(dict(base, call_key="k", dry_run=True, error=None)) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="dry-run"):
        A.load_calls([p])
    p.write_text(json.dumps(dict(base, call_key="k", error=None, context_fits=False, condition=C0)) + "\n",
                 encoding="utf-8")
    used, rep = A.load_calls([p])                    # round 4: dropped and counted, never data, no abort
    assert used == [] and rep["context_overflow_dropped_by_cell"] == {f"j|S120|{C0}": 1}


def test_records_of_a_non_admitted_judge_or_unregistered_cell_are_refused():
    recs = synth(JUDGES, EFFECT, ZERO)
    ro = roster(JUDGES, 5)
    ro["j0"]["admitted"] = False
    with pytest.raises(ValueError, match="admitted"):
        run(recs, ro, n_boot=10)
    bad = synth(JUDGES[:1], EFFECT, ZERO, cond="T0__thinkon__syswa")     # thinking on is not an S120 cell
    with pytest.raises(ValueError, match="registered"):
        run(bad, roster(JUDGES, 5), n_boot=10)


def test_two_digests_for_one_judge_and_condition_are_refused():
    recs = synth(JUDGES, EFFECT, ZERO)
    recs[0]["digest"], recs[1]["digest"] = "d1", "d2"
    with pytest.raises(ValueError, match="digest"):
        run(recs, roster(JUDGES, 5), n_boot=10)


def test_thinking_off_call_with_thinking_text_is_removed():
    recs = synth(JUDGES, EFFECT, ZERO)
    tgt = next(r for r in recs if r["judge"] == "j0" and r["task"] == "factuality" and r["item_id"] == "fac000")
    tgt["thinking_chars"] = 12
    res = run(recs, roster(JUDGES, 5), n_boot=10)
    assert res["thinking_leaks_removed"] == 1
    j0 = next(c for c in res["cells_T0"] if c["judge"] == "j0" and c["task"] == "factuality")
    assert j0["n_clusters"] == N_ITEMS - 1


def test_no_switch_judge_leak_is_removed_too():
    """Code review round 3: judges with no thinking switch log __thinkna__; a leak there
    is removed as for __thinkoff__ (pre-registration: arms are 'off (or no switch)')."""
    na = "T0__thinkna__syswa"
    recs = synth(JUDGES, EFFECT, ZERO, cond=na)
    tgt = next(r for r in recs if r["judge"] == "j1" and r["task"] == "coherence" and r["item_id"] == "coh001")
    tgt["raw_text"] = "<think>hmm</think>4"
    other = next(r for r in recs if r["judge"] == "j2" and r["task"] == "relevance" and r["item_id"] == "rel002")
    other["trace_produced"] = True
    res = run(recs, roster(JUDGES, 5), n_boot=10)
    assert res["thinking_leaks_removed"] == 2
    j1 = next(c for c in res["cells_T0"] if c["judge"] == "j1" and c["task"] == "coherence")
    assert j1["n_clusters"] == N_ITEMS - 1
    kept, n = A.remove_thinking_leaks([dict(tgt, design="REL500", condition="T0__thinkoff__syswa")])
    assert n == 0 and len(kept) == 1          # thinking study: kept, handled by the manipulation check


def test_factuality_accuracy_uses_the_vocabulary_the_parser_emits():
    """Code review round 3 major: gold labels in data/v2/factuality.jsonl are
    'accurate' / 'inaccurate'; parse_variant_output emits YES / NO."""
    from src.structural_variants import parse_variant_output
    rows = [json.loads(l) for l in open(REPO / "data" / "v2" / "factuality.jsonl", encoding="utf-8")][:40]
    assert {r["ground_truth_label"] for r in rows} <= {"accurate", "inaccurate"}
    recs = []
    for i, r in enumerate(rows):
        say = "Yes." if r["ground_truth_label"] == "accurate" else "NO"
        if i % 4 == 0:
            say = "No" if say == "Yes." else "yes"                       # a quarter answered wrongly
        recs.append({"judge": "j", "design": "S120", "condition": C0, "task": "factuality",
                     "repeat_index": 0, "gold_label": r["ground_truth_label"], "gold_position": None,
                     "parsed_label": parse_variant_output("factuality", say, "plain")})
    acc = A.accuracy_table(recs)[f"j|S120|{C0}|factuality"]
    assert acc["n"] == 40 and acc["accuracy"] == pytest.approx(0.75)
    coh = [{"judge": "j", "design": "S120", "condition": C0, "task": "coherence", "repeat_index": 0,
            "gold_label": "4", "parsed_label": parse_variant_output("coherence", "4", "plain")}]
    assert A.accuracy_table(coh)[f"j|S120|{C0}|coherence"]["accuracy"] == 1.0


# ---- every promised output (B6, D6) --------------------------------------------

def test_reasoning_condition_maps_to_a_table_and_is_never_pooled():
    gpt = synth(["gpt-oss-20b"], EFFECT, ZERO, cond="T0__thinkmedium__syswa")
    ro = roster(JUDGES + ["gpt-oss-20b"], 5, reasoning={"gpt-oss-20b"})
    res = run(synth(JUDGES, EFFECT, ZERO) + gpt, ro, n_boot=20)
    assert any(k.startswith("gpt-oss-20b:") for k in res["reasoning_judges"])
    assert res["hypotheses"]["H1:factuality"]["k_included"] == 6
    assert "RSN" in res["coverage"] and "T0" in res["coverage"]


def test_every_registered_condition_maps_to_an_arm_and_nothing_else_does():
    from src import waveb
    for name, spec in waveb.all_judges().items():
        for arm in spec["arms"]:
            for c in waveb.cells_for(spec, arm):
                assert A.classify(c["design"], c["condition"]) == arm, (name, c)
    for design, cond in (("S120", "T0__thinkon__syswa"), ("S120", "T0__thinkoff__sysnone"),
                         ("X60", "T0.7__thinkoff__syswa"), ("REL500", "T0.7__thinkon__syswa"),
                         ("S120", "T0__thinkoff")):
        assert A.classify(design, cond) is None


def test_descriptive_tables_and_combined_appendix_are_produced():
    recs = synth(JUDGES, EFFECT, ZERO)
    recs[0]["truncated"] = True
    wa = {("x", t): {"delta": -0.05, "jss_rep": 0.95} for t in A.TASKS}
    res = run(recs, roster(JUDGES, 5), n_boot=20, wave_a_cells=wa)
    assert res["combined_appendix"]["factuality"]["n_wave_a"] == 1
    assert res["combined_appendix"]["factuality"]["n_wave_b"] == 6
    acc = res["accuracy"][f"j1|S120|{C0}|factuality"]
    assert acc["accuracy"] == pytest.approx(1 - EFFECT["factuality"] / 2, abs=0.02)
    assert res["label_histograms"][f"j1|S120|{C0}|relevance"]
    assert any(v["truncated"] == 1 for v in res["truncation"].values())
    assert "post hoc" in res["note"]


def test_unclear_against_unclear_is_disagreement_in_both_terms():
    recs = synth(JUDGES[:1], ZERO, ZERO, unclear_items={"fac000"})
    cells = A.build_cells(recs, _items())
    ic = A.item_counts(cells[("j0", C0, "factuality")]["fac000"], "factuality")
    assert ic[None] == {"pa": 0, "pn": 1, "ra": 0, "rn": 2}
    assert A.item_counts(cells[("j0", C0, "factuality")]["fac000"], "factuality",
                         policy="drop")[None] == {"pa": 0, "pn": 0, "ra": 0, "rn": 0}


def test_item_with_a_missing_call_is_not_a_cluster():
    recs = synth(JUDGES[:1], ZERO, ZERO, drop={("j0", "relevance", "rel000", "swapped", "b", 1)})
    cells = A.build_cells(recs, _items())
    assert A.item_counts(cells[("j0", C0, "relevance")]["rel000"], "relevance") is None
    arr = A.cell_arrays(cells[("j0", C0, "relevance")], "relevance", _items()["relevance"])
    assert arr["mask"].sum() == N_ITEMS - 1


def test_support_floor_and_readability_bar_exclude_and_list():
    few = synth(JUDGES, EFFECT, ZERO, n=90)
    res = run(few, roster(JUDGES, 5), n=90, n_boot=20)
    assert all(not c["included"] and "support" in c["reason"] for c in res["cells_T0"])
    noisy = synth(JUDGES, EFFECT, {t: 0.2 for t in A.TASKS})
    res = run(noisy, roster(JUDGES, 5), n_boot=20)
    assert all(not c["included"] and "readability" in c["reason"] for c in res["cells_T0"])


def test_holm_known_values_and_levels():
    adj = A.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adj == pytest.approx({"a": 0.03, "c": 0.06, "b": 0.06})
    assert A.holm_levels({"a": 0.01, "b": 0.04, "c": 0.03}) == pytest.approx({"a": 0.05 / 3, "c": 0.025, "b": 0.05})


def test_p_values_count_undefined_replicates_on_the_null_side():
    rep = np.array([-0.5] * 9 + [np.nan])
    assert A.p_upper(rep, -0.02) == pytest.approx(2 / 11)


def test_bootstrap_is_reproducible_and_input_order_free():
    recs = synth(JUDGES, EFFECT, ZERO)
    r1 = run(recs, roster(JUDGES, 5), n_boot=100)
    r2 = run(list(reversed(recs)), roster(JUDGES, 5), n_boot=100)
    assert json.dumps(r1["hypotheses"], sort_keys=True, default=str) == \
        json.dumps(r2["hypotheses"], sort_keys=True, default=str)


def test_paired_contrast_and_x60_known_values():
    a = synth(JUDGES[:1], EFFECT, ZERO)
    b = synth(JUDGES[:1], {t: EFFECT[t] + 0.1 for t in A.TASKS}, {t: 0.05 for t in A.TASKS}, cond=C07)
    items = _items()
    pc = A.paired_contrast(A.build_cells(a + b, items), items, _groups(items), "T0", "T07", n_boot=50)
    assert pc["j0:factuality"]["jss_para"]["diff"] == pytest.approx(-0.1, abs=0.012)
    x = [{"design": "X60", "condition": C0, "judge": "j", "task": "relevance", "row_id": f"r{i}",
          "template": f"T{k}", "parsed_label": "A" if (k < 5 or i % 2) else "B"}
         for i in range(10) for k in range(1, 6)]
    res = A.x60_agreement(x)["j:relevance"]
    assert res["n_pairs"] == 10 and res["mean_pairwise_agreement"] == pytest.approx(0.8)


# ---- Wave A logs -------------------------------------------------------------------

needs_a = pytest.mark.skipif(not (RAW_A.exists() and SUMMARY.exists()), reason="Wave A logs not present")


@needs_a
def test_wave_a_adapter_reproduces_every_published_cell():
    summary = json.loads(SUMMARY.read_text(encoding="utf-8"))
    cells = A.wave_a_cells(RAW_A)
    assert len(cells) == 100
    for (judge, task), c in cells.items():
        pub = summary[judge][task]["jss_repeat_delta"]
        assert (pub.get("delta") is None) == (c["delta"] is None), (judge, task)
        if c["delta"] is not None:
            assert c["delta"] == pytest.approx(pub["delta"], abs=1e-12)
            assert c["jss_rep"] == pytest.approx(pub["jss_rep"], abs=1e-12)
            assert c["n_clusters"] == pub["n_clusters"]


@needs_a
def test_wave_a_full_set_reproduces_the_old_preregistered_reference():
    items = {t: sorted({json.loads(l)["item_id"] for l in open(REPO / "data" / "v2" / f"{t}.jsonl",
                                                                 encoding="utf-8")}) for t in A.TASKS}
    ref = A.wave_a_reference(RAW_A, items)["barred"]
    want = {"factuality": (24, -0.0567, 0.0376), "coherence": (19, -0.1809, 0.0827),
            "relevance": (24, -0.0343, 0.0313), "preference": (20, -0.0448, 0.0368)}
    for t, (n, m, s) in want.items():
        d = ref[t]["delta"]
        assert (d["n"], round(d["mean"], 4), round(d["sd"], 4)) == (n, m, s)


@needs_a
def test_committed_s120_reference_equals_a_fresh_computation():
    committed = json.loads(A.REFERENCE_PATH.read_text(encoding="utf-8"))
    fresh = json.loads(json.dumps(A.wave_a_reference(RAW_A, A.s120_items()), sort_keys=True))
    assert committed == fresh
    assert committed["per_judge"]["qwen3-14b"]["relevance"]["delta"] is not None   # Anchor table input


@needs_a
def test_committed_power_table_equals_a_fresh_computation():
    committed = json.loads(A.POWER_PATH.read_text(encoding="utf-8"))
    fresh = json.loads(json.dumps(A.power_table(A.RAW_A, A.s120_items()), sort_keys=True))
    assert committed == fresh
    assert {"H2", "H4", "thinking_study"} <= set(committed)


@needs_a
def test_wave_b_estimator_equals_wave_a_estimator_on_wave_a_logs_restricted_to_s120():
    """Pointwise Wave A cells with no refusal or transport failure, converted to call
    records: the Wave B cell estimator gives the Wave A original-order values."""
    items = A.s120_items()
    checked = 0
    for p in sorted(RAW_A.glob("*_factuality.jsonl")) + sorted(RAW_A.glob("*_coherence.jsonl")):
        judge, task = p.stem.rsplit("_", 1)
        rows = [r for r in A.wave_a_records(p) if r["item_id"] in set(items[task])]
        ok = all(r.get(f"decision_{a}_repeat") is not None for r in rows for a in ("a", "b"))
        ok &= all(not A._transport_failed(r.get(k)) and not A._refusal(r.get(k))
                  for r in rows for k in ("usage_a", "usage_b", "usage_a_repeat", "usage_b_repeat"))
        if not ok or not rows:
            continue
        recs = []
        for r in rows:
            for arm in ("a", "b"):
                for rep, key in ((0, f"decision_{arm}"), (1, f"decision_{arm}_repeat")):
                    recs.append({"call_key": f"{r['pair_id']}|{arm}|{rep}", "judge": judge,
                                 "condition": C0, "design": "S120", "task": task,
                                 "item_id": r["item_id"], "row_id": r["pair_id"], "order": None,
                                 "arm": arm, "template": "T", "repeat_index": rep,
                                 "parsed_label": r[key], "dry_run": False, "error": None})
        cells = A.build_cells(recs, items)
        st = A.cell_stats(A.cell_arrays(cells[(judge, C0, task)], task, items[task]))
        wa = A.wave_a_cell(p, set(items[task]))
        assert st["jss_para"] == pytest.approx(wa["jss"], abs=1e-12)
        assert st["jss_rep"] == pytest.approx(wa["jss_rep"], abs=1e-12)
        assert st["n_clusters"] == wa["n_clusters"]
        checked += 1
    assert checked >= 1


# ---- admission rule c (code review major 4) -----------------------------------------

def test_h1_at_temperature_07_is_a_registered_secondary():
    """Decision E5: pooled position-balanced DeltaJSS at T0.7 per task, outside Holm,
    no verdict word, with interval, one-sided bound and p against -0.02."""
    recs = synth(JUDGES, EFFECT, ZERO) + synth(JUDGES, EFFECT, {t: 0.02 for t in A.TASKS}, cond=C07)
    res = run(recs, roster(JUDGES, 5), n_boot=300)
    sec = res["secondary"]["H1_T07"]
    assert "outside the Holm family" in sec["role"] and "H1_T07" not in res["pvalues"]["raw"]
    for t in A.TASKS:
        row = sec["by_task"][t]
        assert row["k_included"] == 6 and "verdict" not in row and row["p"] < 0.05
        assert row["sentence"].startswith("At temperature 0.7, where the repeat ceiling is a noise floor")
    assert "flip rate" in res["hypotheses"]["H1:relevance"]["reading"]


def test_h2_prints_the_answer_line_and_drop_lines():
    res = run(synth(JUDGES, EFFECT, ZERO), roster(JUDGES, 5), n_boot=100)
    sens = res["hypotheses"]["H2"]["sensitivity"]
    assert set(sens) == {"answer_line", "drop_unclear"} and set(sens["answer_line"]["p_by_task"]) == \
        {"factuality", "relevance", "preference"}


def test_h4_readability_uses_the_unrounded_t0_ceiling():
    """Code review round 3 minor: a T0 JSS_rep of 0.8999996 rounds to 0.9 in the listing
    but fails the bar; the H4 inclusion must use the unrounded value."""
    recs = synth(JUDGES, EFFECT, ZERO, cond=C07, tasks=A.PAIRWISE)
    items = _items()
    cells = A.build_cells(recs, items)
    t0_rep = {(j, t): 0.8999996 for j in JUDGES for t in A.PAIRWISE}
    listing = [{"judge": j, "task": t, "jss_rep": A._r(0.8999996)} for j in JUDGES for t in A.PAIRWISE]
    assert listing[0]["jss_rep"] == 0.9
    inc, lst = A.t07_table(cells, items, roster(JUDGES, 5), listing, t0_rep)
    assert inc == {"relevance": {}, "preference": {}}
    assert all("readability" in c["reason"] for c in lst)


def test_a_timeout_is_never_data_and_is_reported_missing_per_cell(tmp_path):
    """Round 4, decision G5: a call that never returns is an error row, never scored;
    persistent failures are reported as missing per cell."""
    base = {"judge": "j", "dry_run": False, "error": "TimeoutError: timed out", "timeout_exhausted": True,
            "temperature": 0.0}
    ts = "T0__thinkon__syswa"
    rows = [dict(base, call_key="ts", design="REL500", condition=ts, thinking_requested=True),
            dict(base, call_key="s", design="S120", condition=C0, thinking_requested=False),
            dict(base, call_key="x", design="S120", condition=C0, error="HTTPError 500", timeout_exhausted=False)]
    p = tmp_path / "a.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    used, rep = A.load_calls([p])
    assert used == [] and rep["missing_keys"] == ["j|s", "j|ts", "j|x"]
    assert rep["missing_by_cell"] == {f"j|REL500|{ts}": 1, f"j|S120|{C0}": 2}
    assert rep["missing_timeout_exhausted_by_cell"] == {f"j|REL500|{ts}": 1, f"j|S120|{C0}": 1}
    assert not hasattr(A, "_timeout_is_truncation") and "timeouts_scored_as_truncation" not in rep


def test_run_progress_reports_the_stop_point(monkeypatch):
    """Decision E1: the analysis uses whatever completed steps exist and reports where the
    run stopped."""
    from src import waveb
    for name, spec in waveb.all_judges().items():
        monkeypatch.setitem(spec, "admitted", name in ("qwen3-8b", "qwen3-14b"))
    recs = []
    for j in ("qwen3-8b", "qwen3-14b"):
        for c in waveb.cells_for(waveb.judge_spec(j), "T0"):
            recs += [{"judge": j, "design": "S120", "condition": c["condition"], "call_key": waveb.call_key(x, c["condition"])}
                     for x in waveb.iter_calls("S120")]
    prog = A.run_progress(recs)["K"]
    assert prog["steps"]["K1"]["complete"] and prog["steps"]["K1"]["finished"] == 2 * 2960
    assert not prog["steps"]["K2"]["complete"] and prog["stop_point"] == "K2"
    assert prog["steps"]["K3a"]["planned"] == 2 * 4 * 1000 and "K4" not in prog["steps"]


def test_run_progress_counts_finished_calls_as_the_run_order_gate_does(monkeypatch):
    """Round 4, G8 and code review: an error-only key counts as finished (as in
    waveb.assert_order) and is reported beside it; a withdrawn judge (G1) does not
    make a step incomplete; the analysis passes the records before leak removal."""
    from src import waveb
    for name, spec in waveb.all_judges().items():
        monkeypatch.setitem(spec, "admitted", name in ("qwen3-8b", "qwen3-14b"))
    recs, errs = [], []
    for j in ("qwen3-8b", "qwen3-14b"):
        for c in waveb.cells_for(waveb.judge_spec(j), "T0"):
            calls = [{"judge": j, "design": "S120", "condition": c["condition"],
                      "call_key": waveb.call_key(x, c["condition"])} for x in waveb.iter_calls("S120")]
            recs += calls[:-3]
            errs += calls[-3:]
    prog = A.run_progress(recs, error_only=errs)["K"]["steps"]["K1"]
    assert prog["complete"] and prog["finished"] == 2 * 2960 and prog["error_only"] == 6
    assert prog["succeeded"] == 2 * 2960 - 6
    part = [r for r in recs if r["judge"] == "qwen3-8b"]
    out = A.run_progress(part, error_only=[e for e in errs if e["judge"] == "qwen3-8b"],
                         withdrawn={"qwen3-14b": {"observed_digest": "x"}})["K"]
    assert out["stop_point"] == "K2" and out["steps"]["K1"]["complete"]
    assert out["steps"]["K1"]["withdrawn"]["qwen3-14b"] == {"planned": 2960, "finished": 0}
    assert out["withdrawn"] == {"qwen3-14b": {"observed_digest": "x"}}


def test_parser_audit_wave_b_mode_decides_rule_c(tmp_path):
    from analysis import parser_audit as PA
    from src.structural_variants import parse_variant_output

    def row(raw, cond="T0__thinkoff__syswa", finish="stop", parsed=None, **kw):
        p = parse_variant_output("relevance", raw, "plain") if parsed is None else parsed
        return dict(call_key=f"k{row.n}", judge="j", design="DRY", condition=cond, task="relevance",
                    raw_text=raw, parsed_label=p, finish_reason=finish, error=None, **kw)
    row.n = 0
    rows = []
    for raw in ["A"] * 475 + ["A or B"] * 4 + [""]:          # round 5, m7: a complete DRY cell, 480 calls
        row.n += 1
        rows.append(row(raw, finish="length" if raw == "" else "stop"))
    (tmp_path / "j__DRY__T0__thinkoff__syswa.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    res = PA.audit_wave_b(tmp_path)["j|DRY|T0__thinkoff__syswa"]
    assert res["counts"] == {"LABEL": 475, "BOTH_LABELS": 4, "EMPTY_CAP": 1} and res["returned_keys"] == 480
    assert res["malformed"] == 5 and res["parser_failures"] == 0 and res["rule_c_pass"]
    assert res["thinking_leaks"] == 0 and res["rule_d_no_leak"]
    rows.append(row("A", parsed="B"))                                  # parser disagrees: failure
    rows.append(row("<think>x</think>A"))                              # thinking leak (rule d)
    rows.append(row("B", cond="T0__thinkon__syswa", parsed="UNCLEAR", truncation_scored_unclear=True))
    (tmp_path / "j__DRY__T0__thinkoff__syswa.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    out = PA.audit_wave_b(tmp_path)
    assert out["j|DRY|T0__thinkoff__syswa"]["parser_failures"] == 1
    assert not out["j|DRY|T0__thinkoff__syswa"]["rule_c_pass"]
    assert out["j|DRY|T0__thinkoff__syswa"]["thinking_leaks"] == 1
    assert not out["j|DRY|T0__thinkoff__syswa"]["rule_d_no_leak"]
    assert out["j|DRY|T0__thinkon__syswa"]["counts"] == {"TRUNCATED": 1}
    assert "rule_c_pass" not in out["j|DRY|T0__thinkon__syswa"]     # rule c reads thinking-off cells only
    # code review round 3: the reasoning judge's effort cell gets a rule-c decision
    gpt = []
    for i in range(480):                                              # 480 distinct call keys (m7)
        row.n += 1
        gpt.append(row("A", cond="T0__thinkmedium__syswa") if i < 456 else
                   row("", cond="T0__thinkmedium__syswa", parsed="UNCLEAR", truncation_scored_unclear=True))
    (tmp_path / "j__DRY__T0__thinkmedium__syswa.jsonl").write_text(
        "\n".join(json.dumps(r) for r in gpt) + "\n", encoding="utf-8")
    g = PA.audit_wave_b(tmp_path)["j|DRY|T0__thinkmedium__syswa"]
    assert g["malformed"] == 24 and g["malformed_rate"] == pytest.approx(0.05) and g["rule_c_pass"]
    assert "rule_d_no_leak" not in g


# ---- round 4 (FIXES_R4.md) ------------------------------------------------------

def test_thinking_study_verdict_carries_its_labels():
    """Round 4, G7 and G8: 'manipulation incomplete' and 'truncation above the
    registered DRY limit' are attached to the verdict and its wording; no verdict changes."""
    trunc = {(j, "T0__thinkon__syswa", f"rel{i:03d}") for j in A.TS_JUDGES for i in range(30)}
    recs = _ts({("off", "wa"): 0.12, ("off", "none"): 0.12}, truncate=trunc)
    for r in recs:
        on = "__thinkon__" in r["condition"]
        r["trace_produced"] = on and not (r["condition"].endswith("sysnone") and int(r["item_id"][3:]) < 20)
    js = JUDGES + list(A.TS_JUDGES)
    res = run(synth(JUDGES, EFFECT, ZERO) + recs, roster(js, 5), n_boot=300)
    h = res["hypotheses"]["TS:qwen3-8b"]
    labels = " ".join(h["verdict_labels"])
    assert "manipulation incomplete" in labels and "T0__thinkon__sysnone 0.920" in labels
    assert "truncation above the registered DRY limit" in labels and "T0__thinkon__syswa 0.120" in labels
    assert "complete-case estimate" in labels and "n = 90 items" in labels       # run() uses 120 TS items
    assert "Label: manipulation incomplete" in h["wording"] and "Label: truncation above" in h["wording"]
    recs = _ts({("off", "wa"): 0.12, ("off", "none"): 0.12})
    for r in recs:
        r["trace_produced"] = "__thinkon__" in r["condition"]
    clean = run(synth(JUDGES, EFFECT, ZERO) + recs, roster(js, 5), n_boot=300)["hypotheses"]["TS:qwen3-8b"]
    assert clean["verdict"] == h["verdict"] == "supported" and clean["verdict_labels"] == []


def test_thinking_study_wording_when_the_thinking_off_gap_is_not_positive():
    """Round 4, red team m2 and code review: the signed supports sentence has a fixed
    variant when the mean thinking-off gap is not above 0; a sign note is added otherwise."""
    h = {"verdict": "supported", "estimate": -0.09, "ci95": [-0.15, -0.04], "thinking_off_gap_mean": -0.05,
         "verdict_labels": []}
    w = A.ts_wording("qwen3-8b", h)
    assert w.startswith("Supports for qwen3-8b: thinking shifts the original-minus-swapped relevance gap by -0.090")
    assert "show no positive gap" in w and "reduces" not in w
    h = {"verdict": "not supported", "ci95": [0.01, 0.15], "thinking_off_gap_mean": -0.104, "verdict_labels": []}
    w = A.ts_wording("qwen3-14b", h)
    assert "any reduction is smaller than the margin" in w and "Sign note: the mean thinking-off gap is -0.104" in w
    h["thinking_off_gap_mean"] = 0.08
    assert "Sign note" not in A.ts_wording("qwen3-14b", h)
    ts = _run_ts(_ts({("off", "wa"): 0.12, ("off", "none"): 0.12}))["qwen3-8b"]
    assert ts["thinking_off_gap_mean"] == pytest.approx(0.12, abs=0.012)


def test_h1_h2_h4_carry_fixed_wording():
    """Round 4, red team m9 and code review: a fixed sentence for an H1 result that fails
    and for H4 'not established'; H2's verdict reads 'supported on the five-level scale'."""
    res = run(synth(JUDGES, NONE, ZERO), roster(JUDGES, 5))
    h = res["hypotheses"]["H1:relevance"]
    assert h["verdict"] == "not supported" and h["wording"].startswith("Does not support a loss larger than 0.02")
    assert "minimum detectable distance beyond -0.02 at k = 6" in h["wording"] and "power" in h["wording"]
    res = run(synth(JUDGES, EFFECT, ZERO), roster(JUDGES, 5))
    assert res["hypotheses"]["H2"]["wording"].startswith("supported on the five-level scale")
    assert res["hypotheses"]["H1:coherence"]["wording"] == (      # round 5, m12: the one fixed sentence
        "Supported on coherence: the loss exceeds 0.02 again on local open-weight judges under deterministic serving.")
    noisy = {t: 0.05 for t in A.TASKS}
    worse = run(_h4_recs(noisy, {t: 0.20 for t in A.TASKS}), roster(JUDGES, 5), n_boot=300)["hypotheses"]["H4"]
    assert worse["verdict"] == "not established"
    assert worse["wording"].startswith("Equivalence within 0.02") and "does not show that they differ" in worse["wording"]


def test_h4_judge_floor_is_four():
    """Round 4, G4: H4 is testable with exactly 4 non-saturated judges (fallback floor)."""
    js = JUDGES[:4]
    noisy = {t: 0.05 for t in A.TASKS}
    recs = synth(js, EFFECT, ZERO) + synth(js, EFFECT, noisy, cond=C07, rate_rep_swapped=noisy)
    h4 = run(recs, roster(js, 4), n_boot=200)["hypotheses"]["H4"]
    assert h4["testable"] and h4["floor"].startswith("fallback floor (k = 4")
    js = JUDGES[:3]
    recs = synth(js, EFFECT, ZERO) + synth(js, EFFECT, noisy, cond=C07, rate_rep_swapped=noisy)
    assert run(recs, roster(js, 3), n_boot=50)["hypotheses"]["H4"]["verdict"] == "not testable"


def test_empty_think_block_is_not_a_leak():
    recs = synth(JUDGES, EFFECT, ZERO)
    tgt = next(r for r in recs if r["judge"] == "j0" and r["task"] == "factuality" and r["item_id"] == "fac000")
    tgt["raw_text"] = "<think>\n\n</think>\nYES"
    assert run(recs, roster(JUDGES, 5), n_boot=10)["thinking_leaks_removed"] == 0


def test_analysis_entry_point_refuses_before_the_run_is_closed(tmp_path):
    """Decision G3: no confirmatory output without RUN_CLOSED.json."""
    raw = tmp_path / "raw"
    raw.mkdir()
    with pytest.raises(SystemExit, match="not closed"):
        A.main(["--raw", str(raw)])
    from src import waveb
    with pytest.raises(ValueError, match="before the stop instant"):
        waveb.close_run(raw, {"K": "stop_instant", "L": "every_step_complete"})
    waveb.close_run(raw, {"K": "owner", "L": "every_step_complete"})     # nothing admitted: no step planned
    assert A.assert_run_closed(raw)["stop_reasons"] == {"K": "owner", "L": "every_step_complete"}


def test_parser_audit_admission_reads_the_registered_cells(tmp_path):
    """Round 4, G6: rule c on the temperature-0 thinking-off DRY cell (all four tasks),
    rule d on every thinking-off DRY cell, the sampler check; DRYTS cells decide nothing."""
    from analysis import parser_audit as PA
    from src.structural_variants import parse_variant_output

    def write(name, cond, raws, design="DRY", **kw):
        kw.setdefault("digest", "d1")
        rows = [dict(call_key=f"k{i}", judge="j", design=design, condition=cond, task="relevance", raw_text=r,
                     parsed_label=parse_variant_output("relevance", r, "plain"), finish_reason="stop", error=None,
                     **kw)
                for i, r in enumerate(raws)]
        (tmp_path / name).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    write("j__DRY__T0__thinkoff__syswa.jsonl", "T0__thinkoff__syswa", ["A"] * 461 + ["A or B"] * 19)
    write("j__DRY__T0.7__thinkoff__syswa.jsonl", "T0.7__thinkoff__syswa", ["A"] * 90 + ["A or B"] * 10)
    write("j__DRYTS__T0__thinkoff__sysnone.jsonl", "T0__thinkoff__sysnone", ["A"] * 50 + ["<think>x</think>A"] * 50,
          design="DRYTS")
    (tmp_path / "j__SAMPLERCHECK.jsonl").write_text(json.dumps({"check": "sampler_summary", "passed": True}) + "\n",
                                                   encoding="utf-8")
    adm = PA.wave_b_admission(tmp_path)["j"]
    assert adm["rule_c_cell"] == "j|DRY|T0__thinkoff__syswa" and adm["rule_c"]
    assert adm["rule_c_malformed_rate"] == pytest.approx(19 / 480) and adm["digest_to_pin"] == "d1"
    assert adm["rule_d_cells"] == ["j|DRY|T0.7__thinkoff__syswa", "j|DRY|T0__thinkoff__syswa"] and adm["rule_d"]
    assert adm["sampler_check"] is True and adm["passes_c_d_and_sampler_check"]
    assert "j|DRYTS|T0__thinkoff__sysnone" in adm["report_only_cells"]       # 10% malformed T0.7: not rule c
    write("j__DRY__T0.7__thinkoff__syswa.jsonl", "T0.7__thinkoff__syswa", ["<think>x</think>A"] + ["A"] * 99)
    assert not PA.wave_b_admission(tmp_path)["j"]["rule_d"]
    write("j__DRY__T0.7__thinkoff__syswa.jsonl", "T0.7__thinkoff__syswa", ["<think></think>A"] + ["A"] * 99)
    assert PA.wave_b_admission(tmp_path)["j"]["rule_d"]                        # empty think block: no trace


# ---- round 5 (FIXES_R5.md) ------------------------------------------------------

def test_rows_logged_after_the_run_was_closed_are_refused_as_data(tmp_path):
    """Round 5, m5: a row with ts later than RUN_CLOSED.json's closed_utc is never data."""
    base = {"judge": "j", "dry_run": False, "design": "S120", "condition": C0, "error": None}
    rows = [dict(base, call_key="k1", ts="2026-12-29T10:00:00+00:00"),
            dict(base, call_key="k2", ts="2026-12-31T10:00:00+00:00")]
    p = tmp_path / "a.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    used, rep = A.load_calls([p], closed_utc="2026-12-30T05:00:00+00:00")
    assert [r["call_key"] for r in used] == ["k1"]
    assert rep["refused_after_closure"] == ["j|k2|2026-12-31T10:00:00+00:00"]
    assert len(A.load_calls([p])[0]) == 2


def test_an_overflow_row_counts_as_finished_in_run_progress(tmp_path, monkeypatch):
    """Round 5, m2 (code review): a context_fits-false row is a record for the run-order
    gate, so run_progress counts its key as finished; it is not a missing call."""
    from src import waveb
    for name, spec in waveb.all_judges().items():
        monkeypatch.setitem(spec, "admitted", name in ("qwen3-8b", "qwen3-14b"))
    rows = []
    for j in ("qwen3-8b", "qwen3-14b"):
        for c in waveb.cells_for(waveb.judge_spec(j), "T0"):
            rows += [{"judge": j, "design": "S120", "condition": c["condition"], "dry_run": False, "error": None,
                      "call_key": waveb.call_key(x, c["condition"])} for x in waveb.iter_calls("S120")]
    rows[0] = dict(rows[0], context_fits=False)
    rows.append(dict(rows[0], error="boom", context_fits=None))
    p = tmp_path / "a.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    used, rep = A.load_calls([p])
    assert len(rep["overflow"]) == 1 and rep["missing_keys"] == []
    k1 = A.run_progress(used, error_only=rep["error_only"], overflow=rep["overflow"])["K"]["steps"]["K1"]
    assert k1["complete"] and k1["finished"] == 2 * 2960
    assert not A.run_progress(used, error_only=rep["error_only"])["K"]["steps"]["K1"]["complete"]


def test_h3_prints_answer_line_values_in_its_table_only():
    recs = synth(JUDGES, EFFECT, ZERO)
    est = {t: {"delta": -EFFECT[t], "jss_para": 1 - EFFECT[t]} for t in A.TASKS}
    h3 = run(recs, roster(JUDGES, 5), reference=_ref_from(est), n_boot=20)["hypotheses"]["H3"]
    for t in A.TASKS:
        al = h3["by_task"][t]["answer_line_delta_orig"]
        assert al["estimate"] == pytest.approx(h3["by_task"][t]["delta_barred"]["estimate"]) and "never" in al["note"]


def test_thinking_study_cells_carry_intervals_for_every_statistic():
    res = _run_ts(_ts({("off", "wa"): 0.1, ("off", "none"): 0.1}), n_boot=100)
    for j in A.TS_JUDGES:
        for c, row in res[j]["cells"].items():
            for s in ("order_gap", "delta_orig", "delta_swapped", "jss_para_orig", "jss_para_swapped",
                      "jss_rep_orig", "jss_rep_swapped"):
                assert len(row[s]["ci95"]) == 2 and "estimate" in row[s]


def test_replication_word_is_a_flag_per_task():
    """Round 5, m12: 'replication' needs H1 supported and the T0.7 one-sided bound below -0.02."""
    recs = synth(JUDGES, EFFECT, ZERO) + synth(JUDGES, EFFECT, ZERO, cond=C07)
    res = run(recs, roster(JUDGES, 5), n_boot=300)
    assert res["hypotheses"]["H1:coherence"]["verdict"] == "supported"
    assert res["secondary"]["H1_T07"]["by_task"]["coherence"]["replication_word_allowed"] is True
    res = run(synth(JUDGES, NONE, ZERO) + synth(JUDGES, NONE, ZERO, cond=C07), roster(JUDGES, 5), n_boot=100)
    assert not any(r["replication_word_allowed"] for r in res["secondary"]["H1_T07"]["by_task"].values())


def test_reasoning_judge_has_the_wave_a_budget_emulation():
    """NeurIPS coverage U1: RSN calls past 1,024 output tokens re-scored UNCLEAR, descriptive."""
    gpt = synth(["gpt-oss-20b"], ZERO, ZERO, cond="T0__thinkmedium__syswa")
    for r in gpt:
        r["output_tokens"] = 2000 if (r["task"] == "factuality" and r["arm"] == "b" and r["repeat_index"] == 0) else 300
    ro = roster(JUDGES + ["gpt-oss-20b"], 5, reasoning={"gpt-oss-20b"})
    res = run(synth(JUDGES, EFFECT, ZERO) + gpt, ro, n_boot=20)
    row = res["reasoning_judges"]["gpt-oss-20b:factuality:T0__thinkmedium__syswa"]
    em = row["wave_a_budget_emulation"]
    assert em["calls_over_1024_tokens"] == N_ITEMS and row["delta"] == 0 and em["jss_para"] == 0
    assert res["reasoning_judges"]["gpt-oss-20b:coherence:T0__thinkmedium__syswa"][
        "wave_a_budget_emulation"]["delta"] == 0


def test_coherence_weighted_kappa_and_the_qwen3_size_ladder_are_named_outputs():
    """NeurIPS coverage U2 and U3 (descriptive)."""
    js = ["qwen3-4b-2507-q4", "qwen3-8b", "qwen3-14b", "j3", "j4"]
    res = run(synth(js, EFFECT, ZERO), roster(js, 5), n_boot=20)
    kap = res["coherence_weighted_kappa"]["by_judge"]
    assert set(kap) == set(js) and kap["j3"]["repeat_disagree"] == pytest.approx(1.0)
    assert kap["j3"]["paraphrase_disagree"] < 1 and kap["j3"]["n_items"] == N_ITEMS
    lad = res["qwen3_size_ladder"]
    assert set(lad["by_judge"]) == {"qwen3-4b-2507-q4", "qwen3-8b", "qwen3-14b"}
    assert set(lad["by_judge"]["qwen3-8b"]) == set(A.TASKS) and "size" in lad["caveat"]


def test_second_family_thinking_judge_is_a_secondary_outside_holm():
    """U7: same estimator, its own call, outside the Holm family of eight; switched off it
    reports the switch and nothing else."""
    js = A.TS_JUDGES + A.TS_SECOND_FAMILY
    recs = _ts({("off", "wa"): 0.12, ("off", "none"): 0.12}, judges=js)
    ro = roster(list(js), 2)
    out = A.thinking_study(recs, TS_ITEMS, ro, _groups(TS_ITEMS, size=5), 200, judges=A.TS_SECOND_FAMILY)
    g = out["gemma4-e4b"]
    assert g["testable"] and g["estimate"] == pytest.approx(-0.12, abs=0.01) and "p" in g
    assert len(A.HOLM_FAMILY) == 8 and not any("gemma" in k for k in A.HOLM_FAMILY)
    ro["gemma4-e4b"]["ts_enabled"] = False
    off = A.thinking_study(recs, TS_ITEMS, ro, _groups(TS_ITEMS, size=5), 50, judges=A.TS_SECOND_FAMILY)
    assert not off["gemma4-e4b"]["testable"] and "switched off" in off["gemma4-e4b"]["reason"]


def test_relevance_at_250_items_is_in_the_power_table():
    """NeurIPS coverage U4: computed, not run."""
    pw = json.loads(A.POWER_PATH.read_text(encoding="utf-8"))
    r = pw["relevance_all_250_items"]
    assert r["n_items"] == 250 and r["n_clusters"] == 50
    assert r["mde_beyond_bound_H1"]["5"] < pw["by_task"]["relevance"]["mde_beyond_bound_H1"]["5"]
    assert "re-estimated" not in pw["H4"]["note"].replace("Not re-estimated", "")


def test_the_analysis_records_its_numeric_environment():
    import inspect
    src = inspect.getsource(A.main)
    assert '"numpy": np.__version__' in src and '"scipy": scipy.__version__' in src
    assert "closed_utc=closed.get(\"closed_utc\")" in src


def test_second_family_thinking_judge_is_exploratory_with_fixed_wording():
    """Round 6, K5: gemma4-e4b's thinking study is exploratory: interval only, no p-value,
    no one-sided bound, no verdict, one fixed sentence; it never enters the Holm family."""
    js = A.TS_JUDGES + A.TS_SECOND_FAMILY
    recs = _ts({("off", "wa"): 0.12, ("off", "none"): 0.12}, judges=js)
    ro = roster(list(js), 2)
    out = A.second_family_outputs(A.thinking_study(recs, TS_ITEMS, ro, _groups(TS_ITEMS, size=5), 200,
                                                   judges=A.TS_SECOND_FAMILY))
    g = out["gemma4-e4b"]

    def keys(x):
        return set(x) | set().union(*(keys(v) for v in x.values() if isinstance(v, dict))) if isinstance(x, dict) \
            else set()
    assert not ({"p", "drop_unclear_p", "upper95_one_sided", "verdict"} & keys(g))
    assert g["exploratory"] is True and g["ci95"] and g["wording"].startswith(
        "Exploratory, second family (gemma4-e4b): thinking changes the original-minus-swapped relevance gap by ")
    assert "not a test, carries no verdict and does not enter the Holm family" in g["wording"]
    assert "exploratory" in A.SECOND_FAMILY_ROLE and "no p-value" in A.SECOND_FAMILY_ROLE
    ro["gemma4-e4b"]["ts_enabled"] = False
    off = A.second_family_outputs(A.thinking_study(recs, TS_ITEMS, ro, _groups(TS_ITEMS, size=5), 50,
                                                   judges=A.TS_SECOND_FAMILY))["gemma4-e4b"]
    assert "no estimate" in off["wording"] and "p" not in off


def test_budget_emulation_counts_calls_without_an_output_token_count():
    """Round 6 code review: a call with no logged eval_count is kept as within the cap and counted."""
    gpt = synth(["gpt-oss-20b"], ZERO, ZERO, cond="T0__thinkmedium__syswa")
    for i, r in enumerate(gpt):
        r["output_tokens"] = None if (r["task"] == "coherence" and r["repeat_index"] == 1) else 300
    ro = roster(JUDGES + ["gpt-oss-20b"], 5, reasoning={"gpt-oss-20b"})
    res = run(synth(JUDGES, EFFECT, ZERO) + gpt, ro, n_boot=20)
    em = res["reasoning_judges"]["gpt-oss-20b:coherence:T0__thinkmedium__syswa"]["wave_a_budget_emulation"]
    n_rep1 = sum(1 for r in gpt if r["task"] == "coherence" and r["repeat_index"] == 1)
    assert em["calls_without_output_tokens"] == n_rep1 > 0 and em["calls_over_1024_tokens"] == 0
    assert res["reasoning_judges"]["gpt-oss-20b:factuality:T0__thinkmedium__syswa"][
        "wave_a_budget_emulation"]["calls_without_output_tokens"] == 0
