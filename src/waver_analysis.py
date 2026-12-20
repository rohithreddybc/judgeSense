"""
JudgeSense Wave R analysis: exploratory, descriptive, no verdicts.

Rules: docs/WAVE_R_PREREGISTRATION.md section 5. Every estimator is the frozen
Wave B one (src/waveb_analysis.py): call loading, record checks, thinking-leak
removal, cells, clusters, the support floor and readability bar, the
source-record cluster bootstrap with judges fixed, and percentile intervals.
Wave R adds only the per-judge and pooled descriptive tables and the fixed
sentences. Nothing here computes a p-value, a one-sided bound or a verdict, and
nothing enters the Wave B Holm family or changes a Wave B output.

Run once, after RUN_CLOSED.json exists in the Wave R raw directory:
    python -m src.waver_analysis            # writes data/results_waveR/analysis_waveR.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO))
sys.path.insert(0, str(_REPO / "src"))

from src import waveb, waver  # noqa: E402
from src import waveb_analysis as wa  # noqa: E402  (frozen)

TASKS = wa.TASKS
ROLE = ("Wave R: exploratory results for four additional judges; descriptive estimates with 95% intervals only; no p-value, "
        "no one-sided bound, no verdict; outside the Wave B Holm family; changes no Wave B output. "
        "Recency is not addressed by Wave B or Wave R; the Wave R judges do not count toward decision D7, alone or "
        "together with the Wave B judges.")


def analysis_roster(admitted: Dict[str, bool], basis: Optional[Dict[str, str]] = None) -> Dict[str, dict]:
    """The roster shape waveb_analysis expects, for Wave R judges; `admitted` comes from
    waver.admission on the DRY output."""
    out = {}
    for name, s in waver.all_judges().items():
        out[name] = {"vendor": s["vendor"], "cls": None, "reasoning": bool(s.get("reasoning")),
                     "admitted": bool(admitted.get(name)), "released": s.get("released"),
                     "wave_a_judge": s.get("wave_a_judge"), "tier": s["tier"],
                     "verdict_basis": (basis or {}).get(name)}
    return out


def _interval(rep: np.ndarray) -> List[float]:
    return [wa.q(rep, 0.025), wa.q(rep, 0.975)]


def _fmt(x: float) -> str:
    return "nan" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.3f}"


def judge_sentence(judge: str, info: dict, task: str, temp_label: str, est: float, ci: List[float]) -> str:
    return (f"Exploratory (Wave R, {judge}): at {temp_label} the position-balanced DeltaJSS on {task} is "
            f"{_fmt(est)} [{_fmt(ci[0])}, {_fmt(ci[1])}] (95% interval, items resampled by source record, judge "
            "fixed); this is not a test, carries no verdict and does not count toward decision D7.")


def pooled_sentence(k: int, task: str, temp_label: str, est: float, ci: List[float]) -> str:
    return (f"Exploratory (Wave R, k = {k} judges): the mean position-balanced DeltaJSS on {task} at {temp_label} "
            f"is {_fmt(est)} [{_fmt(ci[0])}, {_fmt(ci[1])}] (95% interval, judges fixed); this is not a test, "
            "carries no verdict, does not enter the Wave B Holm family, does not change any Wave B verdict and does "
            "not count toward decision D7.")


def no_estimate_sentence(judge: str, task: str, temp_label: str, reason: str) -> str:
    return f"Exploratory (Wave R, {judge}): no estimate on {task} at {temp_label.split(',')[0]} ({reason})."


def _wave_a_pi(reference: Optional[dict], task: str, k: int) -> Optional[List[float]]:
    """Wave A 95% prediction interval for a mean of k judges (barred reference, original
    order), as in the Wave B H3 table; printed beside the original-order value, no verdict."""
    from scipy import stats as sps
    ref = (reference or {}).get("barred", {}).get(task, {}).get("delta")
    if not ref or ref.get("n", 0) < 2 or k < 1:
        return None
    half = sps.t.ppf(0.975, ref["n"] - 1) * ref["sd"] * math.sqrt(1 / k + 1 / ref["n"])
    return [ref["mean"] - half, ref["mean"] + half]


def _arm_block(cells, cells_al, inc: Dict[str, Dict[str, str]], listing: List[dict], roster, items, groups,
               n_boot: int, temp_label: str, reference: Optional[dict]) -> dict:
    """Per-judge and pooled estimates for one arm, from one replicate set (a new generator
    from the fixed seed; draws per task in the fixed task order)."""
    W = wa.draw_weights(np.random.default_rng(wa.SEED), items, "source", groups, n_boot)
    A = wa.arrays_of(cells, inc, items)
    A_al = wa.arrays_of(cells, inc, items, label_cells=cells_al)
    A_drop = wa.arrays_of(cells, inc, items, policy="drop")
    out = {"per_judge": {}, "pooled": {}, "excluded": [], "sentences": []}
    for row in listing:
        if not row.get("included"):
            out["excluded"].append(row)
            out["sentences"].append(no_estimate_sentence(row["judge"], row["task"], temp_label,
                                                         row.get("reason") or "not included"))
    listed = {(r["judge"], r["task"]) for r in listing}
    for j in sorted(roster):
        for t in TASKS:
            if (j, t) not in listed:   # a planned cell with no row: not admitted, cut or withdrawn
                b = roster[j].get("verdict_basis")
                reason = (("not admitted: " + b if b else "not admitted") if not roster[j]["admitted"]
                          else "no call issued (cut or withdrawn)")
                out["excluded"].append({"judge": j, "task": t, "included": False, "reason": reason})
                out["sentences"].append(no_estimate_sentence(j, t, temp_label, reason))
    for t in TASKS:
        for j, a in sorted(A[t].items()):
            rep = wa.STATS["delta"](a, W[t])
            st = wa.cell_stats(a)
            est = wa.point(a, "delta")
            pj = {"delta": est, "ci95": _interval(rep),
                  "delta_original_order": st["delta_orig"],
                  "ci95_original_order": _interval(wa.STATS["delta_orig"](a, W[t])),
                  "jss_para": st["jss_para"], "jss_rep": st["jss_rep"], "n_clusters": st["n_clusters"],
                  "sensitivity_points": {"answer_line": wa.point(A_al[t][j], "delta"),
                                         "drop_unclear": wa.point(A_drop[t][j], "delta")},
                  "wave_a_pi95_k1_original_order": _wave_a_pi(reference, t, 1)}
            out["per_judge"][f"{j}:{t}"] = pj
            out["sentences"].append(judge_sentence(j, roster[j], t, temp_label, est, pj["ci95"]))
        k = len(A[t])
        if k >= 3:   # at least one judge released before the Wave A window ended, so no mean by release date
            rep = wa.pooled(A[t], W[t], "delta")
            est = float(np.mean([wa.point(a, "delta") for a in A[t].values()]))
            row = {"k": k, "judges": sorted(A[t]), "delta": est, "ci95": _interval(rep),
                   "delta_original_order": float(np.mean([wa.point(a, "delta_orig") for a in A[t].values()]))}
            out["pooled"][t] = row
            out["sentences"].append(pooled_sentence(k, t, temp_label, est, row["ci95"]))
        else:
            out["pooled"][t] = {"k": k, "judges": sorted(A[t]),
                                "reason": "fewer than 3 included judges: per-judge values only"}
    return out


def t07_inclusion(cells, items, roster, t0_rep: Dict[tuple, float]):
    """The Wave B rule for the temperature-0.7 secondary: the T07 cell meets the support
    floor and the same judge's T0 cell meets the readability bar; no reasoning judge; no
    saturation exclusion."""
    inc: Dict[str, Dict[str, str]] = {t: {} for t in TASKS}
    listing = []
    for (judge, cond, task), cell in sorted(wa._arm_cells(cells, "S120", "T07").items()):
        st = wa.cell_stats(wa.cell_arrays(cell, task, items[task]))
        t0c = t0_rep.get((judge, task), float("nan"))
        if roster.get(judge, {}).get("reasoning"):
            ok, why = False, "reasoning model"
        elif st["n_clusters"] < wa.SUPPORT_FLOOR:
            ok, why = False, f"support {st['n_clusters']} < {wa.SUPPORT_FLOOR} clusters"
        elif not t0c >= wa.READ_BAR:
            ok, why = False, "readability bar of the T0 cell not met (or no T0 cell)"
        else:
            ok, why = True, None
        listing.append({"judge": judge, "condition": cond, "task": task, "included": ok, "reason": why,
                        **{k: wa._r(v) for k, v in st.items()}})
        if ok:
            inc[task][judge] = cond
    return inc, listing


def run_progress(records: Sequence[dict], admitted: Dict[str, bool], error_only: Sequence[dict] = (),
                 withdrawn: Optional[dict] = None) -> dict:
    """Planned and finished calls per judge and cell (a call with a successful record, or an
    error-only key, is finished as the run-order gate counts it)."""
    have: Dict[tuple, set] = {}
    for r in list(records) + [dict(e) for e in error_only]:
        have.setdefault((r["judge"], r["condition"]), set()).add(r["call_key"])
    out = {}
    for j, s in sorted(waver.all_judges().items()):
        if not admitted.get(j):
            out[j] = {"admitted": False}
            continue
        row = {"admitted": True, "withdrawn": bool((withdrawn or {}).get(j)), "cells": {}}
        for arm in s["arms"]:
            for c in waveb.cells_for(s, arm):
                want = waver.planned_keys(c["condition"])
                row["cells"][c["condition"]] = {"planned": len(want),
                                                "finished": len(want & have.get((j, c["condition"]), set()))}
        out[j] = row
    return out


def analyse(records: Sequence[dict], admitted: Dict[str, bool], items=None, groups=None,
            reference: Optional[dict] = None, n_boot: int = wa.N_BOOT, load_report: Optional[dict] = None,
            withdrawn: Optional[dict] = None, basis: Optional[Dict[str, str]] = None) -> dict:
    items = items or wa.s120_items()
    groups = groups or wa.source_groups()
    roster = analysis_roster(admitted, basis)
    dropped: Dict[str, int] = {}   # rows of a judge whose earliest DRY verdict is not admitted (a branch)
    for r in records:   # a judge outside the roster is not dropped: check_records refuses it
        if r.get("judge") in admitted and not admitted[r.get("judge")]:
            dropped[r.get("judge")] = dropped.get(r.get("judge"), 0) + 1
    records = [r for r in records if r.get("judge") not in dropped]
    coverage = wa.check_records(records, roster)          # refuses unadmitted judges and unregistered cells
    bad = sorted(arm for arm in coverage if arm not in waver.ALLOWED_ARMS)
    if bad:
        raise ValueError(f"rows of arms {bad} are not Wave R arms")
    for r in records:
        if r.get("wave") != waver.WAVE:
            raise ValueError(f"{r.get('judge')}|{r.get('call_key')}: not a Wave R row")
    all_records = list(records)
    records, n_leak = wa.remove_thinking_leaks(records)
    cells = wa.build_cells(records, items, "parsed_label", "S120")
    cells_al = wa.build_cells(records, items, "parsed_label_answerline", "S120")
    inc0, list_t0 = wa.t0_table(cells, items, roster)
    t0_rep = wa.t0_ceilings(cells, items)
    inc07, list_t07 = t07_inclusion(cells, items, roster, t0_rep)
    out = {"role": ROLE, "coverage": coverage, "thinking_leaks_removed": n_leak,
           "rows_excluded_judge_not_admitted": dict(sorted(dropped.items())),
           "admitted": {j: bool(v) for j, v in admitted.items()},
           "inference": {"unit": "source record clusters; judges fixed", "n_boot": n_boot, "seed": wa.SEED},
           "cells_T0": list_t0, "cells_T0.7": list_t07,
           "reading_T0": ("At temperature 0, as in Wave B, the repeat ceiling measures serving nondeterminism only, so DeltaJSS "
                          "is close to the paraphrase flip rate with a minus sign.")}
    out["T0"] = _arm_block(cells, cells_al, inc0, list_t0, roster, items, groups, n_boot, "temperature 0",
                           reference)
    out["T07"] = _arm_block(cells, cells_al, inc07, list_t07, roster, items, groups, n_boot,
                            "temperature 0.7, where the repeat ceiling is a noise floor,", reference)
    out["temperature_0.7_vs_0"] = wa.paired_contrast(cells, items, groups, "T0", "T07", n_boot)
    out["reasoning_judges"] = wa.reasoning_table(cells, items, roster, groups, n_boot, records=records)
    out["accuracy"] = wa.accuracy_table(records)
    out["label_histograms"] = wa.label_histograms(records)
    out["truncation"] = wa.truncation_table(records)
    out["unparseable"] = {f"{j}:{t}": wa.unparseable_table(records, "S120", "T0", t, {j})
                          for t in TASKS for j in sorted(inc0[t])}
    out["run_progress"] = run_progress(all_records, admitted, (load_report or {}).get("error_only", ()),
                                       withdrawn)
    out["withdrawn_judges"] = withdrawn or {}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Wave R analysis (exploratory; run once after the run is closed).")
    ap.add_argument("--raw", default=str(waver.OUT_DIR))
    ap.add_argument("--dry", default=str(waver.DRYRUN_DIR))
    ap.add_argument("--out", default=str(waver.RESULTS_DIR / "analysis_waveR.json"))
    a = ap.parse_args(argv)
    closed = waveb.run_closed([Path(a.raw)])
    if closed is None or closed.get("wave") != waver.WAVE:
        raise SystemExit(f"{Path(a.raw) / waver.RUN_CLOSED_FILE} (Wave R) is missing: the run is not closed")
    waver.assert_frozen()
    waveb.assert_frozen(require_analysis_inputs=True)
    adm = {j: waver.admission(j, None, Path(a.dry)) for j in waver.all_judges()}
    admitted = {j: v["admitted"] for j, v in adm.items()}
    basis = {j: ((waver._verdicts(j, Path(a.dry)) or [{}])[0].get("basis") or "no DRY verdict") for j in adm}
    records, report = wa.load_calls(sorted(Path(a.raw).glob("*__*__T*.jsonl")), closed_utc=closed.get("closed_utc"))
    unverdicted = sorted({r.get("judge") for r in records if r.get("judge") in adm
                          and not adm[r.get("judge")]["has_dry_verdict"]})
    if unverdicted:   # benchmark rows without a DRY verdict: the DRY outputs were not merged (--merge-dry)
        raise SystemExit(f"judges with benchmark rows but no DRY verdict in {a.dry}: {unverdicted}; "
                         "merge the DRY outputs first")
    ref = json.loads(wa.REFERENCE_PATH.read_text(encoding="utf-8"))
    res = analyse(records, admitted, reference=ref, load_report=report,
                  withdrawn=waveb.withdrawn_judges([Path(a.raw)]), basis=basis)
    import platform
    import scipy
    res["run_closed"] = closed
    res["environment"] = {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__}
    res["load_report"] = {k: (v if not isinstance(v, list) else {"n": len(v), "keys": v[:50]})
                          for k, v in report.items()}
    text = json.dumps(res, indent=1, sort_keys=True, default=float)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(text + "\n", encoding="utf-8")
    print(res["role"])                                   # the fixed role and sentences first, in full
    print(res["reading_T0"])
    for arm in ("T0", "T07"):
        for line in res[arm]["sentences"]:
            print(line)
    print(f"full output: {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
