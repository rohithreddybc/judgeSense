"""Relevance results re-scored without the position confound (2026-12-12).

WHY

In the released relevance data every original-order row carries the correct
passage at A (250 rows per judge) and every swapped row carries it at B. The
repeat arm exists only on original rows, so the paper's DeltaJSS for relevance
(regenerate_results._repeat_delta) is measured entirely on rows where the
answer sits at A. A public review (https://prereview.org/reviews/25028760)
pointed this out. This script re-derives each relevance number three ways and
changes nothing on disk except its own output file.

THE THREE READINGS (all use the paper's parser and the paper's support rule:
pairs where neither arm was provider-refused or transport-failed, unparseable
answers counted as disagreement, item-clustered bootstrap, 2,000 resamples,
seed 42)

  original  paper's number: rows with the answer at A, repeat ceiling from the
            same rows. Reproduces metrics_summary.json.
  swapped   paraphrase agreement on the swapped rows (answer at B), minus the
            same original-row repeat ceiling.
  balanced  position-balanced: per item, the mean of its original-row and
            swapped-row paraphrase agreement, minus the original-row repeat
            ceiling. Items are the unit, so each item weighs its A and B row
            equally; only items usable in BOTH orders are kept.

Repeat calls were never issued on swapped rows, so every reading uses the same
ceiling (measured at A). That is a stated assumption, not a measurement: the
ceiling at B is unknown. The readable-cell set (ceiling >= 0.90, support >= 100
items) is taken unchanged from multiplicity.json.

Also reported with unparseable answers dropped instead of counted as
disagreement ("drop"; the item set is then the items parseable in both orders).
Pooling, vendor clustering (CR1, t on G-1 df), the SESOI test, Holm over four
tasks, Benjamini-Hochberg over all readable cells and the source-record
bootstrap reuse the repo's own functions; the other three tasks' p-values are
read from the committed JSON, unchanged.

    python scripts/relevance_position_balanced.py

Reads only local files; no network, no API calls. Needs numpy, like the rest of
the pipeline. Deterministic. Writes data/results_v2/relevance_position_balanced.json.
"""
from __future__ import annotations

import io
import json
import math
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
for p in (str(REPO), str(REPO / "src"), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import regenerate_results as RR          # noqa: E402
import cluster_by_vendor as CV           # noqa: E402
import apply_multiplicity as AM          # noqa: E402
import source_clustered_bootstrap as SCB  # noqa: E402
from multiplicity import (               # noqa: E402
    benjamini_hochberg, holm, minimum_detectable_effect,
)
from src.metrics_v2 import jss, jss_repeat_delta  # noqa: E402
from src.structural_variants import UNCLEAR       # noqa: E402

RAW = REPO / "data" / "results_v2" / "raw"
DATA = REPO / "data" / "results_v2"
OUT = DATA / "relevance_position_balanced.json"
SESOI = 0.02
SUPPORT_FLOOR = RR.MIN_DELTA_CLUSTERS
MAX_LOSS = RR.MAX_ITEM_LOSS_FRACTION
TASKS = ("coherence", "factuality", "preference", "relevance")


# --------------------------------------------------------------------------
# cell-level
# --------------------------------------------------------------------------
def _repeat_rows(rows):
    """Repeat-pair records from original-order rows, as RR._repeat_delta builds them."""
    rep = []
    for r in rows:
        for arm in ("a", "b"):
            other = r.get(f"decision_{arm}_repeat")
            if other is None:
                continue
            usage = r.get(f"usage_{arm}_repeat") or {}
            if RR._is_refusal_reason(usage.get("finish_reason")):
                continue
            if usage and (usage.get("error") or usage.get("finish_reason") is None):
                continue
            rep.append({"decision_a": r[f"decision_{arm}"], "decision_b": other,
                        "item_id": r["item_id"]})
    return rep


def _para(rows):
    return [{"decision_a": r["decision_a"], "decision_b": r["decision_b"],
             "item_id": r["item_id"]} for r in rows]


def _delta(para_rows, orig_rows, policy, n_base):
    """Item-clustered DeltaJSS, with the paper's support floor and loss ceiling."""
    rep = _repeat_rows(orig_rows)
    if not rep or not para_rows:
        return None
    common = {r["item_id"] for r in para_rows} & {r["item_id"] for r in rep}
    loss = 1.0 - len(common) / n_base
    if len(common) < SUPPORT_FLOOR or loss > MAX_LOSS:
        return {"delta": None, "n_clusters": len(common)}
    out = jss_repeat_delta(_para(para_rows), rep, "item",
                           unclear_policy=policy, n_bootstrap=2000)
    out["n_items"] = len(common)
    return out


def _usable(r, policy):
    if RR._pair_class(r) != RR.PAIR_BOTH_ANSWERED:
        return False
    if policy == "drop":
        return r["decision_a"] != UNCLEAR and r["decision_b"] != UNCLEAR \
            and r["decision_a"] is not None and r["decision_b"] is not None
    return True


def judge_cell(recs, policy="disagree"):
    """The three readings for one judge, plus the per-item order gap."""
    by_item = defaultdict(dict)
    for r in recs:
        by_item[r["item_id"]][r.get("ab_order")] = r
    n_base = sum(1 for d in by_item.values() if "original" in d)

    orig_all = [d["original"] for d in by_item.values()
                if "original" in d and _usable(d["original"], policy)]
    matched = [(d["original"], d["swapped"]) for d in by_item.values()
               if "original" in d and "swapped" in d
               and _usable(d["original"], policy) and _usable(d["swapped"], policy)]
    o_m = [o for o, _ in matched]
    s_m = [s for _, s in matched]

    res = {
        "n_matched_items": len(matched),
        # the paper's own reading (all usable original rows); under "drop" this is
        # the same rule with unparseable rows removed
        "original_full": _delta(orig_all, orig_all, policy, n_base),
        "original": _delta(o_m, o_m, policy, n_base),
        "swapped": _delta(s_m, o_m, policy, n_base),
        "balanced": _delta(o_m + s_m, o_m, policy, n_base),
    }
    if matched:
        ag = [(int(o["decision_a"] == o["decision_b"]), int(s["decision_a"] == s["decision_b"]))
              for o, s in matched]
        res["jss_original_matched"] = sum(a for a, _ in ag) / len(ag)
        res["jss_swapped_matched"] = sum(b for _, b in ag) / len(ag)
        res["order_gap"] = res["jss_original_matched"] - res["jss_swapped_matched"]
    return res


# --------------------------------------------------------------------------
# pooling
# --------------------------------------------------------------------------
def pool(deltas, readable_cells, other_p, kind_cells):
    """deltas: judge -> (delta, ci_lo, ci_hi) for the readable relevance cells."""
    judges = sorted(deltas)
    vals = [deltas[j][0] for j in judges]
    n = len(vals)
    mean = statistics.fmean(vals)
    sd = statistics.stdev(vals)
    se_naive = sd / math.sqrt(n)
    z = abs(mean) / se_naive
    p_naive = math.erfc(z / math.sqrt(2))
    zs = (mean + SESOI) / se_naive
    p_naive_sesoi = 0.5 * math.erfc(-zs / math.sqrt(2)) if zs < 0 \
        else 1 - 0.5 * math.erfc(zs / math.sqrt(2))

    groups = [CV.vendor(j) for j in judges]
    m, se, G = CV.cluster_se(vals, groups)
    df = G - 1
    t0 = m / se
    p_null = 2 * CV.t_sf(abs(t0), df)
    ts = (m + SESOI) / se
    p_sesoi = CV.t_sf(abs(ts), df) if ts < 0 else 1.0 - CV.t_sf(abs(ts), df)

    hn = holm({**other_p["vendor_null"], "relevance": p_null}, alpha=0.05)
    hs = holm({**other_p["vendor_sesoi"], "relevance": p_sesoi}, alpha=0.05)
    hn_naive = holm({**other_p["naive_null"], "relevance": p_naive}, alpha=0.05)
    hs_naive = holm({**other_p["naive_sesoi"], "relevance": p_naive_sesoi}, alpha=0.05)

    # cell-level: BH over all readable cells, relevance cells replaced
    cell_p = {}
    for key, c in readable_cells.items():
        if c["task"] != "relevance" and c["p"] is not None:
            cell_p[key] = c["p"]
    inside = underpowered = 0
    for j, (d, lo, hi) in deltas.items():
        cell_p[f"{j}|relevance"] = AM.p_from_ci(d, lo, hi)
        inside += abs(d) < SESOI
        se_cell = (hi - lo) / (2 * 1.959963985)
        mde = minimum_detectable_effect(se_cell, 250)
        underpowered += bool(mde is not None and mde > abs(d))
    bh = benjamini_hochberg(cell_p, fdr=0.10)
    n_bh = sum(1 for v in bh.values() if v["reject"])
    n_bh_rel = sum(1 for k, v in bh.items() if k.endswith("|relevance") and v["reject"])
    n_under_all = kind_cells["underpowered_other"] + underpowered

    return {
        "n_judges": n, "n_vendors": G, "mean": mean, "sd": sd,
        "se_naive": se_naive, "p_naive_null": p_naive,
        "holm_naive_null": bool(hn_naive["relevance"]["reject"]),
        "p_naive_sesoi": p_naive_sesoi,
        "holm_naive_sesoi": bool(hs_naive["relevance"]["reject"]),
        "se_cluster": se, "t": t0, "df": df, "p_cluster_null": p_null,
        "holm_cluster_null": bool(hn["relevance"]["reject"]),
        "t_sesoi": ts, "p_cluster_sesoi": p_sesoi,
        "p_cluster_sesoi_holm_adj": hs["relevance"]["p_adj"],
        "holm_cluster_sesoi": bool(hs["relevance"]["reject"]),
        "inflation": se / se_naive,
        "cells_inside_threshold": inside, "cells_underpowered": underpowered,
        "all_task_underpowered_cells": n_under_all,
        "bh_reject_all_cells": n_bh, "bh_reject_relevance_cells": n_bh_rel,
        "bh_n_cells": len(cell_p),
        "cell_bh_reject": {k.split("|")[0]: bool(v["reject"]) for k, v in bh.items()
                           if k.endswith("|relevance")},
    }


def other_task_context(mult):
    vendor = json.load(io.open(DATA / "vendor_clustered.json", encoding="utf-8"))
    sesoi = json.load(io.open(DATA / "sesoi_test.json", encoding="utf-8"))["by_task"]
    others = [t for t in TASKS if t != "relevance"]
    ctx = {
        "vendor_null": {t: vendor[t]["p_null"] for t in others},
        "vendor_sesoi": {t: vendor[t]["p_sesoi"] for t in others},
        "naive_null": {t: mult["pooled_by_task_holm"][t]["p"] for t in others},
        "naive_sesoi": {t: sesoi[t]["p_one_sided"] for t in others},
    }
    cells = mult["readable_cells_bh"]
    under_other = 0
    for c in cells.values():
        if c["task"] == "relevance":
            continue
        if c.get("mde") is not None and c["mde"] > abs(c["delta"]):
            under_other += 1
    return ctx, {"underpowered_other": under_other}


# --------------------------------------------------------------------------
# source-record (TREC-COVID topic) bootstrap, same scheme as SCB
# --------------------------------------------------------------------------
def topic_bootstrap(readable_judges):
    """Mean over judges of (paraphrase agreement - repeat agreement), topics resampled.

    Same data (the _snapshot rows, no de-duplication), same agreement rule
    (equal strings, so UNCLEAR == UNCLEAR counts as agreement), same RNG and
    resampling loop as source_clustered_bootstrap.main, so `original`
    reproduces its relevance row. The three modes share each resample:
    original (answer at A), swapped (answer at B), balanced (mean of the two),
    each minus the arm-A repeat agreement, which exists only on original rows."""
    src_map = SCB.source_of()
    cells = {}
    for j in readable_judges:
        per = defaultdict(list)
        for line in io.open(SCB.SNAP / f"{j}_relevance.jsonl", encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            a, b = r.get("decision_a"), r.get("decision_b")
            if a is None or b is None:
                continue
            src = src_map.get(r["pair_id"])
            if src is None:
                continue
            ra = r.get("decision_a_repeat")
            rep = None if ra is None else int(a == ra)
            if rep is None and r.get("ab_order") == "original":
                continue  # as in source_clustered_bootstrap: no repeat, row not scored
            per[src].append((r.get("ab_order"), int(a == b), rep))
        cells[j] = per
    sources = sorted({s for per in cells.values() for s in per})
    rng = random.Random(SCB.SEED)
    # SCB.main draws one RNG stream over the tasks in TASKS order and relevance
    # comes last, so the three earlier tasks' draws are consumed first.
    per_task = defaultdict(set)
    for s in src_map.values():
        per_task[s.split(":", 1)[0]].add(s)
    for t in SCB.TASKS:
        if t == "relevance":
            break
        n_src = len(per_task[t])
        for _ in range(SCB.N_BOOT * n_src):
            rng.randrange(n_src)
    draws = {"original": [], "swapped": [], "balanced": []}
    for _ in range(SCB.N_BOOT):
        pick = [sources[rng.randrange(len(sources))] for _ in sources]
        acc = {"original": [], "swapped": [], "balanced": []}
        for j in readable_judges:
            sp = {"original": 0, "swapped": 0}
            sn = {"original": 0, "swapped": 0}
            nr = sr = 0
            for s in pick:
                for order, para, rep in cells[j].get(s, ()):
                    sp[order] += para
                    sn[order] += 1
                    if rep is not None:
                        sr += rep
                        nr += 1
            if not nr or not sn["original"] or not sn["swapped"]:
                continue
            o, sw = sp["original"] / sn["original"], sp["swapped"] / sn["swapped"]
            rep_rate = sr / nr
            acc["original"].append(o - rep_rate)
            acc["swapped"].append(sw - rep_rate)
            acc["balanced"].append((o + sw) / 2 - rep_rate)
        for m in draws:
            if acc[m]:
                draws[m].append(sum(acc[m]) / len(acc[m]))
    out = {}
    for m, d in draws.items():
        d.sort()
        out[m] = {"mean": sum(d) / len(d),
                  "ci95": [d[int(0.025 * len(d))], d[int(0.975 * len(d)) - 1]],
                  "n_sources": len(sources), "n_judges": len(readable_judges)}
    return out


# --------------------------------------------------------------------------
# cross-task summaries that read relevance (spread table, ranking, no-bar mean)
# --------------------------------------------------------------------------
def spread_and_rank(rel_delta, mult):
    """rel_delta: judge -> relevance DeltaJSS (readable cells only)."""
    per = defaultdict(dict)
    for c in mult["readable_cells_bh"].values():
        if c["task"] != "relevance":
            per[c["judge"]][c["task"]] = c["delta"]
    for j, d in rel_delta.items():
        per[j]["relevance"] = d
    task_spread = {}
    for t in TASKS:
        v = [per[j][t] for j in per if t in per[j]]
        task_spread[t] = max(v) - min(v)
    full = {j: d for j, d in per.items() if len(d) == 4}
    jspread = {j: max(d.values()) - min(d.values()) for j, d in full.items()}
    order = sorted(jspread, key=jspread.get)
    ranked = sorted(full, key=lambda j: -statistics.fmean(full[j].values()))
    return {
        "n_full_judges": len(full),
        "task_spread": task_spread,
        "judge_spread_min": [order[0], jspread[order[0]]],
        "judge_spread_median": statistics.median(jspread.values()),
        "judge_spread_max": [order[-1], jspread[order[-1]]],
        "n_judge_spread_above_max_task_spread":
            sum(1 for v in jspread.values() if v > max(task_spread.values())),
        "n_judges_losing_most_on_coherence":
            sum(1 for d in full.values() if min(d, key=d.get) == "coherence"),
        "rank_most_stable_first": [(j, statistics.fmean(full[j].values())) for j in ranked],
    }


# --------------------------------------------------------------------------
def main() -> int:
    mult = json.load(io.open(DATA / "multiplicity.json", encoding="utf-8"))
    summary = json.load(io.open(DATA / "metrics_summary.json", encoding="utf-8"))
    readable = mult["readable_cells_bh"]
    readable_judges = sorted(c["judge"] for c in readable.values() if c["task"] == "relevance")
    ctx, kind_cells = other_task_context(mult)

    recs_by_judge, cells = {}, {}
    for f in sorted(RAW.glob("*_relevance.jsonl")):
        judge = f.stem.rsplit("_", 1)[0]
        recs_by_judge[judge] = RR._records(f, "matched")
    for judge, recs in recs_by_judge.items():
        cells[judge] = {pol: judge_cell(recs, pol) for pol in ("disagree", "drop")}

    # --- position fact, counted from the files ---
    fact = {"n_files": len(recs_by_judge), "original_rows": 0, "original_at_A": 0,
            "swapped_rows": 0, "swapped_at_B": 0}
    for recs in recs_by_judge.values():
        for r in recs:
            if r.get("ab_order") == "original":
                fact["original_rows"] += 1
                fact["original_at_A"] += r.get("ground_truth_position") == "A"
            elif r.get("ab_order") == "swapped":
                fact["swapped_rows"] += 1
                fact["swapped_at_B"] += r.get("ground_truth_position") == "B"

    # --- reproduction check of the paper's original-only cells ---
    repro_max = 0.0
    for j, c in cells.items():
        o = c["disagree"]["original_full"]
        paper = (summary[j]["relevance"].get("jss_repeat_delta") or {}).get("delta")
        if o and o.get("delta") is not None and paper is not None:
            repro_max = max(repro_max, abs(o["delta"] - paper))

    # --- per-judge gap, as the public review computed it ---
    gap = {}
    for pol in ("disagree", "drop"):
        g = [cells[j][pol]["order_gap"] for j in sorted(cells) if "order_gap" in cells[j][pol]]
        gap[pol] = {"n_judges": len(g), "mean": statistics.fmean(g),
                    "n_original_higher": sum(1 for x in g if x > 0)}

    # the public review's own count: no support rule, refusals scored as disagreement
    g = []
    for recs in recs_by_judge.values():
        o = [int(r["decision_a"] == r["decision_b"] and r["decision_a"] != UNCLEAR)
             for r in recs if r.get("ab_order") == "original"]
        s_ = [int(r["decision_a"] == r["decision_b"] and r["decision_a"] != UNCLEAR)
              for r in recs if r.get("ab_order") == "swapped"]
        g.append(sum(o) / len(o) - sum(s_) / len(s_))
    gap["disagree_refusals_scored_as_disagreement"] = {
        "n_judges": len(g), "mean": statistics.fmean(g),
        "n_original_higher": sum(1 for x in g if x > 0)}

    pooled = {}
    for pol in ("disagree", "drop"):
        pooled[pol] = {}
        for kind in ("original_full", "original", "swapped", "balanced"):
            d = {}
            for j in readable_judges:
                v = cells[j][pol][kind]
                if v and v.get("delta") is not None:
                    d[j] = (v["delta"], v["ci_lower"], v["ci_upper"])
            if len(d) >= 2:
                pooled[pol][kind] = pool(d, readable, ctx, kind_cells)

    # --- source-record bootstrap, paper's parser only ---
    topics = topic_bootstrap(readable_judges)

    # --- cross-task summaries and the no-readability-bar mean ---
    cross, nobar = {}, {}
    for kind in ("original_full", "balanced", "swapped"):
        rd = {j: cells[j]["disagree"][kind]["delta"] for j in readable_judges
              if cells[j]["disagree"][kind] and cells[j]["disagree"][kind].get("delta") is not None}
        cross[kind] = spread_and_rank(rd, mult)
        allv = [cells[j]["disagree"][kind]["delta"] for j in cells
                if cells[j]["disagree"][kind] and cells[j]["disagree"][kind].get("delta") is not None]
        nobar[kind] = {"n_cells": len(allv), "mean": statistics.fmean(allv)}

    out = {
        "position_fact": fact,
        "max_abs_diff_original_vs_metrics_summary": repro_max,
        "readable_judges": readable_judges,
        "order_gap": gap,
        "cells": {j: {pol: {k: v for k, v in c[pol].items()} for pol in c}
                  for j, c in cells.items()},
        "pooled": pooled,
        "topic_bootstrap": topics,
        "cross_task": cross,
        "no_readability_bar": nobar,
    }
    io.open(OUT, "w", encoding="utf-8", newline="\n").write(json.dumps(out, indent=1, default=str))

    # --- console report ---
    print(f"position fact: {fact}")
    print(f"max |original - metrics_summary delta| over judges: {repro_max:.2e}")
    for pol in gap:
        g = gap[pol]
        print(f"order gap ({pol}): original higher in {g['n_original_higher']} of "
              f"{g['n_judges']} judges, mean {g['mean']:+.4f}")
    for pol in ("disagree", "drop"):
        print(f"\npooled relevance, policy={pol}")
        for kind, v in pooled[pol].items():
            print(f"  {kind:14} n={v['n_judges']} mean={v['mean']:+.4f} "
                  f"SEcl={v['se_cluster']:.4f} p_null_cl={v['p_cluster_null']:.2e} "
                  f"p_sesoi_cl={v['p_cluster_sesoi']:.4f} HolmSESOI={v['holm_cluster_sesoi']} "
                  f"p_naive={v['p_naive_null']:.1e} inside={v['cells_inside_threshold']} "
                  f"under={v['cells_underpowered']} BHrel={v['bh_reject_relevance_cells']} "
                  f"BHall={v['bh_reject_all_cells']}/{v['bh_n_cells']}")
    for k, v in nobar.items():
        print(f"no readability bar, {k}: n={v['n_cells']} mean={v['mean']:+.4f}")
    for k, v in cross.items():
        print(f"cross-task [{k}]: spread {v['task_spread']} judge min/med/max "
              f"{v['judge_spread_min']} {v['judge_spread_median']:.3f} {v['judge_spread_max']}; "
              f"above-max-task {v['n_judge_spread_above_max_task_spread']}; "
              f"coherence-largest {v['n_judges_losing_most_on_coherence']}/{v['n_full_judges']}")
    print("\ntopic bootstrap (snapshot, as source_clustered_bootstrap):")
    for m, v in topics.items():
        print(f"  {m:9} mean={v['mean']:+.4f} CI=[{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]")
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
