"""Wave A analyses for the second round of referee comments (R2).

No model call; nothing under data/ is written. Called from regen_all.build after
small_cluster, so `python scripts/regenerate_results.py --all` regenerates every
number here and `--check` compares them. Every resampling is seeded.

1. The confirmatory test exactly as PREREGISTRATION.md fixed it at commit b1b507a,
   before the full sweep: per judge-task cell, the finding is declared present
   when the 95% item-clustered bootstrap interval for DeltaJSS excludes zero.
   Counted per task over every cell with an endpoint (the readability bar came
   later, so it is not applied), with the readable-cell count beside it. Relevance
   uses the position-balanced reading, as every other relevance number in the
   paper does; the original-order count is emitted too. Beside it, the pooled
   vendor-clustered tests against zero (CR1, CR2, wild), which were added later.

2. Position-balanced preference. Original-order preference rows put the
   human-preferred response at A for 74 of 130 items, so the paper's preference
   endpoint (original-order rows) is not position-balanced. Here, per item usable
   in both orders, paraphrase agreement is averaged over the two orders, so the
   preferred response sits at A for half the weight; the repeat ceiling is the
   original-order one (Wave A repeated no swapped row), exactly as relevance is
   balanced (scripts/relevance_position_balanced.py, whose cell functions are
   reused). Also split by where the preferred response sits (at A, at B). Pooled
   over the readable preference judges and tested against -0.02 with the four
   tests of the tier rule (CR1, CR2, wild, drop-unparseable) and the
   leave-one-vendor-out fits, each Holm-corrected in the four-task family with
   balanced preference in place of original-order preference. The referee's
   shortcut (Table 7's both-order JSS minus the ceiling) is emitted for comparison.

3. Format-matched instruction pairs. In both pairwise tasks templates T1, T4 and
   T5 state a single-label constraint ("A or B only", "must be A or B") and T2 and
   T3 do not (src/dataset_builder_v2.TEMPLATES). Four of the ten pairs (T1-T4,
   T1-T5, T4-T5, T2-T3) are format-matched. For each readable judge the endpoint is
   recomputed on the matched and on the unmatched items, with the ceiling from the
   same items (relevance position-balanced, preference original order, as in the
   paper's primary readings). The pooled difference (unmatched minus matched) is
   tested against zero with the CR1 vendor-clustered t test. The unparseable rate
   is given per subset and per template class (constrained, unconstrained arms).
   Template pair is nested in item, so a difference is confounded with items.

4. The agent-harness cells of claude-haiku (data/claude_code/_staged, never
   published into data/results_v2/raw), scored with the pipeline's
   metrics_for_cell, against the same judge's API cells. Original candidate order
   on the pairwise tasks for both, so the two are comparable.

5. Spread of DeltaJSS across judges within a task, over all readable cells and
   over the judges readable on all four tasks, and across tasks within a judge.
"""
from __future__ import annotations

import contextlib
import io
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np

REPO = Path(__file__).resolve().parent.parent
TASKS = ("coherence", "factuality", "preference", "relevance")
CODE = {"coherence": "Coh", "factuality": "Fact", "preference": "Pref", "relevance": "Rel"}
CONTRAST = {"coherence": "coherence", "factuality": "factuality",
            "preference": "preference", "relevance": "relevance_bal"}
FAMILY = ("coherence", "factuality", "preference_bal", "relevance_bal")
SESOI = 0.02
CONSTRAINED = frozenset({"T1", "T4", "T5"})
MATCHED_PAIRS = frozenset({("T1", "T4"), ("T1", "T5"), ("T4", "T5"), ("T2", "T3")})
PREF_WILD_SEED = 20261220
HARNESS_DIR = REPO / "data" / "claude_code" / "_staged"
HARNESS_JUDGE = "cc-haiku-4-5"
API_JUDGE = "claude-haiku"


# ---------------------------------------------------------------------------
# 1  the confirmatory test as fixed
# ---------------------------------------------------------------------------
def _side(d):
    if d is None or d.get("delta") is None:
        return None
    lo, hi = d.get("ci_lower"), d.get("ci_upper")
    if hi is not None and hi < 0:
        return "below"
    if lo is not None and lo > 0:
        return "above"
    return "spans"


def confirmatory_cells(D) -> dict:
    ms = D["metrics_summary"]
    rpb = D["relevance_position_balanced"]["cells"]
    readable = {(c["judge"], c["task"]) for c in D["multiplicity"]["readable_cells_bh"].values()}
    out = {}
    for t in TASKS + ("relevance_orig",):
        cnt = dict(n=0, below=0, above=0, spans=0, n_readable=0, below_readable=0)
        for j in sorted(ms):
            if t == "relevance":
                d = ((rpb.get(j) or {}).get("disagree") or {}).get("balanced")
                task = "relevance"
            else:
                task = "relevance" if t == "relevance_orig" else t
                d = (ms[j].get(task) or {}).get("jss_repeat_delta")
            s = _side(d)
            if s is None:
                continue
            cnt["n"] += 1
            cnt[s] += 1
            if (j, task) in readable:
                cnt["n_readable"] += 1
                cnt["below_readable"] += s == "below"
        out[t] = cnt
    return out


# ---------------------------------------------------------------------------
# 2  position-balanced preference
# ---------------------------------------------------------------------------
def pref_cell(M, recs, policy):
    RPB = M.RPB
    by_item = defaultdict(dict)
    for r in recs:
        by_item[r["item_id"]][r.get("ab_order")] = r
    n_base = sum(1 for d in by_item.values() if "original" in d)
    orig_all = [d["original"] for d in by_item.values()
                if "original" in d and RPB._usable(d["original"], policy)]
    matched = [(d["original"], d["swapped"]) for d in by_item.values()
               if "original" in d and "swapped" in d
               and RPB._usable(d["original"], policy) and RPB._usable(d["swapped"], policy)]
    o_m = [o for o, _ in matched]
    s_m = [s for _, s in matched]
    res = {"n_matched_items": len(matched),
           "balanced": RPB._delta(o_m + s_m, o_m, policy, n_base)}
    if policy == "disagree":
        at_a = [o if o.get("ground_truth_position") == "A" else s for o, s in matched]
        at_b = [s if o.get("ground_truth_position") == "A" else o for o, s in matched]
        assert all(r.get("ground_truth_position") == "A" for r in at_a)
        assert all(r.get("ground_truth_position") == "B" for r in at_b)
        res["original_full"] = RPB._delta(orig_all, orig_all, policy, n_base)
        res["at_a"] = RPB._delta(at_a, o_m, policy, n_base)
        res["at_b"] = RPB._delta(at_b, o_m, policy, n_base)
        res["n_orig_at_a"] = sum(1 for o in o_m if o.get("ground_truth_position") == "A")
    return res


def _pref_worker(args):
    path, = args
    import regen_all as RA
    M = RA._modules()
    recs = M.RR._records(Path(path), "matched")
    judge = Path(path).stem.rsplit("_", 1)[0]
    with contextlib.redirect_stdout(io.StringIO()):
        return judge, {pol: pref_cell(M, recs, pol) for pol in ("disagree", "drop")}


def _dv(x):
    return None if not x else x.get("delta")


def pref_balanced(M, D, f1, sc, raw: Path, jobs: int, log=print) -> dict:
    import freeze1 as F1
    import small_cluster as SC
    CV, holm = M.CV, M.MULT.holm
    files = sorted(raw.glob("*_preference.jsonl"))
    work = [(str(f),) for f in files]
    if jobs > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            cells = dict(pool.map(_pref_worker, work))
    else:
        cells = dict(_pref_worker(w) for w in work)
    ms = D["metrics_summary"]
    # the original-order reading reproduces the paper's preference endpoint
    rep_max = 0.0
    for j, c in cells.items():
        paper = ((ms.get(j) or {}).get("preference") or {}).get("jss_repeat_delta") or {}
        o = c["disagree"]["original_full"]
        if paper.get("delta") is not None and _dv(o) is not None:
            rep_max = max(rep_max, abs(paper["delta"] - o["delta"]))
    assert rep_max < 1e-9, f"original-order preference differs from metrics_summary by {rep_max}"

    readable = sorted(c["judge"] for c in D["multiplicity"]["readable_cells_bh"].values()
                      if c["task"] == "preference")
    assert readable == sorted(f1["dl"]["preference"]), "readable preference set changed"
    for j in readable:
        assert _dv(cells[j]["disagree"]["balanced"]) is not None, j
    grp = [CV.vendor(j) for j in readable]
    vals = {k: [cells[j]["disagree"][k]["delta"] for j in readable]
            for k in ("balanced", "at_a", "at_b", "original_full")}
    tests = {k: F1._vendor_test(CV, v, grp) for k, v in vals.items()}
    shortcut = [ms[j]["preference"]["jss_strict"] - ms[j]["preference"]["jss_repeat_delta"]["jss_rep"]
                for j in readable]

    # the four tests of the tier rule, balanced preference in the family
    W = f1["wild"]["contrasts"]
    rng = np.random.default_rng(PREF_WILD_SEED)
    p_wild, _ = F1._wild_p(vals["balanced"], grp, -SESOI, "less", rng)
    p_wild_null, _ = F1._wild_p(vals["balanced"], grp, 0.0, "two", rng)
    c2 = SC.cr2_mean(vals["balanced"], grp)
    c2["p_sesoi"] = SC.sesoi_p(c2["mean"], c2["se"], c2["df"])
    cr2_other = {CONTRAST[t]: sc["tasks"][t]["cr2"]["p_sesoi"] for t in TASKS if t != "preference"}
    # drop policy, readable re-decided as freeze1.parser_sensitivity does
    mult = D["multiplicity"]["cells"]
    dvals = {}
    for j, c in cells.items():
        b = c["drop"]["balanced"]
        base = mult.get(f"{j}|preference")
        if b and b.get("delta") is not None and b["jss_rep"] >= 0.9 \
                and base is not None and not base["below_support_floor"]:
            dvals[j] = b["delta"]
    dj = sorted(dvals)
    drop = F1._vendor_test(CV, [dvals[j] for j in dj], [CV.vendor(j) for j in dj])
    drop_other = {c: f1["parser"]["pools"]["drop"]["tests"][c]["p_sesoi"]
                  for c in FAMILY if c != "preference_bal"}
    fam = {
        "cr1": {**{c: W[c]["p_sesoi"] for c in FAMILY if c != "preference_bal"},
                "preference_bal": tests["balanced"]["p_sesoi"]},
        "cr2": {**cr2_other, "preference_bal": c2["p_sesoi"]},
        "wild": {**{c: W[c]["p_sesoi_wild"] for c in FAMILY if c != "preference_bal"},
                 "preference_bal": p_wild},
        "drop": {**drop_other, "preference_bal": drop["p_sesoi"]},
    }
    holm_res = {k: F1._holm(holm, v)["preference_bal"] for k, v in fam.items()}
    # leave one vendor out
    loo = []
    for v, res in sorted(f1["wild"]["loo"].items()):
        js = [j for j in readable if CV.vendor(j) != v]
        if len(js) == len(readable):
            continue
        t = F1._vendor_test(CV, [cells[j]["disagree"]["balanced"]["delta"] for j in js],
                            [CV.vendor(j) for j in js])
        ps = {c: res[c]["p_sesoi"] for c in FAMILY if c != "preference_bal"}
        ps["preference_bal"] = t["p_sesoi"]
        h = F1._holm(holm, ps)["preference_bal"]
        loo.append(dict(vendor=v, n=t["n"], mean=t["mean"], p_sesoi=t["p_sesoi"],
                        holm_adj=h[0], holm_reject=h[1]))
    tests_ok = all(holm_res[k][1] for k in holm_res)
    k_rej = sum(1 for r in loo if r["holm_reject"])
    beyond = all(r["mean"] < -SESOI for r in loo)
    tier = ("robust" if tests_ok and k_rej == len(loo)
            else "vendor-sensitive" if tests_ok and beyond else "fragile")
    # the tier of original-order preference, by the same rule, for the comparison
    log(f"  r2: balanced preference {tests['balanced']['mean']:.4f} over {len(readable)} judges "
        f"(original {tests['original_full']['mean']:.4f}); tier {tier}")
    return dict(cells=cells, judges=readable, tests=tests, cr2=c2, p_wild=p_wild,
                p_wild_null=p_wild_null, drop=drop, drop_judges=dj, holm=holm_res, loo=loo,
                loo_k=k_rej, tier=tier, shortcut_mean=statistics.fmean(shortcut),
                n_orig_at_a=cells[readable[0]]["disagree"]["n_orig_at_a"],
                reproduction_max_diff=rep_max)


# ---------------------------------------------------------------------------
# 3  format-matched instruction pairs
# ---------------------------------------------------------------------------
def _pair_templates(v2: Path, task: str) -> Dict[str, tuple]:
    import json
    out = {}
    for line in (v2 / f"{task}.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            out[r["item_id"]] = (r["template_a"], r["template_b"])
    return out


def _subset_delta(M, recs, task):
    """Endpoint on a subset of items, the paper's primary reading, no support floor
    (subsets are smaller than the floor; these are descriptive cells)."""
    RPB = M.RPB
    from src.metrics_v2 import jss_repeat_delta
    by_item = defaultdict(dict)
    for r in recs:
        by_item[r["item_id"]][r.get("ab_order")] = r
    if task == "relevance":
        matched = [(d["original"], d["swapped"]) for d in by_item.values()
                   if "original" in d and "swapped" in d
                   and RPB._usable(d["original"], "disagree") and RPB._usable(d["swapped"], "disagree")]
        o_m = [o for o, _ in matched]
        para = o_m + [s for _, s in matched]
    else:
        o_m = [d["original"] for d in by_item.values()
               if "original" in d and RPB._usable(d["original"], "disagree")]
        para = o_m
    rep = RPB._repeat_rows(o_m)
    if not rep or not para:
        return None
    out = jss_repeat_delta(RPB._para(para), rep, "item", unclear_policy="disagree",
                           n_bootstrap=200)
    return out["delta"]


def format_matched(M, D, raw: Path, f1, log=print) -> dict:
    from src.structural_variants import UNCLEAR
    CV = M.CV
    res = {}
    for task, contrast in (("relevance", "relevance_bal"), ("preference", "preference")):
        tmpl = _pair_templates(REPO / "data" / "v2", task)
        judges = sorted(f1["dl"][contrast])
        per = {}
        unp = {k: [0, 0] for k in ("matched", "unmatched", "constrained", "unconstrained")}
        items = {"matched": set(), "unmatched": set()}
        for j in judges:
            recs = M.RR._records(raw / f"{j}_{task}.jsonl", "matched")
            split = {"matched": [], "unmatched": []}
            for r in recs:
                a, b = tmpl[r["item_id"]]
                key = "matched" if tuple(sorted((a, b))) in MATCHED_PAIRS else "unmatched"
                split[key].append(r)
                items[key].add(r["item_id"])
                if M.RR._pair_class(r) != M.RR.PAIR_BOTH_ANSWERED:
                    continue
                for arm, tp in (("a", a), ("b", b)):
                    bad = r[f"decision_{arm}"] in (UNCLEAR, None)
                    for k in (key, "constrained" if tp in CONSTRAINED else "unconstrained"):
                        unp[k][0] += bad
                        unp[k][1] += 1
            with contextlib.redirect_stdout(io.StringIO()):
                per[j] = {k: _subset_delta(M, v, task) for k, v in split.items()}
        ok = [j for j in judges if per[j]["matched"] is not None and per[j]["unmatched"] is not None]
        grp = [CV.vendor(j) for j in ok]
        import freeze1 as F1
        tm = F1._vendor_test(CV, [per[j]["matched"] for j in ok], grp)
        tu = F1._vendor_test(CV, [per[j]["unmatched"] for j in ok], grp)
        td = F1._vendor_test(CV, [per[j]["unmatched"] - per[j]["matched"] for j in ok], grp)
        res[task] = dict(judges=ok, n_vendors=len(set(grp)), per=per,
                         n_items={k: len(v) for k, v in items.items()},
                         matched=tm, unmatched=tu, diff=td,
                         n_matched_lower=sum(1 for j in ok if per[j]["matched"] < per[j]["unmatched"]),
                         unparseable={k: (v[0] / v[1] if v[1] else None) for k, v in unp.items()})
        log(f"  r2: format-matched {task}: matched {tm['mean']:.4f} unmatched {tu['mean']:.4f} "
            f"diff p {td['p_null']:.3f}")
    return res


# ---------------------------------------------------------------------------
# 4  agent harness
# ---------------------------------------------------------------------------
def harness(M, D) -> dict:
    ms = D["metrics_summary"]
    out = {}
    for t in TASKS:
        p = HARNESS_DIR / f"{HARNESS_JUDGE}_{t}.jsonl"
        recs = M.RR._records(p, None)
        with contextlib.redirect_stdout(io.StringIO()):
            h = M.RR.metrics_for_cell(recs, t)["jss_repeat_delta"]
        a = ms[API_JUDGE][t]["jss_repeat_delta"]
        out[t] = dict(h_delta=h["delta"], h_rep=h["jss_rep"], h_para=h["jss"],
                      a_delta=a["delta"], a_rep=a["jss_rep"], a_para=a["jss"])
    out["all_smaller"] = all(out[t]["h_delta"] > out[t]["a_delta"] for t in TASKS)
    out["ceiling_fell_more"] = all((out[t]["a_rep"] - out[t]["h_rep"]) > (out[t]["a_para"] - out[t]["h_para"])
                                   for t in TASKS)
    return out


# ---------------------------------------------------------------------------
# 5  spreads
# ---------------------------------------------------------------------------
def spreads(f1) -> dict:
    dl = f1["dl"]
    full = sorted(set.intersection(*(set(dl[CONTRAST[t]]) for t in TASKS)))
    out = {"n_full": len(full), "all": {}, "full": {}}
    for t in TASKS:
        v = list(dl[CONTRAST[t]].values())
        out["all"][t] = max(v) - min(v)
        w = [dl[CONTRAST[t]][j] for j in full]
        out["full"][t] = max(w) - min(w)
    js = {j: max(dl[CONTRAST[t]][j] for t in TASKS) - min(dl[CONTRAST[t]][j] for t in TASKS)
          for j in full}
    order = sorted(js, key=lambda j: (js[j], j))
    out["judge_min"] = (order[0], js[order[0]])
    out["judge_max"] = (order[-1], js[order[-1]])
    out["judge_median"] = statistics.median(js.values())
    out["n_above_max_task"] = sum(1 for v in js.values() if v > max(out["full"].values()))
    return out


# ---------------------------------------------------------------------------
def compute(M, D, f1, sc, raw: Path, jobs: int = 1, log=print) -> dict:
    res = {"conf": confirmatory_cells(D)}
    res["pref"] = pref_balanced(M, D, f1, sc, raw, jobs, log=log)
    res["fmt"] = format_matched(M, D, raw, f1, log=log)
    res["harness"] = harness(M, D)
    res["spread"] = spreads(f1)
    res["null_p"] = {t: dict(cr1=f1["wild"]["contrasts"][CONTRAST[t]]["p_null"],
                             wild=f1["wild"]["contrasts"][CONTRAST[t]]["p_null_wild"],
                             cr2=sc["tasks"][t]["cr2"]["p_null"]) for t in TASKS}
    return res


def build_outputs(RA, M, res):
    """-> (tables {name: tex}, csvs {name: text}, macro callbacks list)."""
    tables, csvs, macs = {}, {}, []

    def mnum(name, x, places=3): macs.append(("num", name, x, places))
    def mint(name, x): macs.append(("int", name, x))
    def mp(name, x): macs.append(("p", name, x))
    def mtxt(name, x): macs.append(("add", name, x))

    # 1 confirmatory cells
    rows = []
    for t in TASKS + ("relevance_orig",):
        c = res["conf"][t]
        k = "RelOrig" if t == "relevance_orig" else CODE[t]
        for f, name in (("n", "N"), ("below", "Below"), ("above", "Above"), ("spans", "Spans"),
                        ("n_readable", "NReadable"), ("below_readable", "BelowReadable")):
            mint("Conf" + k + name, c[f])
        rows.append([t, c["n"], c["below"], c["above"], c["spans"], c["n_readable"], c["below_readable"]])
    mint("ConfNCells", sum(res["conf"][t]["n"] for t in TASKS))
    mint("ConfNBelow", sum(res["conf"][t]["below"] for t in TASKS))
    mint("ConfNAbove", sum(res["conf"][t]["above"] for t in TASKS))
    for t in TASKS:
        for k, name in (("cr1", "CrOne"), ("cr2", "CrTwo"), ("wild", "Wild")):
            mp("ConfNull" + name + CODE[t], res["null_p"][t][k])
    csvs["figures/fig_confirmatory_cells.csv"] = RA._csv(
        ["task", "n_cells", "interval_below_0", "interval_above_0", "interval_spans_0",
         "n_readable", "readable_below_0"], rows)

    # 2 balanced preference
    P = res["pref"]
    T = P["tests"]
    mint("PrefBalNJudges", T["balanced"]["n"])
    mint("PrefBalNVendors", T["balanced"]["G"])
    mint("PrefBalNOrigAtA", P["n_orig_at_a"])
    for k, name in (("balanced", "Bal"), ("at_a", "AtA"), ("at_b", "AtB"), ("original_full", "Orig")):
        mnum("Pref" + name + "Mean", T[k]["mean"])
        mp("Pref" + name + "PSesoi", T[k]["p_sesoi"])
    mnum("PrefBalShortcutMean", P["shortcut_mean"])
    for k, name in (("cr1", "CrOne"), ("cr2", "CrTwo"), ("wild", "Wild"), ("drop", "Drop")):
        mp("PrefBal" + name + "PHolm", P["holm"][k][0])
        mtxt("PrefBal" + name + "Rejects", "yes" if P["holm"][k][1] else "no")
    mnum("PrefBalDropMean", P["drop"]["mean"])
    mint("PrefBalDropN", P["drop"]["n"])
    mint("PrefBalLooK", P["loo_k"])
    mint("PrefBalLooM", len(P["loo"]))
    mnum("PrefBalLooMeanMin", min(r["mean"] for r in P["loo"]))
    mnum("PrefBalLooMeanMax", max(r["mean"] for r in P["loo"]))
    mtxt("PrefBalTier", P["tier"])
    mnum("PrefBalCrTwoDF", P["cr2"]["df"], 1)
    big = {"gemini-flash": "GeminiFlash", "llama-4-scout": "LlamaScout", "llama-3.3-70b": "LlamaSeventy"}
    for j, nm in big.items():
        c = P["cells"][j]["disagree"]
        mnum("PrefBal" + nm, _dv(c["balanced"]))
        mnum("PrefOrig" + nm, _dv(c["original_full"]))
    T1 = T["balanced"]
    csvs["figures/fig_pref_balanced.csv"] = RA._csv(
        ["contrast", "n_judges", "n_vendors", "mean", "se_cr1", "df_cr1", "holm_adj_sesoi_cr1",
         "holm_adj_sesoi_cr2", "holm_adj_sesoi_wild", "holm_adj_sesoi_drop", "drop_mean",
         "loo_reject", "loo_fits", "tier"],
        [["preference_bal", T1["n"], T1["G"], T1["mean"], T1["se"], T1["df"],
          P["holm"]["cr1"][0], P["holm"]["cr2"][0], P["holm"]["wild"][0], P["holm"]["drop"][0],
          P["drop"]["mean"], P["loo_k"], len(P["loo"]), P["tier"]]])
    rows = []
    for j in P["judges"]:
        c = P["cells"][j]["disagree"]
        rows.append([j, M.CV.vendor(j), _dv(c["original_full"]), _dv(c["at_a"]), _dv(c["at_b"]),
                     _dv(c["balanced"]), c["n_matched_items"]])
    csvs["figures/fig_pref_balanced_cells.csv"] = RA._csv(
        ["judge", "vendor", "delta_original", "delta_at_a", "delta_at_b", "delta_balanced",
         "n_matched_items"], rows)

    # 3 format-matched pairs
    body, rows = [], []
    for task in ("relevance", "preference"):
        F = res["fmt"][task]
        k = CODE[task]
        mint("Fmt" + k + "NJudges", len(F["judges"]))
        mint("Fmt" + k + "NMatchedItems", F["n_items"]["matched"])
        mint("Fmt" + k + "NUnmatchedItems", F["n_items"]["unmatched"])
        mnum("Fmt" + k + "MatchedMean", F["matched"]["mean"])
        mnum("Fmt" + k + "UnmatchedMean", F["unmatched"]["mean"])
        mnum("Fmt" + k + "DiffMean", F["diff"]["mean"])
        mp("Fmt" + k + "DiffP", F["diff"]["p_null"])
        mint("Fmt" + k + "NMatchedLower", F["n_matched_lower"])
        for u in ("matched", "unmatched", "constrained", "unconstrained"):
            mnum("Fmt" + k + "Unp" + u.capitalize(), 100 * F["unparseable"][u], 1)
        for sub in ("matched", "unmatched"):
            body.append(" & ".join([
                task if sub == "matched" else "",
                "4 matched" if sub == "matched" else "6 unmatched",
                str(F["n_items"][sub]),
                RA.cell_num(F[sub]["mean"], 3, True),
                f"{100 * F['unparseable'][sub]:.1f}\\%",
                RA.cell_num(F["diff"]["mean"], 3, True) if sub == "matched" else "",
                RA.cell_p(F["diff"]["p_null"]) if sub == "matched" else ""]))
            rows.append([task, sub, F["n_items"][sub], len(F["judges"]), F[sub]["mean"],
                         F["unparseable"][sub], F["diff"]["mean"], F["diff"]["p_null"]])
    tables["format_matched.tex"] = RA._table(
        "format_matched", "llrrrrr",
        "Task & Pairs & Items & $\\Delta\\mathrm{JSS}$ & Unparseable & Difference & $p$",
        body,
        "Pairwise loss on format-matched and unmatched template pairs. Matched pairs either both "
        "state a single-label constraint (T1--T4, T1--T5, T4--T5) or both omit it (T2--T3). "
        "Means pool the readable judges (relevance position-balanced, preference in original "
        "order), each subset with its own repeat ceiling; unparseable is the share of paraphrase "
        "arms the strict parser could not read. The difference (unmatched minus matched) is "
        "tested against zero with the vendor-clustered CR1 $t$ test. Template pair is nested in item, so the subsets also "
        "differ in items.")
    csvs["figures/fig_format_matched.csv"] = RA._csv(
        ["task", "subset", "n_items", "n_judges", "mean", "unparseable_rate", "diff_mean", "diff_p"],
        rows)

    # 4 harness
    H = res["harness"]
    for t in TASKS:
        k = CODE[t]
        mnum("Harness" + k + "Delta", H[t]["h_delta"])
        mnum("Harness" + k + "Ceiling", H[t]["h_rep"])
        mnum("HarnessApi" + k + "Delta", H[t]["a_delta"])
        mnum("HarnessApi" + k + "Ceiling", H[t]["a_rep"])
    mtxt("HarnessAllSmaller", "yes" if H["all_smaller"] else "no")
    mtxt("HarnessCeilingFellMore", "yes" if H["ceiling_fell_more"] else "no")

    # 5 spreads
    S = res["spread"]
    mint("SpreadNFull", S["n_full"])
    for t in TASKS:
        mnum("SpreadFull" + CODE[t], S["full"][t])
        mnum("SpreadAll" + CODE[t], S["all"][t])
    mnum("SpreadJudgeMin", S["judge_min"][1])
    mtxt("SpreadJudgeMinName", S["judge_min"][0])
    mnum("SpreadJudgeMax", S["judge_max"][1])
    mtxt("SpreadJudgeMaxName", S["judge_max"][0])
    mnum("SpreadJudgeMedian", S["judge_median"])
    mint("SpreadNAboveMaxTask", S["n_above_max_task"])
    return tables, csvs, macs
