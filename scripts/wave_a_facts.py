"""Wave A facts that the paper printed by hand or left as placeholders (referee
R1 minor points, R2 concern 4).

No model call; nothing under data/ is written. Called from regen_all.build, so
`python scripts/regenerate_results.py --all` regenerates every number here and
`--check` compares them.

1. Discrimination table: the best judge's accuracy on each task, from
   metrics_summary (arm A, every row whose arm-A reply was read), the
   majority-class rate and the number of judges at or above the declared
   threshold. Table 1 prints accuracy on the rows where BOTH templates were
   read (fig_rank_stability.csv), so its value can differ in the third decimal;
   both counts are emitted so the paper can say so.
2. Coherence validity: for every readable coherence judge and every template,
   Spearman's rho between the judge's rating and the SummEval expert mean, and
   exact-match accuracy against the rounded expert mean. Each template is seen
   on the items of its four pairs, so templates differ in items as well as
   wording; the per-template values are descriptive.
3. Call-log size: raw lines, canonical rows (last write per pair_id), and
   superseded retries.
4. Template placement and reading difficulty, read from the committed
   structural audit outputs/paraphrase_audit_v2.json (scripts/validate_paraphrases_v2.py).
"""
from __future__ import annotations

import contextlib
import csv
import io
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
TASKS = ("coherence", "factuality", "preference", "relevance")
CODE = {"coherence": "Coh", "factuality": "Fact", "preference": "Pref", "relevance": "Rel"}
TEMPLATES = ("T1", "T2", "T3", "T4", "T5")
WORD = {"T1": "One", "T2": "Two", "T3": "Three", "T4": "Four", "T5": "Five"}
SPREAD_CSV = REPO / "data" / "summeval_coherence_spread.csv"
AUDIT = REPO / "outputs" / "paraphrase_audit_v2.json"


def _spearman(x, y):
    import freeze1 as F1
    return F1.spearman(x, y)


# ---------------------------------------------------------------------------
def discrimination(M, D) -> dict:
    ms, MULT = D["metrics_summary"], M.MULT
    out = {}
    for t in TASKS:
        accs = {}
        for j, d in ms.items():
            c = d.get(t) or {}
            for k in ("pairwise", "pointwise"):
                if isinstance(c.get(k), dict) and c[k].get("accuracy") is not None:
                    accs[j] = (float(c[k]["accuracy"]), int(c[k]["n"]))
        best = max(sorted(accs), key=lambda j: accs[j][0])
        thr = MULT.DISCRIMINATION_THRESHOLDS[t]
        out[t] = dict(best_judge=best, best_acc=accs[best][0], best_n=accs[best][1],
                      threshold=thr, majority=MULT.MAJORITY_CLASS_RATE[t],
                      n_clear=sum(1 for a, _ in accs.values() if a >= thr), n_judges=len(accs))
    return out


def coherence_validity(M, raw: Path, judges) -> dict:
    RR = M.RR
    with open(SPREAD_CSV, encoding="utf-8") as fh:
        expert = {r["item_id"]: float(r["expert_mean"]) for r in csv.DictReader(fh)}
    per = {}
    for j in judges:
        with contextlib.redirect_stdout(io.StringIO()):
            recs = RR._records(raw / f"{j}_coherence.jsonl", "matched")
        by_t = defaultdict(list)                     # template -> [(rating, expert, gold)]
        for r in recs:
            ta, tb = r["prompt_pair_id"].split("#", 1)[1].split("-")
            for tmpl, dec in ((ta, r["decision_a"]), (tb, r["decision_b"])):
                if dec in ("1", "2", "3", "4", "5"):
                    by_t[tmpl].append((int(dec), expert[r["item_id"]],
                                       str(r["ground_truth_label"])))
        res = {}
        for tmpl in TEMPLATES + ("all",):
            rows = [x for k in TEMPLATES for x in by_t[k]] if tmpl == "all" else by_t[tmpl]
            rat = [a for a, _, _ in rows]
            exp = [b for _, b, _ in rows]
            res[tmpl] = dict(rho=_spearman(rat, exp), n=len(rows),
                             acc=float(np.mean([str(a) == g for a, _, g in rows])))
        per[j] = res
    summ = {}
    for tmpl in TEMPLATES + ("all",):
        rho = np.array([per[j][tmpl]["rho"] for j in judges])
        acc = np.array([per[j][tmpl]["acc"] for j in judges])
        summ[tmpl] = dict(rho_median=float(np.nanmedian(rho)), rho_min=float(np.nanmin(rho)),
                          rho_max=float(np.nanmax(rho)), acc_median=float(np.median(acc)),
                          n_median=float(np.median([per[j][tmpl]["n"] for j in judges])))
    return dict(per=per, summary=summ, judges=list(judges))


def call_log_counts(M, raw: Path) -> dict:
    RR = M.RR
    lines = canon = 0
    for p in sorted(raw.glob("*_*.jsonl")):
        lines += sum(1 for ln in io.open(p, encoding="utf-8") if ln.strip())
        with contextlib.redirect_stdout(io.StringIO()):
            canon += len(RR._records(p, "matched"))
    return dict(lines=lines, canonical=canon, superseded=lines - canon,
                n_files=len(list(raw.glob("*_*.jsonl"))))


def placement(path: Path = AUDIT) -> dict:
    a = {t["task"]: t for t in json.loads(path.read_text(encoding="utf-8"))}
    rel = a["relevance"]
    q1 = rel["templates"]["T1"]["positions"]["query"]["frac_of_template"]
    q3 = rel["templates"]["T3"]["positions"]["query"]["frac_of_template"]
    fk = []
    pos = []
    for t, d in a.items():
        for pair, v in d["pairs"].items():
            fk.append((abs(v["readability_delta"]["flesch_kincaid_grade"]), t, pair))
            for slot, pv in v["position_delta"].items():
                pos.append((pv["abs_delta_template"], t, pair, slot))
    fk.sort(reverse=True)
    pos.sort(reverse=True)
    return dict(rel_t1_query=q1, rel_t3_query=q3,
                rel_t1t3_delta=rel["pairs"]["T1-T3"]["position_delta"]["query"]["abs_delta_template"],
                fk_max=fk[0][0], fk_max_task=fk[0][1], fk_max_pair=fk[0][2],
                pos_max=pos[0][0], pos_max_task=pos[0][1], pos_max_pair=pos[0][2],
                n_pairs=len(fk))


# ---------------------------------------------------------------------------
def compute(M, D, raw: Path, dl, log=print) -> dict:
    res = dict(disc=discrimination(M, D),
               coh=coherence_validity(M, raw, sorted(dl["coherence"])),
               log=call_log_counts(M, raw), place=placement())
    s = res["coh"]["summary"]["all"]
    log(f"  coherence validity: median rho {s['rho_median']:.3f} "
        f"[{s['rho_min']:.3f}, {s['rho_max']:.3f}] over {len(res['coh']['judges'])} judges; "
        f"call log {res['log']['canonical']} rows of {res['log']['lines']} lines")
    return res


def build_outputs(RA, M, res):
    tables, csvs, macs = {}, {}, []

    def mnum(name, x, places=3): macs.append(("num", name, x, places))
    def mint(name, x): macs.append(("int", name, x))
    def mtxt(name, x): macs.append(("add", name, x))

    for t in TASKS:
        d = res["disc"][t]
        c = "Disc" + CODE[t]
        mnum(c + "Best", d["best_acc"])
        mtxt(c + "BestJudge", "\\texttt{" + RA.esc(d["best_judge"]) + "}")
        mint(c + "BestN", d["best_n"])
        mnum(c + "Thr", d["threshold"], 2)
        mnum(c + "Majority", d["majority"])
        mint(c + "NClear", d["n_clear"])
        mint(c + "NJudges", d["n_judges"])
    cv = res["coh"]
    mint("CohValNJudges", len(cv["judges"]))
    for tmpl in TEMPLATES + ("all",):
        s = cv["summary"][tmpl]
        c = "CohVal" + (WORD[tmpl] if tmpl != "all" else "All")
        mnum(c + "RhoMed", s["rho_median"])
        mnum(c + "RhoMin", s["rho_min"])
        mnum(c + "RhoMax", s["rho_max"])
        mnum(c + "AccMed", s["acc_median"])
    meds = [cv["summary"][k]["rho_median"] for k in TEMPLATES]
    mnum("CohValTmplRhoMedMin", min(meds))
    mnum("CohValTmplRhoMedMax", max(meds))
    lg = res["log"]
    macs += [("int", "CallLogLines", lg["lines"]), ("int", "CallLogRows", lg["canonical"]),
             ("int", "CallLogSuperseded", lg["superseded"]), ("int", "CallLogFiles", lg["n_files"])]
    p = res["place"]
    mnum("PlaceRelTOneQueryPct", 100 * p["rel_t1_query"], 0)
    mnum("PlaceRelTThreeQueryPct", 100 * p["rel_t3_query"], 0)
    mnum("PlaceRelTOneTThreePP", 100 * p["rel_t1t3_delta"], 0)
    mnum("PlaceFKMax", p["fk_max"], 1)
    mtxt("PlaceFKMaxWhere", f"{p['fk_max_task']} {p['fk_max_pair'].replace('-', '--')}")
    mint("PlaceNPairs", p["n_pairs"])

    rows = []
    for j in cv["judges"]:
        for tmpl in TEMPLATES + ("all",):
            r = cv["per"][j][tmpl]
            rows.append([j, tmpl, r["n"], r["rho"], r["acc"]])
    csvs["figures/fig_coherence_validity.csv"] = RA._csv(["judge", "template", "n", "spearman_expert_mean", "exact_acc"], rows)
    body = []
    for tmpl in TEMPLATES + ("all",):
        s = cv["summary"][tmpl]
        body.append(" & ".join(["all five" if tmpl == "all" else tmpl, str(int(s["n_median"])),
                                RA.cell_num(s["rho_median"]),
                                RA.cell_ci(s["rho_min"], s["rho_max"]),
                                RA.cell_num(s["acc_median"])]))
    tables["coherence_validity.tex"] = RA._table(
        "coherence_validity", "lrrll",
        "Template & Ratings & $\\rho$ median & $\\rho$ range & Exact match",
        body,
        "Coherence ratings against the SummEval expert mean, per template, over the "
        f"{len(cv['judges'])} readable coherence judges. $\\rho$: Spearman correlation between "
        "the judge's rating and the mean of the three expert ratings, median and range "
        "over judges; exact match: agreement with the rounded expert mean, median over "
        "judges; ratings: median number of parsed ratings per judge. Each template is "
        "seen on the items of its four pairs, so the rows differ in items as well as "
        "wording.")
    return tables, csvs, macs
