"""Small-cluster inference, the vendor-balanced mean and the source-record
interval (referee R1, concerns 4, 5 and 8).

No model call; nothing under data/ is written. Called from regen_all.build after
freeze1, so `python scripts/regenerate_results.py --all` regenerates every number
here and `--check` compares them. Every resampling is seeded.

1. CR2 with Satterthwaite degrees of freedom (Bell and McCaffrey 2002; Imbens and
   Kolesar 2016). The pooled mean is an intercept-only regression with residuals
   e_i = d_i - mean and clusters g (vendors) of size n_g. The CR2 adjustment
   A_g = (I - H_gg)^(-1/2) with H_gg = J/n has the constant vector as an
   eigenvector with eigenvalue (1 - n_g/n)^(-1/2), so

       V_CR2 = (1/n^2) sum_g (sum_{i in g} e_i)^2 / (1 - n_g/n).

   The degrees of freedom are the Bell-McCaffrey (Satterthwaite) value under the
   working model of independent homoscedastic errors: with column g of the n x G
   matrix C equal to (I - H)' (1_g / sqrt(1 - n_g/n)) / n,
   df = (tr C'C)^2 / tr((C'C)^2). Balanced clusters give df = G - 1 exactly;
   unbalanced ones give fewer. The test is the paper's one-sided minimum-effect
   test, H0: mean >= -0.02, Holm-corrected over the four tasks.

2. Vendor-balanced mean: the mean of the vendor means, so each vendor weighs the
   same whatever its number of judges. Its 90% interval is a t interval on G - 1
   degrees of freedom over the G vendor means. It is reported beside the
   judge-weighted mean, which is the one every verdict uses.

3. Source-record interval with the paper's own estimator: per readable cell the
   endpoint exactly as the pipeline computes it (de-duplicated call log, an
   unparseable reply disagreeing with every label, the ceiling from both
   templates' repeats, relevance position-balanced with the original-order
   ceiling). Source records are resampled with replacement, one draw per task
   shared by every judge, and the pooled judge mean is recomputed from each
   draw. The point estimate is the full-sample pooled mean, which equals the
   paper's; the interval is the 2.5 and 97.5 percentiles of the draws. Judges
   are held fixed. This replaces the simpler estimator of
   scripts/source_clustered_bootstrap.py for the paper.
"""
from __future__ import annotations

import contextlib
import io
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np

TASKS = ("coherence", "factuality", "preference", "relevance")
CONTRAST = {"coherence": "coherence", "factuality": "factuality",
            "preference": "preference", "relevance": "relevance_bal"}
CODE = {"coherence": "Coh", "factuality": "Fact", "preference": "Pref", "relevance": "Rel"}
SESOI = 0.02
SRC_B = 2000
SRC_SEED = 20261219


# ---------------------------------------------------------------------------
# 1  CR2 with Bell-McCaffrey degrees of freedom
# ---------------------------------------------------------------------------
def cr2_mean(vals: Sequence[float], groups: Sequence[str]) -> dict:
    """-> {mean, se, df, G, n} for the mean of `vals` clustered by `groups`."""
    y = np.asarray(vals, float)
    n = len(y)
    gs = sorted(set(groups))
    G = len(gs)
    mean = float(y.mean())
    e = y - mean
    gi = np.array([gs.index(g) for g in groups])
    ng = np.bincount(gi, minlength=G).astype(float)
    if G < 2 or np.any(ng >= n):
        return dict(mean=mean, se=float("nan"), df=float("nan"), G=G, n=n)
    sums = np.bincount(gi, weights=e, minlength=G)
    var = float(np.sum(sums ** 2 / (1.0 - ng / n)) / n ** 2)
    # Satterthwaite df under the working model sigma^2 I
    C = np.zeros((n, G))
    for g in range(G):
        ind = (gi == g).astype(float)
        C[:, g] = (ind - ng[g] / n) / (n * math.sqrt(1.0 - ng[g] / n))
    CC = C.T @ C
    df = float(np.trace(CC) ** 2 / np.trace(CC @ CC))
    return dict(mean=mean, se=math.sqrt(var), df=df, G=G, n=n)


def t_sf(t: float, df: float) -> float:
    """Upper tail of Student's t for a real df (regularised incomplete beta)."""
    import cluster_by_vendor as CV
    return CV.t_sf(t, df)


def sesoi_p(mean: float, se: float, df: float) -> float:
    """One-sided p of H0: mean >= -SESOI against mean < -SESOI."""
    ts = (mean + SESOI) / se
    return t_sf(-ts, df) if ts < 0 else 1.0 - t_sf(ts, df)


def t_quantile(q: float, df: float) -> float:
    """Upper quantile of t by bisection on t_sf (no scipy in the pipeline)."""
    lo, hi = 0.0, 1000.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if t_sf(mid, df) > q:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def vendor_balanced(vals: Sequence[float], groups: Sequence[str]) -> dict:
    by = defaultdict(list)
    for v, g in zip(vals, groups):
        by[g].append(v)
    vm = {g: float(np.mean(v)) for g, v in sorted(by.items())}
    m = np.array(list(vm.values()))
    G = len(m)
    mean = float(m.mean())
    se = float(m.std(ddof=1) / math.sqrt(G)) if G > 1 else float("nan")
    h = t_quantile(0.05, G - 1) * se if G > 1 else float("nan")
    return dict(mean=mean, se=se, lo=mean - h, hi=mean + h, G=G, vendor_means=vm)


# ---------------------------------------------------------------------------
# 3  source-record interval with the paper's estimator
# ---------------------------------------------------------------------------
def item_source_map(v2_dir: Path, record_re) -> Dict[str, str]:
    """item_id -> source record, read from each row's provenance."""
    out = {}
    for t in TASKS:
        for line in io.open(v2_dir / f"{t}.jsonl", encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            hit = record_re[t].match(r["source"]["source_record_id"])
            if not hit:
                raise ValueError(f"{t}: unexpected source_record_id {r['source']['source_record_id']!r}")
            prev = out.setdefault(r["item_id"], hit.group(1))
            if prev != hit.group(1):
                raise ValueError(f"{r['item_id']}: two source records")
    return out


def _item_sums(M, para: List[dict], rep: List[dict]) -> Dict[str, tuple]:
    """item -> (paraphrase agreements, paraphrase n, repeat agreements, repeat n)
    over items present in both, with the pipeline's jss rule."""
    from metrics_v2 import jss
    pb, rb = defaultdict(list), defaultdict(list)
    for r in para:
        pb[r["item_id"]].append(r)
    for r in rep:
        rb[r["item_id"]].append(r)
    out = {}
    for it in sorted(set(pb) & set(rb)):
        out[it] = (jss(pb[it]) * len(pb[it]), len(pb[it]), jss(rb[it]) * len(rb[it]), len(rb[it]))
    return out


def cell_items(M, raw: Path, judge: str, task: str) -> Dict[str, tuple]:
    RR, RPB = M.RR, M.RPB
    with contextlib.redirect_stdout(io.StringIO()):
        recs = RR._records(raw / f"{judge}_{task}.jsonl", "matched")
    if task != "relevance":
        verdict = [x for x in recs if RR._pair_class(x) == RR.PAIR_BOTH_ANSWERED] or recs
        canon = [r for r in verdict if r.get("ab_order") in (None, "original")]
        return _item_sums(M, RPB._para(canon), RPB._repeat_rows(canon))
    by_item = defaultdict(dict)
    for r in recs:
        by_item[r["item_id"]][r.get("ab_order")] = r
    matched = [(d["original"], d["swapped"]) for d in by_item.values()
               if "original" in d and "swapped" in d
               and RPB._usable(d["original"], "disagree") and RPB._usable(d["swapped"], "disagree")]
    o_m = [o for o, _ in matched]
    s_m = [s for _, s in matched]
    return _item_sums(M, RPB._para(o_m + s_m), RPB._repeat_rows(o_m))


def _delta_from(sums) -> float:
    a = np.array(list(sums.values()), float)
    return a[:, 0].sum() / a[:, 1].sum() - a[:, 2].sum() / a[:, 3].sum()


def source_interval(M, raw: Path, dl: Dict[str, Dict[str, float]], log=print) -> dict:
    src = item_source_map(Path(__file__).resolve().parent.parent / "data" / "v2",
                          M.SCB.RECORD_RE)
    rng = np.random.default_rng(SRC_SEED)
    out = {}
    for t in TASKS:
        judges = sorted(dl[CONTRAST[t]])
        cells = {}
        for j in judges:
            s = cell_items(M, raw, j, t)
            d = _delta_from(s)
            if abs(d - dl[CONTRAST[t]][j]) > 1e-9:
                raise ValueError(f"{j} {t}: source-record estimator gives {d}, "
                                 f"pipeline {dl[CONTRAST[t]][j]}")
            cells[j] = s
        records = sorted({src[it] for s in cells.values() for it in s})
        ri = {r: k for k, r in enumerate(records)}
        R = len(records)
        # per judge, per record sums of the four quantities
        agg = np.zeros((len(judges), R, 4))
        for a, j in enumerate(judges):
            for it, v in cells[j].items():
                agg[a, ri[src[it]]] += v
        counts = rng.multinomial(R, np.full(R, 1.0 / R), size=SRC_B).astype(float)  # B x R
        tot = np.einsum("br,jrk->bjk", counts, agg)                                   # B x J x 4
        with np.errstate(invalid="ignore", divide="ignore"):
            dj = tot[:, :, 0] / tot[:, :, 1] - tot[:, :, 2] / tot[:, :, 3]
        draws = np.nanmean(dj, axis=1)
        mean = float(np.mean([dl[CONTRAST[t]][j] for j in judges]))
        out[t] = dict(mean=mean, lo=float(np.percentile(draws, 2.5)),
                      hi=float(np.percentile(draws, 97.5)), n_records=R,
                      n_judges=len(judges), n_items=len({it for s in cells.values() for it in s}))
    log("  source-record interval (paper's estimator): " + ", ".join(
        f"{t} {out[t]['mean']:.3f} [{out[t]['lo']:.3f}, {out[t]['hi']:.3f}]" for t in TASKS))
    return out


# ---------------------------------------------------------------------------
def compute(M, D, f1, raw: Path, log=print) -> dict:
    import freeze1 as F1
    CV, holm = M.CV, M.MULT.holm
    dl = f1["dl"]
    res = {"tasks": {}}
    for t in TASKS:
        js = sorted(dl[CONTRAST[t]])
        vals = [dl[CONTRAST[t]][j] for j in js]
        grp = [CV.vendor(j) for j in js]
        c1 = F1._vendor_test(CV, vals, grp)
        c2 = cr2_mean(vals, grp)
        assert abs(c2["mean"] - c1["mean"]) < 1e-12
        c2["p_sesoi"] = sesoi_p(c2["mean"], c2["se"], c2["df"])
        c2["p_null"] = 2.0 * t_sf(abs(c2["mean"] / c2["se"]), c2["df"])
        res["tasks"][t] = dict(cr1=c1, cr2=c2, balanced=vendor_balanced(vals, grp),
                               judges=js, vendors=sorted(set(grp)))
    h = F1._holm(holm, {t: res["tasks"][t]["cr2"]["p_sesoi"] for t in TASKS})
    for t in TASKS:
        res["tasks"][t]["cr2"]["holm"] = h[t]
    log("  CR2/Bell-McCaffrey: " + ", ".join(
        f"{t} df {res['tasks'][t]['cr2']['df']:.2f} p_holm {h[t][0]:.4f}" for t in TASKS))
    res["source"] = source_interval(M, raw, dl, log=log)
    return res


def build_outputs(RA, M, res):
    """-> (tables {name: tex}, csvs {name: text}, macro callbacks list)."""
    tables, csvs, macs = {}, {}, []

    def mnum(name, x, places=3): macs.append(("num", name, x, places))
    def mint(name, x): macs.append(("int", name, x))
    def mp(name, x): macs.append(("p", name, x))
    def mtxt(name, x): macs.append(("add", name, x))

    rows = []
    for t in TASKS:
        r = res["tasks"][t]
        c = CODE[t]
        c1, c2, b = r["cr1"], r["cr2"], r["balanced"]
        mnum("CrTwo" + c + "SE", c2["se"], 4)
        mnum("CrOne" + c + "SE", c1["se"], 4)
        mnum("CrTwo" + c + "DF", c2["df"], 1)
        mp("CrTwo" + c + "P", c2["p_sesoi"])
        mp("CrTwo" + c + "PHolm", c2["holm"][0])
        mtxt("CrTwo" + c + "Rejects", "yes" if c2["holm"][1] else "no")
        mnum("VBal" + c + "Mean", b["mean"])
        mnum("VBal" + c + "Lo", b["lo"])
        mnum("VBal" + c + "Hi", b["hi"])
        mint("VBal" + c + "NVendors", b["G"])
        s = res["source"][t]
        mnum("SrcRec" + c + "Mean", s["mean"])
        mnum("SrcRec" + c + "Lo", s["lo"])
        mnum("SrcRec" + c + "Hi", s["hi"])
        mint("SrcRec" + c + "NRecords", s["n_records"])
        mint("SrcRec" + c + "NJudges", s["n_judges"])
        rows.append([CONTRAST[t], c1["n"], c1["G"], c1["mean"], c1["se"], c2["se"], c2["df"],
                     c2["p_sesoi"], c2["holm"][0], int(c2["holm"][1]),
                     b["mean"], b["lo"], b["hi"], s["mean"], s["lo"], s["hi"], s["n_records"]])
    mp("CrTwoNullPMax", max(res["tasks"][t]["cr2"]["p_null"] for t in TASKS))
    dfs = [res["tasks"][t]["cr2"]["df"] for t in TASKS]
    mnum("CrTwoDFMin", min(dfs), 1)
    mnum("CrTwoDFMax", max(dfs), 1)
    ratios = [res["tasks"][t]["cr2"]["se"] / res["tasks"][t]["cr1"]["se"] for t in TASKS]
    mnum("CrTwoSERatioMin", min(ratios), 2)
    mnum("CrTwoSERatioMax", max(ratios), 2)
    mint("SrcRecNBoot", SRC_B)
    csvs["figures/fig_cr2_balanced.csv"] = RA._csv(
        ["contrast", "n_judges", "n_vendors", "mean", "se_cr1", "se_cr2", "df_bm",
         "p_sesoi_cr2", "holm_adj_sesoi_cr2", "holm_reject_sesoi_cr2",
         "vendor_balanced_mean", "vendor_balanced_lo90", "vendor_balanced_hi90",
         "source_mean", "source_lo95", "source_hi95", "source_n_records"], rows)
    body = []
    for t in TASKS:
        s = res["source"][t]
        body.append(" & ".join([t, str(s["n_records"]), str(s["n_judges"]),
                                RA.cell_num(s["mean"], 3, True),
                                RA.cell_ci(s["lo"], s["hi"], 3)]))
    tables["source_record.tex"] = RA._table(
        "source_record", "lrrrl",
        "Task & Records & Judges & Mean & 95\\% interval",
        body,
        "Pooled $\\Delta\\mathrm{JSS}$ with source records resampled, judges held fixed. "
        "The estimator is the paper's (Section~\\ref{sec:repeat}); relevance is "
        "position-balanced. " + f"{SRC_B:,}".replace(",", "{,}") + " draws, one per task "
        "shared by every judge; percentile interval.")
    return tables, csvs, macs
