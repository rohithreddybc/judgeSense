"""Freeze 1 analyses (MASTER_PLAN V14): Wave A analyses that need no new model call.

Called from regen_all.build, so `python scripts/regenerate_results.py --all`
regenerates every number here. Nothing under data/ is written. Output is
deterministic (every resampling is seeded; results do not depend on workers).

    1  paired cross-task ratios over the judges readable on all four tasks (F8)
    2  refusal-discordance rate per judge (F17)
    5  wild-cluster bootstrap (Webb weights, vendor clusters) and
       leave-one-vendor-out for the four confirmatory contrasts
    6  parser sensitivity: primary parser, pre-registered answer-line parser,
       drop-unparseable
    7  judges as annotators: Krippendorff alpha across judges, and cross-judge
       item instability
    8  release date per judge (data/judge_release_dates.csv) against DeltaJSS
    9  check of the finite-call correction of Feng et al. (arXiv 2608.16253)
    +  swap consistency joined to DeltaJSS per cell (figure data)

Items 3 and 4 (swap-consistency column, Opus-excluded tables) are produced by
regen_all itself.
"""
from __future__ import annotations

import contextlib
import csv
import importlib
import io
import json
import math
import statistics
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

REPO = Path(__file__).resolve().parent.parent
RELEASE_CSV = REPO / "data" / "judge_release_dates.csv"
TASKS = ("coherence", "factuality", "preference", "relevance")
CODE = {"coherence": "Coh", "factuality": "Fact", "preference": "Pref", "relevance": "Rel"}
SESOI = 0.02
SLOTS = (("a", "decision_a", "prompt_a_raw"), ("b", "decision_b", "prompt_b_raw"),
         ("a_repeat", "decision_a_repeat", "prompt_a_repeat_raw"),
         ("b_repeat", "decision_b_repeat", "prompt_b_repeat_raw"))
UNCLEAR = "UNCLEAR"
WEBB = np.array([-math.sqrt(1.5), -1.0, -math.sqrt(0.5), math.sqrt(0.5), 1.0, math.sqrt(1.5)])
WILD_B = 19999
WILD_SEED = 20261216
BOOT_B = 4000


def _mods():
    import regen_all as RA
    RA._ensure_paths()
    imp = importlib.import_module
    return RA, imp("regenerate_results"), imp("cluster_by_vendor"), imp("multiplicity"), \
        imp("relevance_position_balanced")


# ---------------------------------------------------------------------------
# generic helpers
# ---------------------------------------------------------------------------
def _csv(RA, header, rows):
    return RA._csv(header, rows)


def _cr1(vals, groups):
    """Cluster-robust SE of a mean, exactly as scripts/cluster_by_vendor.cluster_se."""
    n = len(vals)
    mean = float(np.mean(vals))
    by = defaultdict(float)
    for v, g in zip(vals, groups):
        by[g] += v - mean
    G = len(by)
    if G < 2:
        return mean, float("nan"), G
    ss = sum(e * e for e in by.values())
    return mean, math.sqrt((G / (G - 1.0)) * ss / (n * n)), G


def _vendor_test(CV, vals, groups, holm_fn=None):
    mean, se, G = _cr1(vals, groups)
    df = G - 1
    if not (se > 0) or df < 1:
        return dict(n=len(vals), G=G, mean=mean, se=se, t=None, df=df, p_null=None, p_sesoi=None)
    t0 = mean / se
    ts = (mean + SESOI) / se
    p_null = 2 * CV.t_sf(abs(t0), df)
    p_sesoi = CV.t_sf(abs(ts), df) if ts < 0 else 1.0 - CV.t_sf(abs(ts), df)
    return dict(n=len(vals), G=G, mean=mean, se=se, t=t0, df=df, t_sesoi=ts,
                p_null=p_null, p_sesoi=p_sesoi)


def _holm(M_holm, ps):
    ok = {k: v for k, v in ps.items() if v is not None}
    h = M_holm(ok, alpha=0.05)
    return {k: (h[k]["p_adj"], bool(h[k]["reject"])) for k in h}


def _ranks(x):
    x = np.asarray(x, dtype=float)
    _, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
    csum = np.cumsum(cnt)
    avg = csum - (cnt - 1) / 2.0
    return avg[inv]


def spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3:
        return float("nan")
    rx, ry = _ranks(x), _ranks(y)
    sx, sy = rx.std(), ry.std()
    if sx == 0 or sy == 0:
        return float("nan")
    return float(np.mean((rx - rx.mean()) * (ry - ry.mean())) / (sx * sy))


def _pct(a, lo=2.5, hi=97.5):
    a = np.asarray([v for v in a if v == v])
    if len(a) == 0:
        return None, None
    return float(np.percentile(a, lo)), float(np.percentile(a, hi))


def _vendor_resample_index(groups, rng):
    """Indices of a vendor-level resample (vendors drawn with replacement)."""
    vs = sorted(set(groups))
    by = defaultdict(list)
    for i, g in enumerate(groups):
        by[g].append(i)
    pick = rng.integers(0, len(vs), size=len(vs))
    return [i for p in pick for i in by[vs[p]]], [vs[p] for p in pick]


# ---------------------------------------------------------------------------
# per-judge delta table (the four contrasts' inputs)
# ---------------------------------------------------------------------------
def judge_deltas(M, D):
    """-> {contrast: {judge: delta}} for coherence, factuality, preference,
    relevance_bal (position-balanced) and relevance_orig (original order)."""
    cells = D["multiplicity"]["readable_cells_bh"]
    out = {t: {} for t in ("coherence", "factuality", "preference", "relevance_orig")}
    for c in cells.values():
        key = "relevance_orig" if c["task"] == "relevance" else c["task"]
        out[key][c["judge"]] = c["delta"]
    out["relevance_bal"] = {}
    rpb = D["relevance_position_balanced"]
    for j in sorted(out["relevance_orig"]):
        b = ((rpb["cells"].get(j) or {}).get("disagree") or {}).get("balanced")
        if b and b.get("delta") is not None:
            out["relevance_bal"][j] = b["delta"]
    return out


CONTRASTS = ("coherence", "factuality", "preference", "relevance_bal", "relevance_orig")


# ---------------------------------------------------------------------------
# 1  paired cross-task ratios
# ---------------------------------------------------------------------------
def paired_ratios(M, D, dl):
    CV = M.CV
    readable = D["multiplicity"]["readable_cells_bh"]
    by_judge = defaultdict(set)
    for c in readable.values():
        by_judge[c["judge"]].add(c["task"])
    full = sorted(j for j, ts in by_judge.items() if set(TASKS) <= ts and j in dl["relevance_bal"])
    vend = [CV.vendor(j) for j in full]
    mat = {t: np.array([dl[t][j] for j in full]) for t in CONTRASTS}
    pairs = [("coherence", "factuality"), ("coherence", "preference"), ("coherence", "relevance_bal"),
             ("preference", "factuality"), ("preference", "relevance_bal"),
             ("factuality", "relevance_bal"), ("coherence", "relevance_orig"),
             ("preference", "relevance_orig"), ("factuality", "relevance_orig")]
    rng = np.random.default_rng(WILD_SEED + 1)
    out = {"judges": full, "n": len(full), "vendors": sorted(set(vend)),
           "means": {t: float(mat[t].mean()) for t in CONTRASTS}, "ratios": {}}
    idx_draws = []
    for _ in range(BOOT_B):
        idx, _ = _vendor_resample_index(vend, rng)
        idx_draws.append(np.array(idx))
    for num, den in pairs:
        r = float(mat[num].mean() / mat[den].mean())
        per = mat[num] / mat[den]
        bs = [float(mat[num][i].mean() / mat[den][i].mean()) for i in idx_draws
              if mat[den][i].mean() != 0]
        lo, hi = _pct(bs)
        unp_num = np.mean(list(dl[num].values()))
        unp_den = np.mean(list(dl[den].values()))
        out["ratios"][f"{num}/{den}"] = {
            "num": num, "den": den, "ratio_of_means": r, "ci_lo": lo, "ci_hi": hi,
            "median_judge_ratio": float(np.median(per)),
            "n_judges_num_larger": int(np.sum(np.abs(mat[num]) > np.abs(mat[den]))),
            "unpaired_ratio": float(unp_num / unp_den),
            "n_unpaired_num": len(dl[num]), "n_unpaired_den": len(dl[den])}
    return out


# ---------------------------------------------------------------------------
# 5  wild-cluster bootstrap and leave-one-vendor-out
# ---------------------------------------------------------------------------
def _wild_p(vals, groups, mu0, alt, rng):
    """Null-imposed wild cluster bootstrap-t for a mean (Webb six-point weights).

    Restricted residuals u_i = d_i - mu0; y*_i = mu0 + w_g u_i with one weight per
    vendor; t* = (mean(y*) - mu0) / CR1 SE(y*). alt = "two" or "less"."""
    vals = np.asarray(vals, float)
    gs = sorted(set(groups))
    gi = np.array([gs.index(g) for g in groups])
    G = len(gs)
    mean, se, _ = _cr1(vals, groups)
    t_obs = (mean - mu0) / se
    u = vals - mu0
    w = WEBB[rng.integers(0, 6, size=(WILD_B, G))][:, gi]        # B x n
    y = w * u                                                    # y* - mu0
    ybar = y.mean(axis=1)
    e = np.zeros((WILD_B, G))
    for g in range(G):
        m = gi == g
        e[:, g] = (y[:, m] - ybar[:, None]).sum(axis=1)
    n = len(vals)
    se_b = np.sqrt((G / (G - 1.0)) * (e ** 2).sum(axis=1) / n ** 2)
    ok = se_b > 0
    t_b = ybar[ok] / se_b[ok]
    if alt == "two":
        cnt = int(np.sum(np.abs(t_b) >= abs(t_obs) - 1e-12))
    else:
        cnt = int(np.sum(t_b <= t_obs + 1e-12))
    return (cnt + 1.0) / (len(t_b) + 1.0), float(t_obs)


def wild_and_loo(M, D, dl):
    CV, holm = M.CV, M.MULT.holm
    out = {"contrasts": {}, "loo": {}}
    rng = np.random.default_rng(WILD_SEED)
    for c in CONTRASTS:
        js = sorted(dl[c])
        vals = [dl[c][j] for j in js]
        grp = [CV.vendor(j) for j in js]
        t = _vendor_test(CV, vals, grp)
        p_null_w, _ = _wild_p(vals, grp, 0.0, "two", rng)
        p_sesoi_w, _ = _wild_p(vals, grp, -SESOI, "less", rng)
        out["contrasts"][c] = dict(t, p_null_wild=p_null_w, p_sesoi_wild=p_sesoi_w,
                                   vendors=sorted(set(grp)))
    for fam_name, rel in (("bal", "relevance_bal"), ("orig", "relevance_orig")):
        fam = ("coherence", "factuality", "preference", rel)
        for key, label in (("p_null", "null_t"), ("p_sesoi", "sesoi_t"),
                           ("p_null_wild", "null_wild"), ("p_sesoi_wild", "sesoi_wild")):
            h = _holm(holm, {c: out["contrasts"][c][key] for c in fam})
            for c in fam:
                out["contrasts"][c][f"holm_{label}_{fam_name}"] = h[c]
    # leave one vendor out (Holm family: the position-balanced four)
    vendors = sorted({CV.vendor(j) for c in CONTRASTS for j in dl[c]})
    fam = ("coherence", "factuality", "preference", "relevance_bal")
    for v in vendors:
        res = {}
        for c in CONTRASTS:
            js = [j for j in sorted(dl[c]) if CV.vendor(j) != v]
            res[c] = _vendor_test(CV, [dl[c][j] for j in js], [CV.vendor(j) for j in js])
            res[c]["n_dropped"] = len(dl[c]) - len(js)
        hs = _holm(holm, {c: res[c]["p_sesoi"] for c in fam})
        hn = _holm(holm, {c: res[c]["p_null"] for c in fam})
        for c in fam:
            res[c]["holm_sesoi"] = hs[c]
            res[c]["holm_null"] = hn[c]
        out["loo"][v] = res
    return out


# ---------------------------------------------------------------------------
# 6  parser sensitivity (workers)
# ---------------------------------------------------------------------------
def _load_with_raw(RR, path: Path):
    recs = RR._records(path, "matched")
    by, order = {}, []
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        pid = str(r.get("pair_id"))
        if pid not in by:
            order.append(pid)
        by[pid] = r
    keep = [by[p] for p in order if by[p].get("budget_policy") in ("matched", None)]
    assert len(keep) == len(recs), (path.name, len(keep), len(recs))
    for a, b in zip(recs, keep):
        assert a["decision_a"] == b.get("decision_a", UNCLEAR)
    return recs, keep


def _policy_worker(args):
    """One raw file -> per-cell numbers under primary / answer-line / drop."""
    path, = args
    import regen_all as RA
    RA._ensure_paths()
    RR = importlib.import_module("regenerate_results")
    RPB = importlib.import_module("relevance_position_balanced")
    W = importlib.import_module("src.waveb")
    path = Path(path)
    judge, task = path.stem.rsplit("_", 1)
    with contextlib.redirect_stdout(io.StringIO()):
        recs, rows = _load_with_raw(RR, path)
    n_out = n_unclear = n_changed = n_unclear_after = 0
    arm_unclear = arm_resolved = 0
    new = []
    for r, row in zip(recs, rows):
        q = dict(r)
        for slot, dkey, rkey in SLOTS:
            d = r.get(dkey)
            if d is None or rkey not in row:
                continue
            usage = row.get("usage_" + slot) or {}
            raw = row.get(rkey)
            skip = (row.get("error") or (isinstance(raw, str) and raw.startswith("ERROR:"))
                    or usage.get("error") or (usage and usage.get("finish_reason") is None)
                    or RR._is_refusal_reason(usage.get("finish_reason")))
            n_out += 1
            n_unclear += d == UNCLEAR
            if skip:
                if slot in ("a", "b"):
                    arm_unclear += d == UNCLEAR
                n_unclear_after += d == UNCLEAR
                continue
            nd = W.parse_answer_line(task, raw)
            if nd != d:
                n_changed += 1
            if slot in ("a", "b"):
                arm_unclear += d == UNCLEAR
                arm_resolved += d == UNCLEAR and nd != UNCLEAR
            q[dkey] = nd
            n_unclear_after += nd == UNCLEAR
        new.append(q)

    out = {"judge": judge, "task": task, "n_outputs": n_out, "n_unclear_primary": n_unclear,
           "n_unclear_answerline": n_unclear_after, "n_changed": n_changed,
           "arm_unclear_primary": arm_unclear, "arm_resolved": arm_resolved,
           "unparseable_rate_primary": RR._malformed_rate(recs),
           "unparseable_rate_answerline": RR._malformed_rate(new)}

    def cell_delta(rs, policy):
        verdict = [x for x in rs if RR._pair_class(x) == RR.PAIR_BOTH_ANSWERED]
        use = verdict or rs
        if policy == "drop":
            orig = RR.jss_repeat_delta

            def wrapped(*a, **k):
                k["unclear_policy"] = "drop"
                return orig(*a, **k)
            RR.jss_repeat_delta = wrapped
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    return RR._repeat_delta(use, all_recs=rs)
            finally:
                RR.jss_repeat_delta = orig
        with contextlib.redirect_stdout(io.StringIO()):
            return RR._repeat_delta(use, all_recs=rs)

    def slim(d):
        if not d:
            return None
        return {k: d.get(k) for k in ("delta", "ci_lower", "ci_upper", "jss", "jss_rep",
                                      "n_clusters", "item_loss_fraction")}

    for pol, rs in (("primary", recs), ("answerline", new), ("drop", recs)):
        if task == "relevance":
            with contextlib.redirect_stdout(io.StringIO()):
                jc = RPB.judge_cell(rs, "drop" if pol == "drop" else "disagree")
            out[pol] = {"original_full": slim(jc.get("original_full")),
                        "balanced": slim(jc.get("balanced"))}
        else:
            out[pol] = slim(cell_delta(rs, pol))
    return out


def parser_sensitivity(M, D, raw: Path, jobs: int, dl_primary, cells=None, exclude=()):
    """`cells` (a previous result's "cells") skips the per-file workers;
    `exclude` removes judges from the pools (used for the Opus-excluded tables)."""
    CV, holm = M.CV, M.MULT.holm
    if cells is None:
        files = sorted(raw.glob("*_*.jsonl"))
        work = [(str(f),) for f in files]
        if jobs > 1:
            with ProcessPoolExecutor(max_workers=jobs) as pool:
                res = list(pool.map(_policy_worker, work))
        else:
            res = [_policy_worker(w) for w in work]
        cells = {(r["judge"], r["task"]): r for r in res}
    cells = {k: v for k, v in cells.items() if k[0] not in exclude}
    mult = D["multiplicity"]["cells"]
    pools = {}
    for pol in ("primary", "answerline", "drop"):
        vals = {t: {} for t in ("coherence", "factuality", "preference", "relevance_bal",
                                "relevance_orig")}
        for (j, t), r in cells.items():
            p = r[pol]
            if not p:
                continue
            base = mult.get(f"{j}|{t}")
            n_ok = base is not None and not base["below_support_floor"]
            if t == "relevance":
                o, b = p["original_full"], p["balanced"]
                if o and o.get("delta") is not None and o["jss_rep"] >= 0.9 and n_ok:
                    vals["relevance_orig"][j] = o["delta"]
                    if b and b.get("delta") is not None:
                        vals["relevance_bal"][j] = b["delta"]
            elif p.get("delta") is not None and p["jss_rep"] >= 0.9 and n_ok:
                vals[t][j] = p["delta"]
        tests = {}
        for c, d in vals.items():
            js = sorted(d)
            if len(js) >= 3:
                tests[c] = _vendor_test(CV, [d[j] for j in js], [CV.vendor(j) for j in js])
        fam = ("coherence", "factuality", "preference", "relevance_bal")
        hs = _holm(holm, {c: tests[c]["p_sesoi"] for c in fam if c in tests})
        hn = _holm(holm, {c: tests[c]["p_null"] for c in fam if c in tests})
        for c in fam:
            if c in tests:
                tests[c]["holm_sesoi"], tests[c]["holm_null"] = hs[c], hn[c]
        pools[pol] = {"values": vals, "tests": tests}
    for pol in ("answerline", "drop"):
        fixed = {}
        for c, d in pools[pol]["values"].items():
            js = sorted(set(d) & set(pools["primary"]["values"][c]))
            if len(js) >= 3:
                fixed[c] = _vendor_test(CV, [d[j] for j in js], [CV.vendor(j) for j in js])
        fam = ("coherence", "factuality", "preference", "relevance_bal")
        hs = _holm(holm, {c: fixed[c]["p_sesoi"] for c in fam if c in fixed})
        for c in fam:
            if c in fixed:
                fixed[c]["holm_sesoi"] = hs[c]
        pools[pol]["fixed"] = fixed
    return {"cells": cells, "pools": pools}


# ---------------------------------------------------------------------------
# 7  judges as annotators
# ---------------------------------------------------------------------------
def _canonical_rows(RR, path):
    with contextlib.redirect_stdout(io.StringIO()):
        recs = RR._records(path, "matched")
    return recs


def _usable_slot(RR, r, arm):
    return not (RR._arm_refused(r, arm) or RR._arm_transport_failed(r, arm)) \
        and r.get(f"decision_{arm}") not in (None, UNCLEAR)


def load_ratings(M, raw: Path):
    """-> {task: {order: {arm: {judge: {item: label}}}}} and flips."""
    RR = M.RR
    rat = {t: {} for t in TASKS}
    flip = {t: defaultdict(dict) for t in TASKS}      # task -> judge -> item -> [flags]
    for f in sorted(raw.glob("*_*.jsonl")):
        judge, task = f.stem.rsplit("_", 1)
        recs = _canonical_rows(RR, f)
        for r in recs:
            order = r.get("ab_order") or "original"
            it = r["item_id"]
            for arm in ("a", "b"):
                if _usable_slot(RR, r, arm):
                    rat[task].setdefault(order, {}).setdefault(arm, {}).setdefault(judge, {})[it] = \
                        r[f"decision_{arm}"]
            if _usable_slot(RR, r, "a") and _usable_slot(RR, r, "b"):
                flip[task][judge].setdefault(it, []).append(int(r["decision_a"] != r["decision_b"]))
    return rat, flip


def krippendorff_alpha(unit_counts, categories, metric, weights=None):
    """unit_counts: U x C integer array (ratings per unit and category)."""
    N = np.asarray(unit_counts, float)
    m = N.sum(axis=1)
    keep = m >= 2
    N, m = N[keep], m[keep]
    if len(m) == 0:
        return float("nan"), 0, 0
    per = (N[:, :, None] * N[:, None, :] - np.einsum("uc,ck->uck", N, np.eye(N.shape[1]))) \
        / (m - 1)[:, None, None]
    if weights is not None:
        per = per * weights[:, None, None]
    o = per.sum(axis=0)
    return _alpha_from_o(o, metric), int(len(m)), int(m.sum())


def _alpha_from_o(o, metric):
    nc = o.sum(axis=1)
    n = nc.sum()
    C = len(nc)
    if metric == "nominal":
        delta = 1.0 - np.eye(C)
    else:                                   # ordinal
        cum = np.cumsum(nc)
        delta = np.zeros((C, C))
        for c in range(C):
            for k in range(C):
                if c == k:
                    continue
                lo, hi = min(c, k), max(c, k)
                s = nc[lo:hi + 1].sum() - (nc[lo] + nc[hi]) / 2.0
                delta[c, k] = s * s
    d_o = (o * delta).sum() / n
    d_e = (np.outer(nc, nc) * delta).sum() / (n * (n - 1)) if n > 1 else float("nan")
    if not d_e or d_e != d_e:
        return float("nan")
    return float(1.0 - d_o / d_e)


def alpha_table(M, rat, nboot=1000):
    out = []
    rng = np.random.default_rng(WILD_SEED + 7)
    spec = [("coherence", "original", "ordinal"), ("factuality", "original", "nominal"),
            ("preference", "original", "nominal"), ("relevance", "original", "nominal"),
            ("relevance", "swapped", "nominal")]
    for task, order, metric in spec:
        for arm in ("a", "b"):
            d = rat.get(task, {}).get(order, {}).get(arm)
            if not d:
                continue
            cats = sorted({v for jr in d.values() for v in jr.values()})
            ci = {c: i for i, c in enumerate(cats)}
            items = sorted({it for jr in d.values() for it in jr})
            ii = {it: i for i, it in enumerate(items)}
            N = np.zeros((len(items), len(cats)))
            for jr in d.values():
                for it, v in jr.items():
                    N[ii[it], ci[v]] += 1
            a, nu, nr = krippendorff_alpha(N, cats, metric)
            bs = []
            for _ in range(nboot):
                idx = rng.integers(0, len(items), size=len(items))
                x, _u, _r = krippendorff_alpha(N[idx], cats, metric)
                bs.append(x)
            lo, hi = _pct(bs)
            out.append(dict(task=task, order=order, arm=arm.upper(), metric=metric,
                            n_judges=len(d), n_items=nu, n_ratings=nr, alpha=a,
                            ci_lo=lo, ci_hi=hi, n_categories=len(cats)))
    return out


def instability(M, flip):
    CV = M.CV
    rng = np.random.default_rng(WILD_SEED + 11)
    res = {}
    for task in TASKS:
        fl = {j: {it: float(np.mean(v)) for it, v in d.items()} for j, d in flip[task].items()}
        judges = sorted(fl)
        n_items = len({it for d in fl.values() for it in d})
        # judges with a usable share of the items
        judges = [j for j in judges if len(fl[j]) >= 0.5 * n_items]
        k = len(judges)
        rho = np.full((k, k), np.nan)
        for a in range(k):
            for b in range(a + 1, k):
                common = sorted(set(fl[judges[a]]) & set(fl[judges[b]]))
                if len(common) >= 50:
                    rho[a, b] = rho[b, a] = spearman([fl[judges[a]][i] for i in common],
                                                     [fl[judges[b]][i] for i in common])
        vend = [CV.vendor(j) for j in judges]
        same = np.array([[vend[a] == vend[b] for b in range(k)] for a in range(k)])
        iu = np.triu_indices(k, 1)
        valid = ~np.isnan(rho[iu])
        allp = rho[iu][valid]
        cross = rho[iu][valid & ~same[iu]]
        within = rho[iu][valid & same[iu]]

        def cross_mean(idx):
            sel = np.array(idx)
            sub = rho[np.ix_(sel, sel)]
            sm = same[np.ix_(sel, sel)]
            ident = np.array([[judges[a] == judges[b] for b in sel] for a in sel])
            msk = ~np.isnan(sub) & ~sm & ~ident
            msk = np.triu(msk, 1)
            return float(sub[msk].mean()) if msk.any() else float("nan")

        bs = []
        for _ in range(2000):
            idx, _v = _vendor_resample_index(vend, rng)
            bs.append(cross_mean(idx))
        lo, hi = _pct(bs)
        # variance inflation of the per-item flip count among well-covered judges
        cov_j = [j for j in judges if len(fl[j]) >= 0.9 * n_items]
        items = sorted(set.intersection(*[set(fl[j]) for j in cov_j])) if cov_j else []
        if len(cov_j) >= 3 and len(items) >= 30:
            X = np.array([[fl[j][i] for j in cov_j] for i in items])
            vif = float(X.sum(axis=1).var(ddof=1) / X.var(axis=0, ddof=1).sum())
            item_counts = X.sum(axis=1)
            top = sorted(zip(items, item_counts), key=lambda t: (-t[1], t[0]))
        else:
            vif, item_counts, top = None, None, []
        res[task] = dict(
            n_judges=k, n_pairs=int(valid.sum()), mean_rho=float(allp.mean()) if len(allp) else None,
            median_rho=float(np.median(allp)) if len(allp) else None,
            mean_rho_cross=float(cross.mean()) if len(cross) else None,
            mean_rho_within=float(within.mean()) if len(within) else None,
            n_within=len(within), n_cross=len(cross), ci_lo=lo, ci_hi=hi,
            share_positive=float((allp > 0).mean()) if len(allp) else None,
            vif=vif, n_cov_judges=len(cov_j), n_cov_items=len(items),
            flip_rate_mean=float(np.mean([np.mean(list(fl[j].values())) for j in judges])),
            top_items=[(i, float(c)) for i, c in top[:5]],
            judges=judges, rho=rho.tolist(), vendors=vend,
            flip_rate_by_judge={j: float(np.mean(list(fl[j].values()))) for j in judges})
    return res


# ---------------------------------------------------------------------------
# 8  release date against DeltaJSS
# ---------------------------------------------------------------------------
def _days(s):
    import datetime
    parts = s.split("-")
    y, m = int(parts[0]), int(parts[1]) if len(parts) > 1 else 6
    d = int(parts[2]) if len(parts) > 2 else 15
    return datetime.date(y, m, d).toordinal()


def release_vs_delta(M, D, dl):
    CV = M.CV
    if not RELEASE_CSV.exists():
        return None
    rows = list(csv.DictReader(open(RELEASE_CSV, encoding="utf-8")))
    rel = {r["judge"]: r for r in rows}
    out = {"rows": rows, "tests": {}}
    rng = np.random.default_rng(WILD_SEED + 13)
    series = {t: dl[t] for t in ("coherence", "factuality", "preference", "relevance_bal")}
    judge_mean = defaultdict(list)
    for t, d in series.items():
        for j, v in d.items():
            judge_mean[j].append(v)
    series["mean_over_tasks"] = {j: float(np.mean(v)) for j, v in judge_mean.items()}
    for name, d in series.items():
        for subset in ("all", "day_precision", "vendor_verified"):
            js = [j for j in sorted(d) if j in rel and rel[j]["release_date"] not in ("", "UNKNOWN")]
            if subset == "day_precision":
                js = [j for j in js if rel[j]["date_precision"] == "day"]
            if subset == "vendor_verified":
                js = [j for j in js if rel[j].get("vendor_verified") == "yes"]
            if len(js) < 5:
                continue
            x = np.array([_days(rel[j]["release_date"]) for j in js], float)
            y = np.array([d[j] for j in js], float)
            vend = [CV.vendor(j) for j in js]
            r = spearman(x, y)
            slope = float(np.polyfit(x / 365.25, y, 1)[0])
            bs_r, bs_s = [], []
            for _ in range(2000):
                idx, _v = _vendor_resample_index(vend, rng)
                xi, yi = x[idx], y[idx]
                if len(set(xi)) > 2:
                    bs_r.append(spearman(xi, yi))
                    bs_s.append(float(np.polyfit(xi / 365.25, yi, 1)[0]))
            out["tests"][f"{name}|{subset}"] = dict(
                series=name, subset=subset, n=len(js), n_vendors=len(set(vend)), rho=r,
                rho_ci=_pct(bs_r), slope_per_year=slope, slope_ci=_pct(bs_s),
                first=min(rel[j]["release_date"] for j in js),
                last=max(rel[j]["release_date"] for j in js))
    return out


# ---------------------------------------------------------------------------
# 9  finite-call correction (Feng et al., arXiv 2608.16253)
# ---------------------------------------------------------------------------
def feng_check(M, raw: Path):
    """Compare the pipeline's repeat-adjusted estimator with the all-distinct-pairs
    (corrected) estimator on rows where all four calls are usable.

    ours   : mean agree(a,b) - mean over {(a,a'),(b,b')} of agree
    corr   : mean over the four cross pairs {a,a'} x {b,b'} of agree(.,.) minus the
             same repeat term. Every pair joins two DISTINCT calls, so each term is
             unbiased for the product of response distributions (Feng et al., Eq. 4),
             and the four-pair mean is the minimum-variance form (Prop. S12).
    plugin : self-agreement counted from the plug-in squared norm, which includes
             a call's agreement with itself; biased up by (1 - A_rep)/R with R = 2.
    """
    RR = M.RR
    cells = []
    for f in sorted(raw.glob("*_*.jsonl")):
        judge, task = f.stem.rsplit("_", 1)
        recs = _canonical_rows(RR, f)
        ok = []
        for r in recs:
            if r.get("ab_order") not in (None, "original"):
                continue
            if any(r.get(k) is None for k in ("decision_a", "decision_b", "decision_a_repeat",
                                              "decision_b_repeat")):
                continue
            if not all(_usable_slot_rep(RR, r, s) for s in ("a", "b", "a_repeat", "b_repeat")):
                continue
            ok.append(r)
        if len(ok) < 100:
            continue

        def ag(x, y):
            return float(x == y and x != UNCLEAR)
        para = np.array([ag(r["decision_a"], r["decision_b"]) for r in ok])
        rep = np.array([(ag(r["decision_a"], r["decision_a_repeat"]) +
                         ag(r["decision_b"], r["decision_b_repeat"])) / 2 for r in ok])
        cross4 = np.array([(ag(r["decision_a"], r["decision_b"]) + ag(r["decision_a"], r["decision_b_repeat"])
                            + ag(r["decision_a_repeat"], r["decision_b"])
                            + ag(r["decision_a_repeat"], r["decision_b_repeat"])) / 4 for r in ok])
        d_ours, d_corr = para - rep, cross4 - rep
        n = len(ok)
        a_rep = float(rep.mean())
        cells.append(dict(
            judge=judge, task=task, n=n, delta_ours=float(d_ours.mean()),
            delta_corrected=float(d_corr.mean()), diff=float(d_corr.mean() - d_ours.mean()),
            se_ours=float(d_ours.std(ddof=1) / math.sqrt(n)),
            se_corrected=float(d_corr.std(ddof=1) / math.sqrt(n)),
            a_rep=a_rep, plugin_bias=(1.0 - a_rep) / 2.0))
    return cells


def _usable_slot_rep(RR, r, slot):
    usage = r.get("usage_" + slot) or {}
    if RR._is_refusal_reason(usage.get("finish_reason")):
        return False
    if usage and (usage.get("error") or usage.get("finish_reason") is None):
        return False
    return True


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------
def compute(M, D, DX, raw: Path, jobs: int, log=print):
    dl = judge_deltas(M, D)
    res = {"dl": dl}
    log("  freeze1: paired ratios")
    res["ratios"] = paired_ratios(M, D, dl)
    log("  freeze1: wild-cluster bootstrap and leave-one-vendor-out")
    res["wild"] = wild_and_loo(M, D, dl)
    log("  freeze1: parser sensitivity")
    res["parser"] = parser_sensitivity(M, D, raw, jobs, dl)
    log("  freeze1: annotators and instability")
    rat, flip = load_ratings(M, raw)
    res["alpha"] = alpha_table(M, rat)
    res["instab"] = instability(M, flip)
    log("  freeze1: release dates")
    res["release"] = release_vs_delta(M, D, dl)
    log("  freeze1: finite-call check")
    res["feng"] = feng_check(M, raw)
    return res


# ---------------------------------------------------------------------------
# outputs: macros, tables, figure CSVs
# ---------------------------------------------------------------------------
CC = {"coherence": "Coh", "factuality": "Fact", "preference": "Pref",
      "relevance_bal": "RelBal", "relevance_orig": "RelOrig"}
LABEL = {"coherence": "coherence", "factuality": "factuality", "preference": "preference",
         "relevance_bal": "relevance, position-balanced", "relevance_orig": "relevance, original order"}
POL = {"primary": "Prim", "answerline": "Ans", "drop": "Drop"}
POL_LABEL = {"primary": "primary parser", "answerline": "answer-line parser",
             "drop": "drop unparseable"}


def _g(x, places=3):
    return None if x is None else round(float(x), places)


def build_outputs(RA, M, D, res, rdr_summary):
    """-> (tables {name: tex}, csvs {name: text}, macro callbacks list)."""
    tables, csvs, macs = {}, {}, []
    num, p_, int_, add = RA.cell_num, RA.cell_p, RA.tex_int, None

    def mnum(name, x, places=3): macs.append(("num", name, x, places))
    def mp(name, x): macs.append(("p", name, x))
    def mint(name, x): macs.append(("int", name, x))
    def mtxt(name, x): macs.append(("add", name, x))
    def myes(name, x): macs.append(("holm", name, x))

    # ---- 1 paired ratios ----------------------------------------------
    R = res["ratios"]
    mint("PairNJudges", R["n"])
    mint("PairNVendors", len(R["vendors"]))
    for t in CONTRASTS:
        mnum(f"PairMean{CC[t]}", R["means"][t])
    body, rows = [], []
    for k, v in R["ratios"].items():
        a, b = CC[v["num"]], CC[v["den"]]
        mnum(f"PairRatio{a}{b}", v["ratio_of_means"], 2)
        mnum(f"PairRatio{a}{b}Lo", v["ci_lo"], 2)
        mnum(f"PairRatio{a}{b}Hi", v["ci_hi"], 2)
        mnum(f"PairRatio{a}{b}Unpaired", v["unpaired_ratio"], 2)
        mnum(f"PairRatio{a}{b}Median", v["median_judge_ratio"], 2)
        mint(f"PairRatio{a}{b}NLarger", v["n_judges_num_larger"])
        body.append(" & ".join([f"{LABEL[v['num']]} / {LABEL[v['den']]}",
                                num(v["ratio_of_means"], 2), RA.cell_ci(v["ci_lo"], v["ci_hi"], 2),
                                num(v["median_judge_ratio"], 2), num(v["unpaired_ratio"], 2),
                                f"{v['n_judges_num_larger']}/{R['n']}"]))
        rows.append([v["num"], v["den"], R["n"], v["ratio_of_means"], v["ci_lo"], v["ci_hi"],
                     v["median_judge_ratio"], v["unpaired_ratio"], v["n_unpaired_num"],
                     v["n_unpaired_den"], v["n_judges_num_larger"]])
    tables["paired_ratios.tex"] = RA._table(
        "paired_ratios", "lrcrrr",
        "Ratio of task costs & Ratio of means & 95\\% vendor CI & Median per judge & "
        "Unpaired ratio & Numerator larger",
        body,
        f"Cross-task ratios of the mean $\\Delta\\mathrm{{JSS}}$ over the {R['n']} judges "
        "whose cells are readable on all four tasks (paired). The interval resamples "
        "vendors with replacement. The unpaired ratio uses every readable cell of each "
        "task and is shown for comparison only. The last column counts judges whose "
        "numerator task costs more in magnitude than the denominator task.")
    csvs["figures/fig_paired_ratios.csv"] = _csv(
        RA, ["numerator", "denominator", "n_judges", "ratio_of_means", "ci_lo", "ci_hi",
             "median_judge_ratio", "unpaired_ratio", "n_unpaired_num", "n_unpaired_den",
             "n_num_larger"], rows)
    csvs["figures/fig_paired_judges.csv"] = _csv(
        RA, ["judge", "vendor"] + list(CONTRASTS),
        [[j, M.CV.vendor(j)] + [res["dl"][t][j] for t in CONTRASTS] for j in R["judges"]])

    # ---- 2 refusal-discordance ------------------------------------------
    rdr_rows, body = [], []
    max_rdr = (0.0, None, None)
    n_nonzero = n_cells = n_arms = 0
    for j in sorted(rdr_summary):
        cells = []
        for t in TASKS:
            c = rdr_summary[j].get(t) or {}
            r, rr = c.get("refusal_discordance_rate"), c.get("refusal_rate")
            ci = c.get("refusal_discordance_ci95")
            cr = c.get("consistent_refusal_rate")
            rdr_rows.append([j, M.CV.vendor(j), t, r, ci[0] if ci else None, ci[1] if ci else None,
                             cr, rr, c.get("n_refusals"), c.get("n_metered_arms")])
            if r is None:
                cells.append("---")
                continue
            n_cells += 1
            n_arms += c.get("n_metered_arms") or 0
            if r > 0:
                n_nonzero += 1
            if r > max_rdr[0]:
                max_rdr = (r, j, t)
            cells.append(num(r, 3))
        body.append(" & ".join([RA.esc(j)] + cells))
    mint("RdrNCellsMetered", n_cells)
    mint("RdrNCellsNonzero", n_nonzero)
    mint("RdrNArmCalls", n_arms)
    mnum("RdrMax", max_rdr[0])
    mtxt("RdrMaxJudge", RA.esc(max_rdr[1] or "---"))
    mtxt("RdrMaxTask", max_rdr[2] or "---")
    tables["rdr_by_judge.tex"] = RA._table(
        "rdr_by_judge", "lrrrr", "Judge & coherence & factuality & preference & relevance",
        body,
        "Refusal-discordance rate per judge and task: the share of prompt pairs in "
        "which exactly one of the two templates drew a provider-reported refusal and "
        "the other did not. A dash marks a cell without call metadata. Zero means no "
        "such pair occurred, not that the judge never refuses.")
    csvs["figures/fig_rdr.csv"] = _csv(
        RA, ["judge", "vendor", "task", "rdr", "rdr_ci_lo", "rdr_ci_hi",
             "consistent_refusal_rate", "refusal_rate", "n_refusals", "n_metered_arms"], rdr_rows)

    # ---- 5 wild bootstrap and LOVO ----------------------------------------
    W = res["wild"]
    body, rows = [], []
    for c in CONTRASTS:
        v = W["contrasts"][c]
        fam = "orig" if c == "relevance_orig" else "bal"
        hw = v[f"holm_sesoi_wild_{fam}"]
        ht = v[f"holm_sesoi_t_{fam}"]
        hnw = v[f"holm_null_wild_{fam}"]
        loo = [W["loo"][g][c] for g in sorted(W["loo"])]
        n_loo_retain = sum(1 for g in W["loo"].values() if c in g and g[c].get("holm_sesoi")
                           and not g[c]["holm_sesoi"][1]) if c != "relevance_orig" else None
        worst = max(loo, key=lambda x: (x["p_sesoi"] if x["p_sesoi"] is not None else 0))
        k = CC[c]
        mint(f"Wild{k}NVendors", v["G"])
        mnum(f"Wild{k}Mean", v["mean"])
        mp(f"Wild{k}PNullWild", v["p_null_wild"])
        mp(f"Wild{k}PNullT", v["p_null"])
        mp(f"Wild{k}PSesoiWild", v["p_sesoi_wild"])
        mp(f"Wild{k}PSesoiT", v["p_sesoi"])
        myes(f"Wild{k}HolmSesoiWild", hw[1])
        myes(f"Wild{k}HolmSesoiT", ht[1])
        myes(f"Wild{k}HolmNullWild", hnw[1])
        mnum(f"Loo{k}MeanMin", min(x["mean"] for x in loo))
        mnum(f"Loo{k}MeanMax", max(x["mean"] for x in loo))
        mp(f"Loo{k}PSesoiMax", worst["p_sesoi"])
        if n_loo_retain is not None:
            mint(f"Loo{k}NRetainSesoi", n_loo_retain)
        mint(f"Loo{k}NScenarios", len(loo))
        body.append(" & ".join([LABEL[c], str(v["n"]), str(v["G"]), num(v["mean"], 3, True),
                                p_(v["p_null"]), p_(v["p_null_wild"]), p_(v["p_sesoi"]),
                                p_(v["p_sesoi_wild"]), RA.tex_holm(hw[1]),
                                num(min(x["mean"] for x in loo), 3, True) + " to "
                                + num(max(x["mean"] for x in loo), 3, True),
                                p_(worst["p_sesoi"])]))
        rows.append([c, v["n"], v["G"], v["mean"], v["se"], v["p_null"], v["p_null_wild"],
                     v["p_sesoi"], v["p_sesoi_wild"], hw[0], hw[1], min(x["mean"] for x in loo),
                     max(x["mean"] for x in loo), worst["p_sesoi"]])
    tables["wild_loo.tex"] = RA._table(
        "wild_loo", "lrrrrrrrlrr",
        "Contrast & Judges & Vendors & Mean & $p$ null ($t$) & $p$ null (wild) & "
        "$p$ SESOI ($t$) & $p$ SESOI (wild) & Holm (wild) & Mean without one vendor & "
        "Largest $p$ SESOI without one vendor",
        body,
("Vendor-clustered inference for the confirmatory contrasts. ($t$) is the CR1 "
         "$t$ test on $G-1$ degrees of freedom used in the main analysis. (wild) is the "
         f"null-imposed wild cluster bootstrap-$t$ with Webb six-point weights and "
         f"{WILD_B + 1} draws, one weight per vendor. The SESOI test is one-sided "
         "against $-0.02$. Holm is over the four contrasts that use the position-balanced "
         "relevance reading. The last two columns drop one vendor at a time."))
    csvs["figures/fig_wild_loo.csv"] = _csv(
        RA, ["contrast", "n_judges", "n_vendors", "mean", "se_cr1", "p_null_t", "p_null_wild",
             "p_sesoi_t", "p_sesoi_wild", "holm_adj_sesoi_wild", "holm_reject_sesoi_wild",
             "loo_mean_min", "loo_mean_max", "loo_p_sesoi_max"], rows)
    rows = []
    for g in sorted(W["loo"]):
        for c in CONTRASTS:
            v = W["loo"][g][c]
            hs = v.get("holm_sesoi")
            rows.append([g, c, v["n"], v["n_dropped"], v["mean"], v["se"], v["p_null"],
                         v["p_sesoi"], hs[0] if hs else None, hs[1] if hs else None])
    csvs["figures/fig_loo_detail.csv"] = _csv(
        RA, ["vendor_left_out", "contrast", "n_judges", "n_judges_dropped", "mean", "se_cr1",
             "p_null", "p_sesoi", "holm_adj_sesoi", "holm_reject_sesoi"], rows)

    # ---- 6 parser sensitivity ----------------------------------------------
    P = res["parser"]
    cells = P["cells"]
    tot = lambda k: sum(r[k] for r in cells.values())  # noqa: E731
    mint("ParserNOutputs", tot("n_outputs"))
    mint("ParserNUnclearPrim", tot("n_unclear_primary"))
    mint("ParserNUnclearAns", tot("n_unclear_answerline"))
    mint("ParserNResolved", tot("n_unclear_primary") - tot("n_unclear_answerline"))
    mint("ParserNChanged", tot("n_changed"))
    mint("ParserArmUnclearPrim", tot("arm_unclear_primary"))
    mint("ParserArmResolved", tot("arm_resolved"))
    mint("ParserArmResolvedSonnet", sum(r["arm_resolved"] for (j, _t), r in cells.items()
                                        if j == "claude-sonnet"))
    body, rows = [], []
    for c in CONTRASTS:
        for pol, kind in (("primary", "tests"), ("answerline", "tests"), ("answerline", "fixed"),
                          ("drop", "tests"), ("drop", "fixed")):
            t = P["pools"][pol][kind].get(c) if kind in P["pools"][pol] else None
            if not t:
                continue
            tag = POL[pol] + ("Fixed" if kind == "fixed" else "")
            label = POL_LABEL[pol] + (" (primary judge set)" if kind == "fixed" else "")
            k = f"Parser{tag}{CC[c]}"
            mint(k + "N", t["n"])
            mnum(k + "Mean", t["mean"])
            mp(k + "PSesoi", t["p_sesoi"])
            hs = t.get("holm_sesoi")
            if hs:
                myes(k + "HolmSesoi", hs[1])
            body.append(" & ".join([LABEL[c], label, str(t["n"]), num(t["mean"], 3, True),
                                    num(t["se"], 4), p_(t["p_sesoi"]),
                                    RA.tex_holm(hs[1]) if hs else "---"]))
            rows.append([c, pol + ("_fixed_set" if kind == "fixed" else ""), t["n"], t["G"], t["mean"], t["se"], t["p_null"], t["p_sesoi"],
                         hs[0] if hs else None, hs[1] if hs else None])
    tables["parser_sensitivity.tex"] = RA._table(
        "parser_sensitivity", "llrrrrl", "Task & Parser policy & Judges & Mean & SE (vendor) & "
        "$p$ SESOI & Holm",
        body,
        "Pooled paraphrase cost under three ways of reading each model output. Primary is "
        "the parser the sweep used. Answer-line first accepts a bare label or "
        "``Answer: label'' on the first line, then falls back to the primary parser. "
        "Drop unparseable removes pairs with an unparseable answer instead of scoring "
        "them as disagreement. Judges are the cells readable under each policy, or the judges readable under the primary parser where marked. The "
        "test is the vendor-clustered one-sided SESOI test, Holm over the four "
        "position-balanced contrasts.")
    csvs["figures/fig_parser_pooled.csv"] = _csv(
        RA, ["contrast", "policy", "n_judges", "n_vendors", "mean", "se_cr1", "p_null", "p_sesoi",
             "holm_adj_sesoi", "holm_reject_sesoi"], rows)
    rows = []
    for (j, t), r in sorted(cells.items()):
        def dd(pol):
            p = r[pol]
            if not p:
                return (None, None, None, None)
            q = p["balanced"] if t == "relevance" else p
            if not q:
                return (None, None, None, None)
            return (q.get("delta"), q.get("ci_lower"), q.get("ci_upper"), q.get("jss_rep"))
        row = [j, M.CV.vendor(j), t, r["n_outputs"], r["n_unclear_primary"],
               r["n_unclear_answerline"], r["n_changed"], r["unparseable_rate_primary"],
               r["unparseable_rate_answerline"]]
        for pol in ("primary", "answerline", "drop"):
            row += list(dd(pol))
        rows.append(row)
    csvs["figures/fig_parser_cells.csv"] = _csv(
        RA, ["judge", "vendor", "task", "n_outputs", "n_unclear_primary", "n_unclear_answerline",
             "n_reparsed_differently", "unparseable_rate_primary", "unparseable_rate_answerline",
             "delta_primary", "ci_lo_primary", "ci_hi_primary", "ceiling_primary",
             "delta_answerline", "ci_lo_answerline", "ci_hi_answerline", "ceiling_answerline",
             "delta_drop", "ci_lo_drop", "ci_hi_drop", "ceiling_drop"], rows)
    # cells whose unparseable rate is material
    mat = sorted(((r["unparseable_rate_primary"] or 0, j, t, r) for (j, t), r in cells.items()),
                 reverse=True)
    body = [" & ".join([RA.esc(j), t, num(r["unparseable_rate_primary"], 3),
                        num(r["unparseable_rate_answerline"], 3), str(r["n_changed"])])
            for rate, j, t, r in mat if rate >= 0.05]
    mint("ParserNCellsOverFive", len(body))
    tables["parser_unparseable.tex"] = RA._table(
        "parser_unparseable", "llrrr",
        "Judge & Task & Unparseable (primary) & Unparseable (answer-line) & Outputs re-read",
        body,
        "Cells where at least 5\\% of completed, non-refused outputs were unparseable under "
        "the primary parser, with the rate after the answer-line parser. All other cells "
        "are in the figure data file.")

    # ---- 7 annotators ---------------------------------------------------------
    body, rows = [], []
    for a in res["alpha"]:
        code = CODE[a["task"]] + ("Swap" if a["order"] == "swapped" else "")
        mnum(f"Alpha{code}{a['arm']}", a["alpha"])
        mnum(f"Alpha{code}{a['arm']}Lo", a["ci_lo"])
        mnum(f"Alpha{code}{a['arm']}Hi", a["ci_hi"])
        mint(f"Alpha{code}{a['arm']}NJudges", a["n_judges"])
        body.append(" & ".join([a["task"] + (", swapped order" if a["order"] == "swapped" else ""),
                                a["arm"], a["metric"], str(a["n_judges"]), str(a["n_items"]),
                                num(a["alpha"], 3), RA.cell_ci(a["ci_lo"], a["ci_hi"])]))
        rows.append([a["task"], a["order"], a["arm"], a["metric"], a["n_judges"], a["n_items"],
                     a["n_ratings"], a["alpha"], a["ci_lo"], a["ci_hi"]])
    tables["alpha_annotators.tex"] = RA._table(
        "alpha_annotators", "llllrrr",
        "Task & Template & Level & Judges & Items & Krippendorff $\\alpha$ & 95\\% CI",
        body,
        "Agreement among the judges treated as annotators: one rating per judge and item "
        "under each template, unparseable and refused answers missing. Coherence is "
        "ordinal, the other tasks nominal. Intervals resample items.")
    csvs["figures/fig_alpha.csv"] = _csv(
        RA, ["task", "order", "template", "level", "n_judges", "n_items", "n_ratings",
             "alpha", "ci_lo", "ci_hi"], rows)
    I = res["instab"]
    body, rows, prow = [], [], []
    for t in TASKS:
        v = I[t]
        k = CODE[t]
        mnum(f"Instab{k}MeanRho", v["mean_rho"])
        mnum(f"Instab{k}Cross", v["mean_rho_cross"])
        mnum(f"Instab{k}CrossLo", v["ci_lo"])
        mnum(f"Instab{k}CrossHi", v["ci_hi"])
        mnum(f"Instab{k}Within", v["mean_rho_within"])
        mnum(f"Instab{k}Vif", v["vif"], 2)
        mint(f"Instab{k}NJudges", v["n_judges"])
        mint(f"Instab{k}NPairs", v["n_pairs"])
        mnum(f"Instab{k}Positive", v["share_positive"], 2)
        body.append(" & ".join([t, str(v["n_judges"]), str(v["n_pairs"]), num(v["mean_rho"], 3),
                                num(v["mean_rho_cross"], 3), RA.cell_ci(v["ci_lo"], v["ci_hi"]),
                                num(v["mean_rho_within"], 3), num(v["vif"], 2)]))
        rows.append([t, v["n_judges"], v["n_pairs"], v["mean_rho"], v["median_rho"],
                     v["mean_rho_cross"], v["ci_lo"], v["ci_hi"], v["mean_rho_within"],
                     v["share_positive"], v["vif"], v["flip_rate_mean"]])
        js = v["judges"]
        for a in range(len(js)):
            for b in range(a + 1, len(js)):
                prow.append([t, js[a], js[b], v["vendors"][a], v["vendors"][b], v["rho"][a][b]])
    tables["instability.tex"] = RA._table(
        "instability", "lrrrrcrr",
        "Task & Judges & Pairs & Mean $\\rho$ & Cross-vendor $\\rho$ & 95\\% vendor CI & "
        "Same-vendor $\\rho$ & Variance ratio",
        body,
        "Do the same items flip for every judge? $\\rho$ is the Spearman correlation, over "
        "items, of two judges' per-item flip indicator (label under template A differs from "
        "label under template B; for the two pairwise tasks averaged over both candidate "
        "orders), averaged over judge pairs. The interval resamples vendors and uses "
        "cross-vendor pairs only. The variance ratio is the variance of the number of "
        "judges that flip an item divided by its value if judges flipped independently.")
    csvs["figures/fig_instability.csv"] = _csv(
        RA, ["task", "n_judges", "n_pairs", "mean_rho", "median_rho", "mean_rho_cross_vendor",
             "cross_ci_lo", "cross_ci_hi", "mean_rho_same_vendor", "share_pairs_positive",
             "variance_ratio", "mean_flip_rate"], rows)
    csvs["figures/fig_instability_pairs.csv"] = _csv(
        RA, ["task", "judge_1", "judge_2", "vendor_1", "vendor_2", "spearman"], prow)

    # ---- 8 release date -------------------------------------------------------
    Rl = res["release"]
    if Rl:
        rows, body = [], []
        ndays = {r["judge"]: r for r in Rl["rows"]}
        for r in Rl["rows"]:
            dv = {t: res["dl"][t].get(r["judge"]) for t in
                  ("coherence", "factuality", "preference", "relevance_bal")}
            rows.append([r["judge"], r["vendor"], r["release_date"], r["date_precision"],
                         r.get("vendor_verified"), r["source_url"]] + list(dv.values()))
        csvs["figures/fig_release_delta.csv"] = _csv(
            RA, ["judge", "vendor", "release_date", "date_precision", "vendor_verified",
                 "source_url", "delta_coherence", "delta_factuality", "delta_preference",
                 "delta_relevance_position_balanced"], rows)
        sc = {"mean_over_tasks": "Mean", "coherence": "Coh", "factuality": "Fact",
              "preference": "Pref", "relevance_bal": "RelBal"}
        sub = {"all": "All", "day_precision": "Day", "vendor_verified": "Vend"}
        for key, v in Rl["tests"].items():
            k = f"Release{sc[v['series']]}{sub[v['subset']]}"
            mint(k + "N", v["n"])
            mnum(k + "Rho", v["rho"], 2)
            mnum(k + "RhoLo", v["rho_ci"][0], 2)
            mnum(k + "RhoHi", v["rho_ci"][1], 2)
            mnum(k + "Slope", v["slope_per_year"], 3)
            mnum(k + "SlopeLo", v["slope_ci"][0], 3)
            mnum(k + "SlopeHi", v["slope_ci"][1], 3)
            body.append(" & ".join([v["series"].replace("_", " "), v["subset"].replace("_", " "),
                                    str(v["n"]), num(v["rho"], 2),
                                    RA.cell_ci(v["rho_ci"][0], v["rho_ci"][1], 2),
                                    num(v["slope_per_year"], 3, True),
                                    RA.cell_ci(v["slope_ci"][0], v["slope_ci"][1], 3)]))
        tables["release_vs_delta.tex"] = RA._table(
            "release_vs_delta", "llrrcrc",
            "Series & Judges used & $n$ & Spearman $\\rho$ & 95\\% vendor CI & Slope per year & "
            "95\\% vendor CI",
            body,
            "Release date of the checkpoint against its readable $\\Delta\\mathrm{JSS}$. "
            "Month-only dates are placed at the 15th. ``day precision'' drops them; "
            "``vendor verified'' keeps judges whose date was read from the vendor's own "
            "page. Intervals resample vendors.")
        body = []
        for r in sorted(Rl["rows"], key=lambda r: (r["release_date"], r["judge"])):
            body.append(" & ".join([RA.esc(r["judge"]), RA.esc(r["vendor"]), r["release_date"],
                                    r["date_precision"], r.get("vendor_verified", "")]))
        tables["release_dates.tex"] = RA._table(
            "release_dates", "lllll", "Judge & Vendor & Release date & Precision & Vendor page",
            body,
            "Release date of each Wave A checkpoint, with the source URL in the data file "
            "(data/judge\\_release\\_dates.csv). ``Vendor page'' is yes where the date was read "
            "from the vendor's own page and no where only a third-party report was found.")

    # ---- 9 finite-call check -----------------------------------------------------
    F = res["feng"]
    if F:
        diffs = np.array([c["diff"] for c in F])
        ratio = np.array([c["se_corrected"] / c["se_ours"] for c in F if c["se_ours"] > 0])
        pb = np.array([c["plugin_bias"] for c in F])
        mint("FengNCells", len(F))
        mnum("FengMeanDiff", diffs.mean(), 4)
        mnum("FengMeanAbsDiff", np.abs(diffs).mean(), 4)
        mnum("FengMaxAbsDiff", np.abs(diffs).max(), 4)
        mnum("FengSdDiff", diffs.std(ddof=1), 4)
        mnum("FengSeRatioMedian", float(np.median(ratio)), 3)
        mnum("FengSeRatioMax", float(ratio.max()), 3)
        mnum("FengPluginBiasMean", pb.mean(), 4)
        mnum("FengPluginBiasMax", pb.max(), 4)
        mnum("FengDeltaOursMean", float(np.mean([c["delta_ours"] for c in F])), 4)
        mnum("FengDeltaCorrMean", float(np.mean([c["delta_corrected"] for c in F])), 4)
        body = []
        for t in TASKS:
            cs = [c for c in F if c["task"] == t]
            if not cs:
                continue
            body.append(" & ".join([t, str(len(cs)),
                                    num(np.mean([c["delta_ours"] for c in cs]), 4, True),
                                    num(np.mean([c["delta_corrected"] for c in cs]), 4, True),
                                    num(np.mean([c["diff"] for c in cs]), 4, True),
                                    num(np.mean([abs(c["diff"]) for c in cs]), 4),
                                    num(np.median([c["se_corrected"] / c["se_ours"] for c in cs
                                                   if c["se_ours"] > 0]), 3),
                                    num(np.mean([c["plugin_bias"] for c in cs]), 4)]))
        tables["feng_check.tex"] = RA._table(
            "feng_check", "lrrrrrrr",
            "Task & Cells & $\\Delta$ ours & $\\Delta$ corrected & Mean difference & "
            "Mean $|$difference$|$ & SE ratio (median) & Plug-in bias",
            body,
            "Check of the repeat-adjusted estimate against the corrected estimator of "
            "Feng et al.\\ on rows where all four calls were usable. Ours pairs one call "
            "per template; the corrected estimator averages all four cross-template pairs "
            "of distinct calls. Plug-in bias is $(1-\\mathrm{JSS}_{\\mathrm{rep}})/2$, the "
            "upward bias a plug-in self-agreement would carry at two calls per cell.")
        csvs["figures/fig_feng_cells.csv"] = _csv(
            RA, ["judge", "task", "n_rows", "delta_ours", "delta_corrected", "difference",
                 "se_ours", "se_corrected", "jss_rep", "plugin_bias"],
            [[c["judge"], c["task"], c["n"], c["delta_ours"], c["delta_corrected"], c["diff"],
              c["se_ours"], c["se_corrected"], c["a_rep"], c["plugin_bias"]] for c in F])

    # ---- swap consistency joined to DeltaJSS (Fig. 10 data) ----------------------
    rpb = D["relevance_position_balanced"]["cells"]
    rows = []
    for task, cs in sorted(D["swap_consistency"].items()):
        for j, c in sorted(cs.items()):
            if task == "relevance":
                b = ((rpb.get(j) or {}).get("disagree") or {}).get("balanced") or {}
                dv = b.get("delta")
            else:
                dv = (D["multiplicity"]["cells"].get(f"{j}|{task}") or {}).get("delta")
            rows.append([j, M.CV.vendor(j), task, c["content_following"], c["position_following"],
                         c["jss_both_orders"], c["n_pairs"], dv])
    csvs["figures/fig_swap_vs_delta.csv"] = _csv(
        RA, ["judge", "vendor", "task", "content_following", "position_following",
             "jss_both_orders", "n_pairs", "delta"], rows)
    return tables, csvs, macs


def apply_macros(m, macs):
    for kind, name, *rest in macs:
        if kind == "num":
            m.num(name, rest[0], rest[1])
        elif kind == "p":
            m.p(name, rest[0])
        elif kind == "int":
            m.int(name, rest[0])
        elif kind == "holm":
            m.holm(name, rest[0])
        else:
            m.add(name, str(rest[0]))
