"""Reviewer-gap analyses on Wave A data (NeurIPS coverage rows P2c and P3d).

No model call; nothing under data/ is written. Called from regen_all.build after
freeze1, so `python scripts/regenerate_results.py --all` regenerates every number
here, and `--check` compares them. Every resampling is seeded.

P3d  ranking stability of the judges under the paraphrase. For each task the
     judges are ranked by accuracy against the gold label under template A and
     under template B, on the rows where both calls are usable (both presentation
     orders for the pairwise tasks, so the accuracy is position-balanced). Repeat
     calls exist on original-order rows only, so the noise floor (each template
     against its own repeat) is computed on original-order rows where all four
     calls are usable, next to the template comparison on the same rows. Each
     judge's absolute rank change is related to its DeltaJSS, which expresses the
     0.02 threshold in rank positions.

P2c  coherence against item ambiguity. Ambiguity of a coherence item is the
     spread of SummEval's three expert coherence ratings for that summary (five
     crowd ratings as a secondary), read from data/summeval_coherence_spread.csv
     (built once by scripts/build_summeval_spread.py from SummEval's official
     model_annotations.aligned.jsonl; source URL and sha256 in the provenance JSON
     beside it). Per item: the share of readable judges whose score differs between
     the paired templates, the mean absolute score change, and the same flip share
     between each template and its repeat. These are related to the spread
     (Spearman, item bootstrap), and the coherence SESOI test is recomputed on the
     least- and most-ambiguous halves of the items.
"""
from __future__ import annotations

import contextlib
import io
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict

import numpy as np

TASKS = ("coherence", "factuality", "preference", "relevance")
CODE = {"coherence": "Coh", "factuality": "Fact", "preference": "Pref", "relevance": "Rel"}
# DeltaJSS contrast used for each task's judge-level relation (relevance: the
# position-balanced reading, the one the paper cites)
DELTA_KEY = {"coherence": "coherence", "factuality": "factuality",
             "preference": "preference", "relevance": "relevance_bal"}
SLOTS = ("a", "b", "a_repeat", "b_repeat")
UNCLEAR = "UNCLEAR"
SESOI = 0.02
MIN_SHARE = 0.5          # a judge enters a task's ranking with >= half its rows usable
BOOT_B = 2000
SEED = 20261217
POINTWISE_LABEL = {"accurate": "YES", "inaccurate": "NO"}


# ---------------------------------------------------------------------------
# pure statistics (tested against independent recomputation)
# ---------------------------------------------------------------------------
def avg_ranks(x):
    """Average ranks, 1 = smallest, ties share the mean rank."""
    x = np.asarray(x, dtype=float)
    _, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
    csum = np.cumsum(cnt)
    return (csum - (cnt - 1) / 2.0)[inv]


def rank_desc(x):
    """Rank 1 = highest value (most accurate judge); ties share the mean rank."""
    return avg_ranks(-np.asarray(x, dtype=float))


def kendall_tau_b(x, y):
    """Kendall tau-b, and the counts of concordant and discordant pairs.

    A discordant pair is a rank swap: two judges strictly ordered one way under x
    and strictly the other way under y. Pairs tied on either side are neither."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    n = len(x)
    iu = np.triu_indices(n, 1)
    dx = np.sign(x[:, None] - x[None, :])[iu]
    dy = np.sign(y[:, None] - y[None, :])[iu]
    s = dx * dy
    conc, disc = int((s > 0).sum()), int((s < 0).sum())
    n0 = len(dx)
    n1, n2 = int((dx == 0).sum()), int((dy == 0).sum())
    den = np.sqrt((n0 - n1) * (n0 - n2))
    tau = float((conc - disc) / den) if den > 0 else float("nan")
    return tau, conc, disc


def spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3:
        return float("nan")
    rx, ry = avg_ranks(x), avg_ranks(y)
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def ols_slope(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    vx = ((x - x.mean()) ** 2).sum()
    if len(x) < 3 or vx == 0:
        return float("nan")
    return float(((x - x.mean()) * (y - y.mean())).sum() / vx)


def compare_rankings(acc_x, acc_y):
    """Two accuracy vectors over the same judges -> rank comparison summary."""
    rx, ry = rank_desc(acc_x), rank_desc(acc_y)
    tau, conc, disc = kendall_tau_b(acc_x, acc_y)
    change = ry - rx                      # positive = moved down the ranking
    k = int(np.argmax(np.abs(change)))
    return dict(n=len(rx), tau=tau, concordant=conc, swaps=disc,
                n_pairs=len(rx) * (len(rx) - 1) // 2,
                max_abs_change=float(np.abs(change).max()), argmax=k,
                mean_abs_change=float(np.abs(change).mean()),
                rank_x=rx, rank_y=ry, change=change)


def _pct(a, lo=2.5, hi=97.5):
    a = np.asarray([v for v in a if v == v])
    if len(a) == 0:
        return None, None
    return float(np.percentile(a, lo)), float(np.percentile(a, hi))


def _vendor_resample(groups, rng):
    vs = sorted(set(groups))
    by = defaultdict(list)
    for i, g in enumerate(groups):
        by[g].append(i)
    pick = rng.integers(0, len(vs), size=len(vs))
    return [i for p in pick for i in by[vs[p]]]


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------
def _usable(RR, r, slot):
    """A slot counts when the call completed, was not refused, and parsed."""
    if r.get(f"decision_{slot}") in (None, UNCLEAR):
        return False
    return not (RR._arm_refused(r, slot) or RR._arm_transport_failed(r, slot))


def is_correct(r, slot):
    d = r.get(f"decision_{slot}")
    gp = r.get("ground_truth_position")
    if gp in ("A", "B"):                  # pairwise: position-aware, both orders
        return d == gp
    lab = str(r.get("ground_truth_label"))
    return str(d) == POINTWISE_LABEL.get(lab, lab)


def load_correctness(M, raw: Path):
    """-> {task: {judge: {(item, order): [cA, cB, cA', cB'] with None where the
    slot is unusable}}}. Repeats exist on original-order rows only."""
    RR = M.RR
    out = {t: {} for t in TASKS}
    for f in sorted(raw.glob("*_*.jsonl")):
        judge, task = f.stem.rsplit("_", 1)
        if task not in out:
            continue
        with contextlib.redirect_stdout(io.StringIO()):
            recs = RR._records(f, "matched")
        rows = {}
        for r in recs:
            key = (r["item_id"], r.get("ab_order") or "original")
            if key in rows:
                raise ValueError(f"duplicate canonical row {key} in {f.name}")
            rows[key] = [int(is_correct(r, s)) if _usable(RR, r, s) else None for s in SLOTS]
        out[task][judge] = rows
    return out


def correctness_matrix(cor_task: Dict[str, dict]):
    """-> judges, keys, X [4 slots, judges, rows] (NaN = unusable), primary mask
    (A and B usable, both orders) and matched mask (original order, all four usable).

    A judge enters when it has at least MIN_SHARE of its rows on both supports."""
    keys = sorted({k for d in cor_task.values() for k in d})
    col = {k: i for i, k in enumerate(keys)}
    orig = np.array([k[1] == "original" for k in keys])
    allj = sorted(cor_task)
    X = np.full((4, len(allj), len(keys)), np.nan)
    for a, j in enumerate(allj):
        for k, v in cor_task[j].items():
            X[:, a, col[k]] = [np.nan if c is None else c for c in v]
    ok = ~np.isnan(X)
    prim = ok[0] & ok[1]
    match = ok.all(axis=0) & orig[None, :]
    n_all = np.array([len(cor_task[j]) for j in allj])
    n_orig = np.array([sum(1 for k in cor_task[j] if k[1] == "original") for j in allj])
    keep = (prim.sum(1) >= MIN_SHARE * n_all) & (match.sum(1) >= MIN_SHARE * n_orig)
    judges = [j for j, k in zip(allj, keep) if k]
    excluded = [j for j, k in zip(allj, keep) if not k]
    return judges, excluded, keys, X[:, keep], prim[keep], match[keep]


# ---------------------------------------------------------------------------
# P3d analysis
# ---------------------------------------------------------------------------
def masked_acc(X, mask):
    """Accuracy per slot and judge over the rows in mask -> [4, judges]."""
    Z = np.where(mask[None], np.nan_to_num(X), 0.0)
    return Z.sum(axis=2) / mask.sum(axis=1)[None, :]


def _taus(X, prim, match):
    P, Q = masked_acc(X, prim), masked_acc(X, match)
    t_ab = kendall_tau_b(P[0], P[1])[0]
    t_abm = kendall_tau_b(Q[0], Q[1])[0]
    t_rep = (kendall_tau_b(Q[0], Q[2])[0] + kendall_tau_b(Q[1], Q[3])[0]) / 2
    return t_ab, t_abm, t_rep


def rank_stability(M, raw: Path, dl: Dict[str, Dict[str, float]], log=print):
    CV = M.CV
    cor = load_correctness(M, raw)
    rng = np.random.default_rng(SEED)
    res = {"tasks": {}}
    pooled_x, pooled_y, pooled_g, pooled_t = [], [], [], []
    for task in TASKS:
        judges, excluded, keys, X, prim, match = correctness_matrix(cor[task])
        P, Q = masked_acc(X, prim), masked_acc(X, match)
        ab = compare_rankings(P[0], P[1])          # primary: both orders
        abm = compare_rankings(Q[0], Q[1])         # matched support for the floor
        aa = compare_rankings(Q[0], Q[2])
        bb = compare_rankings(Q[1], Q[3])
        rep_tau = (aa["tau"] + bb["tau"]) / 2
        # item bootstrap: rows (item x order) resampled, accuracies and taus recomputed
        n_cols = X.shape[2]
        bt = []
        for _ in range(BOOT_B):
            idx = rng.integers(0, n_cols, size=n_cols)
            pm, mm = prim[:, idx], match[:, idx]
            if (pm.sum(1) == 0).any() or (mm.sum(1) == 0).any():
                continue
            bt.append(_taus(X[:, :, idx], pm, mm))
        bt = np.array(bt)
        # judge-level relation to DeltaJSS (readable cells only)
        dmap = dl.get(DELTA_KEY[task], {})
        jd = [i for i, j in enumerate(judges) if j in dmap]
        loss = np.array([-dmap[judges[i]] for i in jd])            # positive = cost
        absch = np.abs(ab["change"][jd])
        rep_absch = (np.abs(aa["change"][jd]) + np.abs(bb["change"][jd])) / 2
        groups = [CV.vendor(judges[i]) for i in jd]
        rho, slope = spearman(loss, absch), ols_slope(loss, absch)
        b_rho, b_sl = [], []
        for _ in range(BOOT_B):
            ii = _vendor_resample(groups, rng)
            b_rho.append(spearman(loss[ii], absch[ii]))
            b_sl.append(ols_slope(loss[ii], absch[ii]))
        sl_ci = _pct(b_sl)
        res["tasks"][task] = dict(
            judges=judges, n_judges=len(judges), excluded=excluded,
            n_rows_prim={j: int(prim[a].sum()) for a, j in enumerate(judges)},
            n_rows_match={j: int(match[a].sum()) for a, j in enumerate(judges)},
            acc_prim=P, acc_match=Q, ab=ab, abm=abm, aa=aa, bb=bb, rep_tau=rep_tau,
            rep_swaps=(aa["swaps"] + bb["swaps"]) / 2,
            rep_max=(aa["max_abs_change"] + bb["max_abs_change"]) / 2,
            rep_mean_abs=(aa["mean_abs_change"] + bb["mean_abs_change"]) / 2,
            tau_ci=_pct(bt[:, 0]), abm_tau_ci=_pct(bt[:, 1]), rep_tau_ci=_pct(bt[:, 2]),
            tau_diff=rep_tau - abm["tau"], tau_diff_ci=_pct(bt[:, 2] - bt[:, 1]),
            boot_kept=len(bt),
            n_delta=len(jd), rho=rho, rho_ci=_pct(b_rho), slope=slope, slope_ci=sl_ci,
            per_sesoi=slope * SESOI,
            per_sesoi_ci=tuple(None if v is None else v * SESOI for v in sl_ci),
            mean_abs_change_delta=float(absch.mean()),
            rep_mean_abs_change_delta=float(rep_absch.mean()))
        # within-task demeaned values for the pooled (task fixed-effect) slope
        pooled_x += list(loss - loss.mean())
        pooled_y += list(absch - absch.mean())
        pooled_g += groups
        pooled_t += [task] * len(jd)
        log(f"  gap: {task} tau A/B {ab['tau']:.3f} (matched {abm['tau']:.3f}), "
            f"repeat {rep_tau:.3f}, swaps {ab['swaps']}, max change {ab['max_abs_change']:.1f}")
    px, py = np.array(pooled_x), np.array(pooled_y)
    pt = np.array(pooled_t)
    slope = ols_slope(px, py)
    b_sl = []
    for _ in range(BOOT_B):
        ii = _vendor_resample(pooled_g, rng)
        xs, ys, ts = px[ii].copy(), py[ii].copy(), pt[ii]
        for t in TASKS:                         # re-demean within task in the resample
            m = ts == t
            if m.any():
                xs[m] -= xs[m].mean()
                ys[m] -= ys[m].mean()
        b_sl.append(ols_slope(xs, ys))
    lo, hi = _pct(b_sl)
    res["pooled"] = dict(n=len(px), slope=slope, slope_ci=(lo, hi), per_sesoi=slope * SESOI,
                         per_sesoi_ci=(None if lo is None else lo * SESOI,
                                       None if hi is None else hi * SESOI),
                         rho=spearman(px, py))
    return res


# ---------------------------------------------------------------------------
# P2c analysis
# ---------------------------------------------------------------------------
REPO = Path(__file__).resolve().parent.parent
SPREAD_CSV = REPO / "data" / "summeval_coherence_spread.csv"
SPREAD_PROV = REPO / "data" / "summeval_coherence_spread.provenance.json"
AMBIG = (("expert_sd", "ExpSd"), ("expert_range", "ExpRange"),
         ("crowd_sd", "CrowdSd"), ("crowd_range", "CrowdRange"))
OUTCOME = (("flip", "Flip"), ("mad", "Mad"), ("rep_flip", "RepFlip"))


def load_spread(path: Path = SPREAD_CSV):
    import csv
    with open(path, encoding="utf-8") as fh:
        return {r["item_id"]: {k: float(r[k]) for k, _ in AMBIG} for r in csv.DictReader(fh)}


def item_flip_table(dec):
    """dec: {judge: {item: (dA, dB, [repeat flags])}} with dA, dB usable ->
    {item: dict(n, flip, mad, rep_flip)} averaged over judges."""
    acc = defaultdict(lambda: {"f": [], "m": [], "r": []})
    for d in dec.values():
        for it, (a, b, reps) in d.items():
            acc[it]["f"].append(float(a != b))
            acc[it]["m"].append(abs(int(a) - int(b)))
            if reps:
                acc[it]["r"].append(float(np.mean(reps)))
    return {it: dict(n=len(v["f"]), flip=float(np.mean(v["f"])), mad=float(np.mean(v["m"])),
                     rep_flip=float(np.mean(v["r"])) if v["r"] else float("nan"))
            for it, v in acc.items()}


def _cell_delta(RR, recs):
    verdict = [x for x in recs if RR._pair_class(x) == RR.PAIR_BOTH_ANSWERED]
    with contextlib.redirect_stdout(io.StringIO()):
        return RR._repeat_delta(verdict or recs, all_recs=recs).get("delta")


def coherence_ambiguity(M, raw: Path, dl, log=print):
    import freeze1 as F1
    RR, CV = M.RR, M.CV
    spread = load_spread()
    judges = sorted(dl["coherence"])                 # readable coherence cells
    recs_by, dec = {}, {}
    for j in judges:
        with contextlib.redirect_stdout(io.StringIO()):
            recs = RR._records(raw / f"{j}_coherence.jsonl", "matched")
        recs_by[j] = recs
        d = {}
        for r in recs:
            if not (_usable(RR, r, "a") and _usable(RR, r, "b")):
                continue
            reps = [float(r[f"decision_{s}"] != r[f"decision_{s}_repeat"])
                    for s in ("a", "b") if _usable(RR, r, f"{s}_repeat")]
            d[r["item_id"]] = (r["decision_a"], r["decision_b"], reps)
        dec[j] = d
    tab = item_flip_table(dec)
    missing = sorted(set(tab) - set(spread))
    if missing:
        raise ValueError(f"{len(missing)} coherence items lack a SummEval spread row")
    items = sorted(tab)
    amb = {k: np.array([spread[i][k] for i in items]) for k, _ in AMBIG}
    out = {o: np.array([tab[i][o] for i in items]) for o, _ in OUTCOME}
    rng = np.random.default_rng(SEED + 1)
    n = len(items)
    boots = [rng.integers(0, n, size=n) for _ in range(BOOT_B)]
    corr = {}
    for ak, _ in AMBIG:
        for ok, _ in OUTCOME:
            x, y = amb[ak], out[ok]
            bs = [spearman(x[i], y[i]) for i in boots]
            corr[(ak, ok)] = dict(rho=spearman(x, y), ci=_pct(bs))
    # halves by expert SD: at or below the median (least ambiguous) and above
    med = float(np.median(amb["expert_sd"]))
    low = {i for i in items if spread[i]["expert_sd"] <= med}
    halves = {"all": set(items), "low": low, "high": set(items) - low}
    verdict = {}
    for h, keep in halves.items():
        vals, groups, nj = [], [], 0
        for j in judges:
            sub = [r for r in recs_by[j] if r["item_id"] in keep]
            dlt = _cell_delta(RR, sub)
            if h == "all" and dlt is not None and abs(dlt - dl["coherence"][j]) > 1e-9:
                raise ValueError(f"{j}: coherence DeltaJSS {dlt} does not reproduce "
                                 f"the pipeline's {dl['coherence'][j]}")
            if dlt is not None:
                vals.append(dlt)
                groups.append(CV.vendor(j))
        t = F1._vendor_test(CV, vals, groups)
        flips = [tab[i]["flip"] for i in keep]
        verdict[h] = dict(n_items=len(keep), n_judges=len(vals), n_vendors=len(set(groups)),
                          mean=t["mean"], se=t["se"], p_null=t["p_null"], p_sesoi=t["p_sesoi"],
                          clears=bool(t["p_sesoi"] is not None and t["p_sesoi"] < 0.05),
                          mean_flip=float(np.mean(flips)))
    log(f"  gap: coherence rho(expert SD, flip) {corr[('expert_sd', 'flip')]['rho']:.3f}; "
        f"low-ambiguity half {verdict['low']['mean']:.3f} (p SESOI {verdict['low']['p_sesoi']:.4f})")
    prov = json.loads(SPREAD_PROV.read_text(encoding="utf-8"))
    return dict(items=items, tab=tab, spread=spread, corr=corr, median_sd=med,
                halves={h: sorted(v) for h, v in halves.items()}, verdict=verdict,
                n_judges=len(judges), prov=prov)


def compute(M, D, raw: Path, dl, log=print):
    log("  gap analyses: P3d ranking stability, P2c coherence ambiguity")
    return {"rank": rank_stability(M, raw, dl, log=log),
            "ambig": coherence_ambiguity(M, raw, dl, log=log), "dl": dl}


# ---------------------------------------------------------------------------
# outputs
# ---------------------------------------------------------------------------
def build_outputs(RA, M, res):
    """-> (tables {name: tex}, csvs {name: text}, macro callbacks list)."""
    tables, csvs, macs = {}, {}, []
    num, ci = RA.cell_num, RA.cell_ci

    def mnum(name, x, places=3): macs.append(("num", name, x, places))
    def mint(name, x): macs.append(("int", name, x))

    R = res["rank"]
    body, rows = [], []
    for task in TASKS:
        r = R["tasks"][task]
        c = "RankStab" + CODE[task]
        ab, abm = r["ab"], r["abm"]
        mint(c + "NJudges", r["n_judges"])
        mint(c + "NPairs", ab["n_pairs"])
        mnum(c + "Tau", ab["tau"])
        mnum(c + "TauLo", r["tau_ci"][0])
        mnum(c + "TauHi", r["tau_ci"][1])
        mint(c + "Swaps", ab["swaps"])
        mnum(c + "MaxChange", ab["max_abs_change"], 1)
        mnum(c + "MeanChange", ab["mean_abs_change"], 2)
        macs.append(("add", c + "MaxJudge", RA.esc(r["judges"][ab["argmax"]])))
        mnum(c + "MatchTau", abm["tau"])
        mint(c + "MatchSwaps", abm["swaps"])
        mnum(c + "RepTau", r["rep_tau"])
        mnum(c + "RepTauLo", r["rep_tau_ci"][0])
        mnum(c + "RepTauHi", r["rep_tau_ci"][1])
        mnum(c + "RepSwaps", r["rep_swaps"], 1)
        mnum(c + "RepMaxChange", r["rep_max"], 1)
        mnum(c + "RepMeanChange", r["rep_mean_abs"], 2)
        mnum(c + "TauDiff", r["tau_diff"])
        mnum(c + "TauDiffLo", r["tau_diff_ci"][0])
        mnum(c + "TauDiffHi", r["tau_diff_ci"][1])
        mint(c + "NDelta", r["n_delta"])
        mnum(c + "Rho", r["rho"], 2)
        mnum(c + "RhoLo", r["rho_ci"][0], 2)
        mnum(c + "RhoHi", r["rho_ci"][1], 2)
        mnum(c + "PerSesoi", r["per_sesoi"], 2)
        mnum(c + "PerSesoiLo", r["per_sesoi_ci"][0], 2)
        mnum(c + "PerSesoiHi", r["per_sesoi_ci"][1], 2)
        body.append(" & ".join([
            task, str(r["n_judges"]), num(ab["tau"]), ci(*r["tau_ci"]), str(ab["swaps"]),
            num(ab["max_abs_change"], 1), num(ab["mean_abs_change"], 2),
            num(abm["tau"]), num(r["rep_tau"]), num(r["tau_diff"], 3, True),
            ci(*r["tau_diff_ci"]), f"{abm['swaps']} / {num(r['rep_swaps'], 1)}",
            num(r["rho"], 2), num(r["per_sesoi"], 2), ci(*r["per_sesoi_ci"], 2)]))
        P, Q = r["acc_prim"], r["acc_match"]
        aa, bb = r["aa"], r["bb"]
        dmap = res.get("dl", {}).get(DELTA_KEY[task], {})
        for a, j in enumerate(r["judges"]):
            rows.append([task, j, M.CV.vendor(j), r["n_rows_prim"][j], r["n_rows_match"][j],
                         float(P[0, a]), float(P[1, a]), float(Q[0, a]), float(Q[1, a]),
                         float(Q[2, a]), float(Q[3, a]),
                         float(ab["rank_x"][a]), float(ab["rank_y"][a]), float(ab["change"][a]),
                         float(aa["change"][a]), float(bb["change"][a]), dmap.get(j)])
    P = R["pooled"]
    mint("RankStabPoolN", P["n"])
    mnum("RankStabPoolRho", P["rho"], 2)
    mnum("RankStabPoolPerSesoi", P["per_sesoi"], 2)
    mnum("RankStabPoolPerSesoiLo", P["per_sesoi_ci"][0], 2)
    mnum("RankStabPoolPerSesoiHi", P["per_sesoi_ci"][1], 2)
    tex = RA._table(
        "rank_stability", "lrrcrrr|rrrcc|rrc",
        "Task & Judges & $\\tau_{AB}$ & 95\\% item CI & Swaps & Max $|\\Delta r|$ & "
        "Mean $|\\Delta r|$ & $\\tau_{AB}^{\\mathrm{orig}}$ & $\\tau_{\\mathrm{rep}}$ & "
        "Difference & 95\\% item CI & Swaps, A/B / repeat & $\\rho$ & Ranks per 0.02 & "
        "95\\% vendor CI",
        body,
        "Stability of the judge ranking by accuracy against gold under the paraphrase. "
        "Left: $\\tau_{AB}$ is Kendall's $\\tau_b$ between the rankings under template A and "
        "template B on the rows where both are usable (both presentation orders for the "
        "pairwise tasks); swaps are judge pairs whose order reverses; $|\\Delta r|$ is a "
        "judge's absolute rank change. Middle: on original-order rows where all four calls "
        "are usable (repeats were issued in the original order only), "
        "$\\tau_{AB}^{\\mathrm{orig}}$ is the same comparison and $\\tau_{\\mathrm{rep}}$ the "
        "comparison of each template with its own repeat, averaged over the two templates; "
        "difference is $\\tau_{\\mathrm{rep}} - \\tau_{AB}^{\\mathrm{orig}}$. Right: $\\rho$ is "
        "the Spearman correlation across judges between the paraphrase cost "
        "($-\\Delta\\mathrm{JSS}$; relevance position-balanced; readable cells only) and "
        "$|\\Delta r|$; ranks per 0.02 is the least-squares slope of $|\\Delta r|$ on the cost "
        "times 0.02. Item CI: 2,000 resamples of rows; vendor CI: 2,000 resamples of vendors.")
    tables["rank_stability.tex"] = tex.replace("\\begin{table}[t]", "\\begin{table*}[t]") \
        .replace("\\end{table}", "\\end{table*}")
    csvs["figures/fig_rank_stability.csv"] = RA._csv(
        ["task", "judge", "vendor", "n_rows_ab", "n_rows_orig4", "acc_a", "acc_b",
         "acc_a_orig", "acc_b_orig", "acc_a_repeat", "acc_b_repeat", "rank_a", "rank_b",
         "rank_change_ab", "rank_change_a_repeat", "rank_change_b_repeat", "delta_jss"], rows)

    # ---- P2c coherence ambiguity ----------------------------------------
    A = res["ambig"]
    mint("AmbigNItems", len(A["items"]))
    mint("AmbigNJudges", A["n_judges"])
    mnum("AmbigMedianExpSd", A["median_sd"], 3)
    for (ak, ac) in AMBIG:
        for (ok, oc) in OUTCOME:
            c = A["corr"][(ak, ok)]
            mnum(f"Ambig{ac}{oc}Rho", c["rho"])
            mnum(f"Ambig{ac}{oc}RhoLo", c["ci"][0])
            mnum(f"Ambig{ac}{oc}RhoHi", c["ci"][1])
    hl = {"all": "All", "low": "Low", "high": "High"}
    for h, hc in hl.items():
        v = A["verdict"][h]
        mint(f"Ambig{hc}NItems", v["n_items"])
        mint(f"Ambig{hc}NJudges", v["n_judges"])
        mnum(f"Ambig{hc}Mean", v["mean"])
        mnum(f"Ambig{hc}Se", v["se"])
        macs.append(("p", f"Ambig{hc}PNull", v["p_null"]))
        macs.append(("p", f"Ambig{hc}PSesoi", v["p_sesoi"]))
        macs.append(("add", f"Ambig{hc}Clears", "yes" if v["clears"] else "no"))
        mnum(f"Ambig{hc}MeanFlip", v["mean_flip"])
    lab = {"expert_sd": "expert SD", "expert_range": "expert range",
           "crowd_sd": "crowd SD", "crowd_range": "crowd range"}
    body = []
    for ak, _ in AMBIG:
        cells = [lab[ak]]
        for ok, _ in OUTCOME:
            c = A["corr"][(ak, ok)]
            cells += [num(c["rho"]), ci(*c["ci"])]
        body.append(" & ".join(cells))
    note = [r"\midrule",
            r"Items & Judges & Mean $\Delta\mathrm{JSS}$ & SE & $p$ (SESOI) & Mean flip share \\",
            r"\midrule"]
    hname = {"all": "all items", "low": "expert SD $\\le$ median",
             "high": "expert SD $>$ median"}
    for h in ("all", "low", "high"):
        v = A["verdict"][h]
        note.append(" & ".join([f"{hname[h]} ({v['n_items']})", str(v["n_judges"]),
                                num(v["mean"], 3, True), num(v["se"]), RA.cell_p(v["p_sesoi"]),
                                num(v["mean_flip"])]) + r" \\")
    tables["coherence_ambiguity.tex"] = RA._table(
        "coherence_ambiguity", "lrcrcrc",
        "Ambiguity measure & $\\rho$ flip share & 95\\% CI & $\\rho$ abs.\\ change & 95\\% CI & "
        "$\\rho$ repeat flip & 95\\% CI",
        body,
        "Coherence paraphrase instability against item ambiguity. Ambiguity is the spread of "
        "the three SummEval expert coherence ratings of the summary (crowd: five ratings). "
        f"Per item, over the {A['n_judges']} readable judges: share of judges whose score "
        "differs between the two templates, mean absolute score change, and the share that "
        "differs between a template and its own repeat. Spearman $\\rho$ with 2,000 item "
        "resamples. Lower panel: pooled coherence $\\Delta\\mathrm{JSS}$ and the one-sided "
        "CR1 vendor-clustered test against $-0.02$, on all items and on each half split at "
        f"the median expert SD ({A['median_sd']:.3f}).",
        note_rows=note)
    rows = []
    lowset = set(A["halves"]["low"])
    for it in A["items"]:
        t, sp = A["tab"][it], A["spread"][it]
        rows.append([it, sp["expert_sd"], sp["expert_range"], sp["crowd_sd"], sp["crowd_range"],
                     t["n"], t["flip"], t["mad"], t["rep_flip"],
                     "low" if it in lowset else "high"])
    csvs["figures/fig_coherence_ambiguity.csv"] = RA._csv(
        ["item_id", "expert_sd", "expert_range", "crowd_sd", "crowd_range", "n_judges",
         "flip_share", "mean_abs_change", "repeat_flip_share", "half"], rows)
    return tables, csvs, macs
