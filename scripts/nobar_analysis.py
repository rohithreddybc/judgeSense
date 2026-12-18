"""The readability bar, both ways (referee R1, concerns 2 and 3).

No model call; nothing under data/ is written. Called from regen_all.build after
freeze1, so `python scripts/regenerate_results.py --all` regenerates every number
here and `--check` compares them. Every resampling is seeded.

The paper pools only cells whose repeat ceiling is at least 0.90 (the
readability bar) and that meet the support floor. This module repeats the pooled
threshold test with the bar removed (support floor only) and at bars of 0.85 and
0.95, so a reader can see what the bar does to each verdict. For each bar and
task it reports the pooled mean over the cells admitted, the one-sided
vendor-clustered CR1 t test of H0: mean >= -0.02, the null-imposed wild cluster
bootstrap of the same hypothesis (Webb six-point weights), and Holm's correction
over the four tasks. Relevance is the position-balanced reading, as in the
paper's Holm family. The bar of 0.90 reproduces the paper's primary analysis and
is kept as a consistency check.

It also lists, per task, the vendors whose every cell the 0.90 bar removes,
because the bar and the vendor are confounded on coherence.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Dict, Optional

import numpy as np

TASKS = ("coherence", "factuality", "preference", "relevance")
CODE = {"coherence": "Coh", "factuality": "Fact", "preference": "Pref", "relevance": "Rel"}
# bar label -> (repeat-ceiling bar or None for no bar, macro prefix)
BARS = (("none", None, "NoBar"), ("0.85", 0.85, "BarLow"),
        ("0.90", 0.90, "BarPrim"), ("0.95", 0.95, "BarHigh"))
PRIMARY_BAR = 0.90
SESOI = 0.02
SEED = 20261218


def _vendor_name(CV, j):
    return CV.vendor(j)


def cell_table(M, D) -> Dict[str, Dict[str, dict]]:
    """task -> judge -> {delta, ceiling, vendor} for every cell meeting the support
    floor, whatever its ceiling. Relevance carries the position-balanced delta and
    the original-order ceiling it subtracts."""
    CV = M.CV
    rpb = D["relevance_position_balanced"]["cells"]
    out = {t: {} for t in TASKS}
    for c in D["multiplicity"]["cells"].values():
        if c.get("below_support_floor"):
            continue
        t, j = c["task"], c["judge"]
        if c.get("delta") is None or c.get("ceiling") is None:
            continue
        delta = c["delta"]
        if t == "relevance":
            b = ((rpb.get(j) or {}).get("disagree") or {}).get("balanced") or {}
            if b.get("delta") is None:
                continue
            delta = b["delta"]
        out[t][j] = {"delta": float(delta), "ceiling": float(c["ceiling"]),
                     "vendor": _vendor_name(CV, j)}
    return out


def admitted(cells: Dict[str, dict], bar: Optional[float]):
    """Judges admitted at a bar: ceiling >= bar (no bar admits every cell)."""
    return sorted(j for j, c in cells.items() if bar is None or c["ceiling"] >= bar - 1e-12)


F1_KEY = {"coherence": "coherence", "factuality": "factuality",
          "preference": "preference", "relevance": "relevance_bal"}


def compute(M, D, f1=None, log=print) -> dict:
    """f1: freeze1.compute's result. At the primary bar its wild-bootstrap p values
    are reused, so the paper never prints two Monte Carlo draws of one test."""
    import freeze1 as F1
    CV, holm = M.CV, M.MULT.holm
    log("  readability bar both ways: none, 0.85, 0.90, 0.95")
    cells = cell_table(M, D)
    rng = np.random.default_rng(SEED)
    res = {"cells": cells, "bars": {}, "wild_b": F1.WILD_B}
    for label, bar, _ in BARS:
        per = {}
        for t in TASKS:
            js = admitted(cells[t], bar)
            vals = [cells[t][j]["delta"] for j in js]
            grp = [cells[t][j]["vendor"] for j in js]
            r = F1._vendor_test(CV, vals, grp)
            if bar == PRIMARY_BAR and f1 is not None:
                w = f1["wild"]["contrasts"][F1_KEY[t]]
                assert abs(w["mean"] - r["mean"]) < 1e-9, (t, w["mean"], r["mean"])
                p_wild = w["p_sesoi_wild"]
            else:
                p_wild, _ = F1._wild_p(vals, grp, -SESOI, "less", rng)
            r.update(judges=js, vendors=sorted(set(grp)), p_sesoi_wild=p_wild)
            per[t] = r
        for key, lab in (("p_sesoi", "cr1"), ("p_sesoi_wild", "wild")):
            h = F1._holm(holm, {t: per[t][key] for t in TASKS})
            for t in TASKS:
                per[t][f"holm_{lab}"] = h[t]
        res["bars"][label] = per
    # vendors the primary bar removes whole, per task
    removed = {}
    for t in TASKS:
        allv = {c["vendor"] for c in cells[t].values()}
        keptv = {cells[t][j]["vendor"] for j in admitted(cells[t], PRIMARY_BAR)}
        removed[t] = sorted(allv - keptv)
    res["vendors_removed"] = removed
    res["n_below_bar"] = {t: len(cells[t]) - len(admitted(cells[t], PRIMARY_BAR)) for t in TASKS}
    return res


def _verdict(r) -> str:
    cr, wild = r["holm_cr1"][1], r["holm_wild"][1]
    if cr and wild:
        return "both"
    if cr:
        return "CR1 only"
    if wild:
        return "wild only"
    return "neither"


def build_outputs(RA, M, res):
    """-> (tables {name: tex}, csvs {name: text}, macro callbacks list)."""
    tables, csvs, macs = {}, {}, []
    num, cp = RA.cell_num, RA.cell_p

    def mnum(name, x, places=3): macs.append(("num", name, x, places))
    def mint(name, x): macs.append(("int", name, x))
    def mp(name, x): macs.append(("p", name, x))
    def mtxt(name, x): macs.append(("add", name, x))

    body = []
    for label, bar, pre in BARS:
        for t in TASKS:
            r = res["bars"][label][t]
            c = pre + CODE[t]
            mint(c + "N", r["n"])
            mint(c + "NVendors", r["G"])
            mnum(c + "Mean", r["mean"])
            mp(c + "PCr", r["holm_cr1"][0])
            mp(c + "PWild", r["holm_wild"][0])
            mtxt(c + "Clears", _verdict(r))
            body.append(" & ".join([
                "none" if bar is None else f"{bar:.2f}", t, str(r["n"]), str(r["G"]),
                num(r["mean"], 3, True), cp(r["p_sesoi"]), cp(r["holm_cr1"][0]),
                cp(r["holm_wild"][0]), _verdict(r)]))
    mint("WildNReplicates", res["wild_b"])
    for t in TASKS:
        mint("NoBar" + CODE[t] + "NBelow", res["n_below_bar"][t])
        names = res["vendors_removed"][t]
        mtxt("NoBar" + CODE[t] + "VendorsRemoved",
             " and ".join(names) if names else "none")
    tables["readability_bar.tex"] = RA._table(
        "readability_bar", "lrrrrrrrl",
        "Bar & Task & $n$ & $G$ & Mean & $p$ & $p$ Holm & $p_{\\mathrm{wild}}$ Holm & Clears",
        body,
        "The pooled threshold test at four readability bars. A cell enters when it meets the "
        "support floor and its repeat ceiling is at least the bar (none: support floor only); "
        "0.90 is the paper's primary bar. $n$ judges from $G$ vendors; Mean: pooled "
        "$\\Delta\\mathrm{JSS}$. $p$: one-sided test of $H_0$: mean "
        "$\\Delta\\mathrm{JSS} \\ge -0.02$, vendor-clustered CR1 with $t$ on $G-1$ degrees of "
        "freedom, and the null-imposed wild cluster bootstrap with six-point weights; Holm over "
        "the four tasks at each bar ($p$ is CR1 before adjustment). Relevance is "
        "position-balanced. Clears: which of the two "
        "Holm-adjusted tests reject at 0.05. Wild bootstrap: "
        + f"{res['wild_b']:,}".replace(",", "{,}") + " replicates "
        "per test; at the 0.90 bar the values are those of the paper's primary analysis.")
    rows = []
    for t in TASKS:
        for j, c in sorted(res["cells"][t].items()):
            rows.append([t, j, c["vendor"], c["ceiling"], c["delta"]]
                        + [int(bar is None or c["ceiling"] >= bar - 1e-12) for _, bar, _ in BARS])
    csvs["figures/fig_readability_bar_cells.csv"] = RA._csv(
        ["task", "judge", "vendor", "ceiling", "delta", "in_none", "in_085", "in_090", "in_095"],
        rows)
    return tables, csvs, macs
