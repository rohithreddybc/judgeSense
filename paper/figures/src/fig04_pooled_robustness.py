"""Fig 4 (main figure). Pooled DeltaJSS per task under each analysis, one-sided rule throughout.
Claim: coherence and factuality are beyond -0.02 under CR1, CR2 and the wild bootstrap and three parser policies; factuality loses Holm
significance in 2 of its 8 leave-one-vendor-out fits (Alibaba, Meta); preference and relevance depend on the analysis.
Source: fig_cr2_balanced, fig_delta_pooled, fig_wild_loo, fig_parser_pooled, fig_noopus_pooled, fig_loo_detail.
Rule: drawn interval = one-sided 95% bound (two-sided 90% t interval, df = vendors - 1); filled = one-sided Holm test rejects -0.02
(rows without a Holm test: filled if the bound is beyond -0.02). Source-record row: two-sided 95%, paper's estimator (fig_cr2_balanced); CR2 row: one-sided bound with Bell-McCaffrey df.
Vendor-bootstrap row dropped: the CSV's vendor interval equals the CR1 interval to four decimals (review M3)."""
from style import *
import numpy as np
from scipy import stats
ROWS = ["CR1, vendors as clusters", "CR2, vendors as clusters", "Wild cluster bootstrap", "Source-record clusters (95%)", "Leave one vendor out",
        "Parser: answer line only", "Parser: drop unparseable", "Opus excluded (CR1)"]
def main():
    wl = {pooled_task(r["contrast"]): r for r in read_csv(GEN / "fig_wild_loo.csv") if r["contrast"] != "relevance_orig"}
    pooled = {pooled_task(r["task"]): r for r in read_csv(GEN / "fig_delta_pooled.csv") if r["task"] in TASKS or r["task"].startswith("relevance, pos")}
    c2 = {pooled_task(r["contrast"]): r for r in read_csv(GEN / "fig_cr2_balanced.csv")}
    pp = {(pooled_task(r["contrast"]), r["policy"]): r for r in read_csv(GEN / "fig_parser_pooled.csv")}
    no = {{"Coh": "coherence", "Fact": "factuality", "Pref": "preference", "RelBal": "relevance"}[r["row"]]: r for r in read_csv(GEN / "fig_noopus_pooled.csv") if r["row"] in ("Coh", "Fact", "Pref", "RelBal")}
    loo = [r for r in read_csv(GEN / "fig_loo_detail.csv")]
    def ub(m, se, G): return m + stats.t.ppf(0.95, G - 1) * se
    fig = plt.figure(figsize=(W2, 9.2 * CM))
    gs = fig.add_gridspec(1, 4, width_ratios=[1.9, 1, 1, 1], wspace=0.2, left=0.30, right=0.99, top=0.80, bottom=0.29)
    axes = [fig.add_subplot(gs[0, 0])]; axes += [fig.add_subplot(gs[0, k], sharey=axes[0]) for k in (1, 2, 3)]
    for ax, t in zip(axes, TASKS):
        w = wl[t]; G = int(w["n_vendors"]); p = pooled[t]
        pass
        def row(i, m, lo, hi, filled, mk="o"):
            if lo is not None: ax.plot([lo, hi], [i, i], color=INK, lw=1.3, solid_capstyle="butt", zorder=3)
            if m is not None: ax.plot([m], [i], mk, ms=4.6, mfc=INK if filled else "white", mec=INK, mew=0.9, zorder=4)
        prim = pp[(t, "primary")]; se = w["se_cr1"]
        row(0, w["mean"], w["mean"] - (ub(w["mean"], se, G) - w["mean"]), ub(w["mean"], se, G), bool(prim["holm_reject_sesoi"]))
        c = c2[t]; u2 = c["mean"] + stats.t.ppf(0.95, c["df_bm"]) * c["se_cr2"]
        row(1, c["mean"], c["mean"] - (u2 - c["mean"]), u2, bool(c["holm_reject_sesoi_cr2"]))
        row(2, w["mean"], None, None, bool(w["holm_reject_sesoi_wild"]), "D")
        row(3, c["source_mean"], c["source_lo95"], c["source_hi95"], c["source_hi95"] < SESOI)
        # leave-one-vendor-out: deletions that remove judges, eight marks with vendor shape
        rs = [r for r in loo if r["contrast"] == ("relevance_bal" if t == "relevance" else t)]
        eff = [r for r in rs if r["n_judges_dropped"] > 0]; k = sum(1 for r in eff if r["holm_reject_sesoi"])
        for r in eff:
            c, m = VENDOR_STYLE[r["vendor_left_out"]]
            draw_point(ax, r["mean"], 4 + (VENDORS.index(r["vendor_left_out"]) - 3.5) * 0.085, r["vendor_left_out"], filled=bool(r["holm_reject_sesoi"]), size=3.0)
        for i, pol in ((5, "answerline"), (6, "drop")):
            q = pp[(t, pol)]; row(i, q["mean"], q["mean"] - (ub(q["mean"], q["se_cr1"], int(q["n_vendors"])) - q["mean"]), ub(q["mean"], q["se_cr1"], int(q["n_vendors"])), bool(q["holm_reject_sesoi"]))
        n = no[t]; se_n = (n["vendor_ci_hi_no_opus"] - n["vendor_ci_lo_no_opus"]) / 2 / stats.t.ppf(0.975, G - 1); u = ub(n["mean_no_opus"], se_n, G)
        row(7, n["mean_no_opus"], n["mean_no_opus"] - (u - n["mean_no_opus"]), u, u < SESOI)
        ax.set_title(f"{TASK_LABEL[t]}\nwild p = {w['holm_adj_sesoi_wild']:.4f}\nleave-out: {k}/{len(eff)}" + (f"\n{int(w['n_judges'])} judges, {G} vendors" if t == "coherence" else ""), pad=13, linespacing=1.15)
        threshold_x(ax); ax.grid(axis="y", visible=False)
        lo = {"coherence": -0.30}.get(t, -0.09); ax.set_xlim(lo, 0.01)
        ax.set_xticks([-0.3, -0.2, -0.1, 0] if t == "coherence" else [-0.08, -0.04, 0]); fix_zero_ticks(ax, 2 if t != "coherence" else 1)
        if t != "coherence": ax.tick_params(labelleft=False)
    axes[0].set_yticks(range(len(ROWS))); axes[0].set_yticklabels(ROWS); axes[0].set_ylim(len(ROWS) - 0.2, -0.7)
    span_label(fig, axes, "pooled ΔJSS", y=0.17)
    fig.text(0.60, 0.115, "worse: less agreement", ha="center", va="top", fontsize=7, color=INK2)
    fig.add_artist(matplotlib.patches.FancyArrowPatch((0.76, 0.125), (0.46, 0.125), transform=fig.transFigure, arrowstyle="-|>", mutation_scale=7, color=INK2, lw=0.8))
    h = [Line2D([0], [0], marker="o", ls="", mfc=INK, mec=INK, ms=4.6, label="rejects −0.02 (one-sided, Holm)"),
         Line2D([0], [0], marker="o", ls="", mfc="white", mec=INK, ms=4.6, label="does not reject")]
    fig.legend(handles=h, ncol=2, loc="lower center", bbox_to_anchor=(0.6, -0.005))
    save(fig, "Fig04_pooled_robustness")
if __name__ == "__main__": main()
