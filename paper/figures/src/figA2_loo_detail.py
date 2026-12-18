"""Fig A2. Leave-one-vendor-out detail, 2 x 2 panels.
Claim: no vendor moves an estimate across -0.02; Holm significance is lost for factuality without Alibaba or Meta, and for preference and relevance in most deletions.
Source: fig_loo_detail.csv (mean, se_cr1, holm_reject_sesoi, n_judges_dropped), fig_wild_loo.csv (n_vendors, full mean).
Whisker = one-sided 95% upper bound (t, df = vendors left - 1). Grey x = that vendor has no judges for the task (deletion changes nothing)."""
from style import *
from scipy import stats
def main():
    rows = read_csv(GEN / "fig_loo_detail.csv"); full = {r["contrast"]: r for r in read_csv(GEN / "fig_wild_loo.csv")}
    cons = ["coherence", "factuality", "preference", "relevance_bal"]
    fig, axes = plt.subplots(2, 2, figsize=(W2, 11.2 * CM), sharey=True)
    for ax, c in zip(axes.flat, cons):
        ax.set_title(TASK_LABEL[c], pad=11); G = int(full[c]["n_vendors"])
        for i, v in enumerate(VENDORS):
            r = next((x for x in rows if x["contrast"] == c and x["vendor_left_out"] == v), None)
            if r is None: continue
            if r["n_judges_dropped"] == 0:
                ax.plot([r["mean"]], [i], "x", ms=4.6, color="#8c8c8c", mew=1.0, zorder=3); continue
            ub = r["mean"] + stats.t.ppf(0.95, G - 2) * r["se_cr1"]
            ax.plot([r["mean"], ub], [i, i], color=INK2, lw=1.0, solid_capstyle="butt", zorder=2)
            draw_point(ax, r["mean"], i, v, filled=bool(r["holm_reject_sesoi"]), size=4.6)
        ax.axvline(full[c]["mean"], color=INK2, lw=.8, ls=":", zorder=1); threshold_x(ax)
        lo = min(r["mean"] for r in rows if r["contrast"] == c); ax.set_xlim(min(lo, SESOI) - .02, 0.01)
        ax.xaxis.set_major_locator(plt.MaxNLocator(4)); fix_zero_ticks(ax, 2); ax.grid(axis="y", visible=False)
    for ax in axes[1]: ax.set_xlabel("pooled ΔJSS without the vendor")
    for ax in axes[:, 0]: ax.set_yticks(range(len(VENDORS))); ax.set_yticklabels([VENDOR_LABEL[v] for v in VENDORS]); ax.set_ylim(len(VENDORS) - .4, -.6)
    h = [Line2D([0], [0], marker="o", ls="", mfc=INK, mec=INK, ms=4.6, label="rejects −0.02 (Holm)"), Line2D([0], [0], marker="o", ls="", mfc="white", mec=INK, ms=4.6, label="does not reject"),
         Line2D([0], [0], color=INK2, lw=.8, ls=":", label="all vendors"), Line2D([0], [0], marker="x", ls="", color="#8c8c8c", ms=4.6, label="vendor has no judges here")]
    fig.legend(handles=h, ncol=2, loc="lower center", bbox_to_anchor=(0.5, -0.005))
    fig.subplots_adjust(left=0.13, right=0.97, top=0.93, bottom=0.2, wspace=0.12, hspace=0.45)
    save(fig, "FigA2_loo_detail")
if __name__ == "__main__": main()
