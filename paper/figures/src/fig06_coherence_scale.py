"""Fig 6. Coherence on five levels against two, paired by judge, with paired task ratios (n = 16 judges readable on all four tasks).
Claim: most of coherence's excess loss is scale width (RQ2).
Source: fig_binarized_coherence.csv, fig_paired_judges.csv (judge set and factuality mean), fig_paired_ratios.csv."""
from style import *
import matplotlib.ticker
import numpy as np
LAB = {"factuality": "factuality", "preference": "preference", "relevance_bal": "relevance"}
def main():
    pj = read_csv(GEN / "fig_paired_judges.csv"); keep = {r["judge"] for r in pj}
    b = [r for r in read_csv(GEN / "fig_binarized_coherence.csv") if r["judge"] in keep]; ven = vendor_of()
    fmean = float(np.mean([r["factuality"] for r in pj]))
    pr = [r for r in read_csv(GEN / "fig_paired_ratios.csv") if r["numerator"] in ("coherence", "preference", "factuality") and "orig" not in r["denominator"]]
    fig = plt.figure(figsize=(W2, 7.8 * CM))
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.15], wspace=1.0, left=0.1, right=0.98, top=0.86, bottom=0.2)
    a = fig.add_subplot(gs[0]); c = fig.add_subplot(gs[1])
    a.set_title("Coherence, same judges"); panel_tag(a, "a", 1.14)
    for r in b:
        col = VENDOR_STYLE[ven[r["judge"]]][0]; col = col if col != "#F0E442" else "#c8bb00"
        a.annotate("", xy=(1, r["binarised"]), xytext=(0, r["five_point"]), arrowprops=dict(arrowstyle="-|>", color=col, lw=0.9, mutation_scale=5, shrinkA=2, shrinkB=2))
        draw_point(a, 0, r["five_point"], ven[r["judge"]], size=3.6); draw_point(a, 1, r["binarised"], ven[r["judge"]], size=3.6)
    threshold_y(a); a.axhline(fmean, color=INK2, lw=0.8, ls=":"); a.text(1.1, fmean, f"factuality\nmean {fmean:.3f}".replace("-", "\u2212"), ha="left", va="center", fontsize=7, color=INK2)
    a.set_xlim(-0.4, 1.5); a.set_xticks([0, 1]); a.set_xticklabels(["five levels", "two levels"]); a.grid(axis="x", visible=False)
    a.set_ylabel("ΔJSS"); a.set_ylim(min(r["five_point"] for r in b) - .02, 0.02)
    c.set_title("Paired ratio of mean losses"); panel_tag(c, "b", 1.14); c.set_xscale("log")
    for i, r in enumerate(pr):
        c.plot([r["ci_lo"], r["ci_hi"]], [i, i], color=INK, lw=1.3, solid_capstyle="butt"); c.plot([r["ratio_of_means"]], [i], "o", ms=4.6, mfc=INK, mec=INK, zorder=4)
    c.axvline(1, color=INK2, lw=0.8)
    c.set_yticks(range(len(pr))); c.set_yticklabels([f"{r['numerator']} / {LAB.get(r['denominator'], r['denominator'])}" for r in pr]); c.set_ylim(len(pr) - 0.4, -0.6)
    c.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); c.set_xlim(0.4, 8); c.set_xticks([0.5, 1, 2, 4, 8]); c.set_xticklabels(["0.5", "1", "2", "4", "8"]); c.grid(axis="y", visible=False)
    c.set_xlabel("ratio of mean ΔJSS (1 = equal)")
    vendor_legend(fig, ncol=6, bbox=(0.5, -0.005), vendors=vendors_in(keep))
    save(fig, "Fig06_coherence_scale")
if __name__ == "__main__": main()
