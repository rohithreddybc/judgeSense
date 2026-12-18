"""Fig 10. Cross-judge item instability (Alpha by template goes to the text: max |A - B| printed in captions.tex).
Claim: instability is mostly judge-specific, not item-specific (RQ4): between-judge correlations of per-item flips are near zero.
Source: fig_instability.csv, fig_instability_pairs.csv. Marks: black circle + interval = cross-vendor pairs; grey diamond = same-vendor pairs."""
from style import *
import random
def main():
    ins = {r["task"]: r for r in read_csv(GEN / "fig_instability.csv")}; pairs = read_csv(GEN / "fig_instability_pairs.csv")
    fig, b = plt.subplots(figsize=(W2, 6.6 * CM)); rnd = random.Random(1)
    for k, t in enumerate(TASKS):
        for p in (x for x in pairs if x["task"] == t): b.plot([p["spearman"]], [k + rnd.uniform(-.3, .3)], ".", color="#c4c4c4", ms=2.2, zorder=1)
        r = ins[t]
        b.plot([r["cross_ci_lo"], r["cross_ci_hi"]], [k, k], color=INK, lw=1.6, solid_capstyle="butt", zorder=3); b.plot([r["mean_rho_cross_vendor"]], [k], "o", mfc=INK, mec=INK, ms=4.6, zorder=4)
        b.plot([r["mean_rho_same_vendor"]], [k], "D", mfc="#8c8c8c", mec=INK, mew=0.6, ms=4.4, zorder=4)
    b.axvline(0, color=INK2, lw=.8); b.set_yticks(range(4)); b.set_yticklabels([TASK_LABEL[t] for t in TASKS]); b.set_ylim(3.6, -.6); b.grid(axis="y", visible=False)
    b.set_xlabel("correlation between two judges' per-item instability (Spearman ρ)")
    h = [Line2D([0], [0], marker="o", ls="", mfc=INK, mec=INK, ms=4.6, label="mean, cross-vendor pairs, 95% interval"),
         Line2D([0], [0], marker="D", ls="", mfc="#8c8c8c", mec=INK, ms=4.4, label="mean, same-vendor pairs"),
         Line2D([0], [0], marker=".", ls="", color="#c4c4c4", ms=5, label="one judge pair")]
    fig.legend(handles=h, ncol=1, loc="lower center", bbox_to_anchor=(0.55, -0.01), fontsize=7)
    fig.subplots_adjust(left=0.14, right=0.98, top=0.97, bottom=0.42)
    save(fig, "Fig10_annotators")
if __name__ == "__main__": main()
