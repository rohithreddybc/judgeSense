"""Fig A1 (Wave B / X60). JSS for each of the ten template pairs per task, with the repeat ceiling.
Claim: agreement differs across template pairs by this much; the paper's claims concern these rewordings.
Source: fig_x60.csv (task, pair, jss, ceiling). PLACEHOLDER until it exists."""
from style import *
def main():
    rows, ph = load("fig_x60.csv")
    fig, ax = plt.subplots(figsize=(W1, 6.6 * CM))
    for k, t in enumerate(TASKS):
        rs = [r for r in rows if r["task"] == t]
        for i, r in enumerate(sorted(rs, key=lambda r: r["jss"])):
            ax.plot([r["jss"]], [k + (i - (len(rs) - 1) / 2) * 0.05], "o", ms=3.4, mfc=INK2, mec=INK, mew=.4, zorder=3)
        ax.plot([rs[0]["ceiling"]] * 2, [k - .3, k + .3], color=INK, lw=1.6, zorder=4)
    ax.set_yticks(range(4)); ax.set_yticklabels([TASK_LABEL[t] for t in TASKS]); ax.set_ylim(3.6, -.6); ax.grid(axis="y", visible=False)
    ax.set_xlabel("JSS"); h = [Line2D([0], [0], marker="o", ls="", mfc=INK2, mec=INK, ms=3.4, label="one template pair"), Line2D([0], [0], color=INK, lw=1.6, label="repeat agreement")]
    fig.legend(handles=h, ncol=1, loc="lower center", bbox_to_anchor=(0.55, -0.005))
    fig.subplots_adjust(left=0.27, right=0.97, top=0.97, bottom=0.36)
    save(fig, "FigA1_template_pairs", ph)
if __name__ == "__main__": main()
