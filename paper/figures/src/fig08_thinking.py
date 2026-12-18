"""Fig 8 (Wave B). Thinking study: order gap in the four cells (task x reasoning) per judge; outside rerun in grey.
Claim: whether reasoning removes the order gap (RQ3). Band = the +-0.02 equivalence margin.
Source: fig_thinking.csv (schema in placeholders.thinking). PLACEHOLDER until the Wave B CSV exists."""
from style import *
CELLS = ["off_preference", "off_relevance", "on_preference", "on_relevance"]
CL = {"off_preference": "preference, reasoning off", "off_relevance": "relevance, reasoning off", "on_preference": "preference, reasoning on", "on_relevance": "relevance, reasoning on"}
def main():
    rows, ph = load("fig_thinking.csv"); judges = list(dict.fromkeys(r["judge"] for r in rows))
    fig, axes = plt.subplots(1, len(judges), figsize=(W2, 6.2 * CM), sharex=True, sharey=True)
    for ax, j in zip(np_atleast(axes), judges):
        ax.set_title(j, pad=6); ax.axvspan(-0.02, 0.02, color="#e6e6e6", lw=0, zorder=0)
        for r in (x for x in rows if x["judge"] == j):
            i = CELLS.index(r["cell"]) + (0.16 if r["source"] == "outside" else -0.16); own = r["source"] != "outside"
            col = INK if own else "#8c8c8c"
            ax.plot([r["ci_lo"], r["ci_hi"]], [i, i], color=col, lw=1.2, solid_capstyle="butt"); ax.plot([r["order_gap"]], [i], "o" if own else "D", ms=4.4 if own else 3.8, mfc=col, mec=col, zorder=4)
        ax.axvline(0, color=INK2, lw=.8); ax.grid(axis="y", visible=False)
        ax.set_xlim(-0.05, 0.15); ax.set_xticks([0, 0.05, 0.1]); fix_zero_ticks(ax, 2)
    ax0 = np_atleast(axes)[0]; ax0.set_yticks(range(4)); ax0.set_yticklabels([CL[c] for c in CELLS]); ax0.set_ylim(3.6, -0.6)
    span_label(fig, np_atleast(axes), "order gap: JSS with answer at A minus answer at B", y=0.17)
    h = [Line2D([0], [0], marker="o", ls="", mfc=INK, mec=INK, ms=4.4, label="our run"), Line2D([0], [0], marker="D", ls="", mfc="#8c8c8c", mec="#8c8c8c", ms=3.8, label="outside rerun"),
         plt.Rectangle((0, 0), 1, 1, fc="#e6e6e6", label="±0.02 margin")]
    fig.legend(handles=h, ncol=3, loc="lower center", bbox_to_anchor=(0.6, -0.005))
    fig.subplots_adjust(left=0.3, right=0.99, top=0.88, bottom=0.3, wspace=0.1)
    save(fig, "Fig08_thinking", ph)
def np_atleast(a):
    import numpy as np; return list(np.atleast_1d(a))
if __name__ == "__main__": main()
