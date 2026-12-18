"""Fig 5. DeltaJSS against repeat agreement (ceiling), per cell, 2 x 2 panels.
Claim: cells with a low repeat ceiling have little agreement to lose (hollow, left of the 0.90 bar) and appear stable for that reason.
Source: fig_ceiling_cells.csv (ceiling, delta_original_order). Relevance is in the original candidate order (unlike Fig 3)."""
from style import *
def main():
    rows = read_csv(GEN / "fig_ceiling_cells.csv"); ven = vendor_of()
    fig, axes = plt.subplots(2, 2, figsize=(W2, 10.8 * CM), sharex=True, sharey=True)
    for ax in axes.flat: ax.tick_params(labelleft=True, labelbottom=True)
    for ax, t in zip(axes.flat, TASKS):
        ax.set_title(TASK_LABEL[t] + (" (original order)" if t == "relevance" else ""), pad=11)
        ax.axvline(READ_BAR, color=INK2, lw=0.8, ls=":", zorder=2)
        for r in rows:
            if r["task"] != t or r["ceiling"] is None or r["delta_original_order"] is None: continue
            draw_point(ax, r["ceiling"], r["delta_original_order"], ven[r["judge"]], filled=r["ceiling"] >= READ_BAR, size=4.0)
        threshold_y(ax); ax.set_xlim(0.55, 1.01)
        ax.text(READ_BAR - 0.005, 0.03, "0.90 bar", transform=ax.get_xaxis_transform(), ha="right", va="bottom", fontsize=7, color=INK2)
    ymin = min(r["delta_original_order"] for r in rows if r["delta_original_order"] is not None)
    axes[0, 0].set_ylim(ymin - 0.02, 0.04)
    for ax in axes[1]: ax.set_xlabel("repeat agreement (ceiling)")
    for ax in axes[:, 0]: ax.set_ylabel("ΔJSS")
    vendor_legend(fig, ncol=5, bbox=(0.5, -0.005), hollow="ceiling below 0.90 (not read)")
    fig.subplots_adjust(left=0.1, right=0.93, top=0.93, bottom=0.17, wspace=0.3, hspace=0.35)
    save(fig, "Fig05_ceiling")
if __name__ == "__main__": main()
