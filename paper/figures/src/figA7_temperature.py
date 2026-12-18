"""Fig A7 (Wave B). Temperature 0.7 against 0, paired per judge and task, 2 x 2 panels.
Claim: sampling noise changes the estimate by this much. Source: fig_temp07.csv (judge, vendor, task, delta_t0, delta_t07). PLACEHOLDER until it exists."""
from style import *
def main():
    rows, ph = load("fig_temp07.csv")
    fig, axes = plt.subplots(2, 2, figsize=(W2, 9.6 * CM), sharey=True)
    for ax, t in zip(axes.flat, TASKS):
        ax.set_title(TASK_LABEL[t], pad=11)
        for r in (x for x in rows if x["task"] == t):
            col = VENDOR_STYLE[r["vendor"]][0]; col = col if col != "#F0E442" else "#c8bb00"
            ax.annotate("", xy=(1, r["delta_t07"]), xytext=(0, r["delta_t0"]), arrowprops=dict(arrowstyle="-|>", color=col, lw=.9, mutation_scale=5, shrinkA=0, shrinkB=2))
            draw_point(ax, 0, r["delta_t0"], r["vendor"], size=4.0)
        threshold_y(ax); ax.set_xlim(-.4, 1.4); ax.set_xticks([0, 1]); ax.set_xticklabels(["T 0", "T 0.7"]); ax.grid(axis="x", visible=False)
    for ax in axes[:, 0]: ax.set_ylabel("ΔJSS")
    fig.subplots_adjust(left=0.12, right=0.93, top=0.93, bottom=0.08, wspace=0.25, hspace=0.45)
    save(fig, "FigA7_temperature", ph)
if __name__ == "__main__": main()
