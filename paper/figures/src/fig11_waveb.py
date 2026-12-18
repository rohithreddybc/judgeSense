"""Fig 11 (Wave B). Wave B estimates against Wave A's mean and its 95% prediction interval (for a new judge's mean), per task.
Claim: what the re-test shows (RQ5). Source: fig_waveb.csv (schema in placeholders.waveb). PLACEHOLDER until the Wave B CSV exists."""
from style import *
def main():
    rows, ph = load("fig_waveb.csv")
    fig, axes = plt.subplots(1, 4, figsize=(W2, 6.6 * CM), sharey=True)
    for ax, t in zip(axes, TASKS):
        r = next(x for x in rows if x["task"] == t); ax.set_title(TASK_LABEL[t], pad=11)
        ax.axhspan(r["pi_lo"], r["pi_hi"], color="#dcdcdc", lw=0, zorder=0); ax.axhline(r["wave_a_mean"], color=INK2, lw=.8, zorder=1)
        for i, k in enumerate(("t0", "t07")):
            ax.plot([i, i], [r[k + "_lo"], r[k + "_hi"]], color=INK, lw=1.3, solid_capstyle="butt"); ax.plot([i], [r[k]], "o", ms=4.6, mfc=INK, mec=INK, zorder=4)
        if r.get("vb_mean") is not None: ax.plot([0.22], [r["vb_mean"]], "D", ms=3.8, mfc="white", mec=INK, mew=.9, zorder=4)
        threshold_y(ax, label=False); ax.text(0.02, SESOI, "−0.02", transform=ax.get_yaxis_transform(), ha="left", va="bottom", fontsize=7)
        ax.set_xlim(-.6, 1.6); ax.set_xticks([0, 1]); ax.set_xticklabels(["T 0", "T 0.7"]); ax.grid(axis="x", visible=False); ax.set_ylim(-0.30, 0.04)
    axes[0].set_ylabel("ΔJSS")
    h = [Line2D([0], [0], color=INK2, lw=.8, label="Wave A mean"), plt.Rectangle((0, 0), 1, 1, fc="#dcdcdc", label="Wave A 95% prediction interval"),
         Line2D([0], [0], marker="o", ls="", mfc=INK, mec=INK, ms=4.6, label="Wave B, 95% interval"), Line2D([0], [0], marker="D", ls="", mfc="white", mec=INK, ms=3.8, label="vendor-balanced mean")]
    fig.legend(handles=h, ncol=2, loc="lower center", bbox_to_anchor=(0.55, -0.005))
    fig.subplots_adjust(left=0.1, right=0.99, top=0.87, bottom=0.3, wspace=0.12)
    save(fig, "Fig11_waveb", ph)
if __name__ == "__main__": main()
