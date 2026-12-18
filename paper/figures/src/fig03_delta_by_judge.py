"""Fig 3. DeltaJSS per judge, four task panels, judges grouped by vendor, one common x scale (panel width proportional to range).
Claim: almost every readable judge loses agreement under paraphrase; coherence loses most (RQ1).
Source: fig_delta_cells.csv (delta, ci_lo, ci_hi, readable). Relevance = position-balanced delta."""
from style import *
import numpy as np
def main():
    rows = read_csv(GEN / "fig_delta_cells.csv"); ven = vendor_of(); js = judge_order({r["judge"] for r in rows})
    cell = {(r["judge"], r["task"]): r for r in rows}; ypos = {j: i for i, j in enumerate(js)}
    hi = 0.03; lo = {t: min(r["ci_lo"] for r in rows if r["task"] == t and r["ci_lo"] is not None) - 0.01 for t in TASKS}
    fig = plt.figure(figsize=(W2, 12.6 * CM))
    gs = fig.add_gridspec(1, 4, width_ratios=[hi - lo[t] for t in TASKS], wspace=0.16, left=0.225, right=0.99, top=0.9, bottom=0.2)
    axes = [fig.add_subplot(gs[0, 0])]; axes += [fig.add_subplot(gs[0, k], sharey=axes[0]) for k in (1, 2, 3)]
    for ax, t in zip(axes, TASKS):
        ax.set_title(TASK_LABEL[t], pad=11)
        for j in js:
            r = cell.get((j, t))
            if not r or r["delta"] is None: continue
            y = ypos[j]; c = VENDOR_STYLE[ven[j]][0]; c = c if c != "#F0E442" else "#c8bb00"
            ax.plot([r["ci_lo"], r["ci_hi"]], [y, y], color=c, lw=1.1, solid_capstyle="butt", zorder=3, alpha=1 if r["readable"] else .5)
            draw_point(ax, r["delta"], y, ven[j], filled=bool(r["readable"]), size=4.0)
        threshold_x(ax); ax.set_xlim(lo[t], hi); ax.grid(axis="y", visible=False)
        ax.set_xticks([x for x in np.arange(-0.5, 0.01, 0.1) if lo[t] <= x <= hi])
        ax.set_xticklabels(["0" if abs(x) < 1e-9 else f"{x:.1f}" for x in ax.get_xticks()])
        if t != "coherence": ax.tick_params(labelleft=False)
    b = 0
    for v in VENDORS:
        n = sum(1 for j in js if ven[j] == v)
        if n:
            if b: [a.axhline(b - 0.5, color=AXIS, lw=0.4) for a in axes]
            b += n
    axes[0].set_yticks(range(len(js))); axes[0].set_yticklabels([short(j) for j in js]); axes[0].set_ylim(len(js) - 0.4, -0.8)
    span_label(fig, axes, "ΔJSS (paraphrase minus repeat agreement)", y=0.125)
    ax = axes[0]; x0 = 0.5
    fig.text(0.62, 0.085, "worse: less agreement", ha="center", va="top", fontsize=7, color=INK2)
    fig.add_artist(matplotlib.patches.FancyArrowPatch((0.76, 0.095), (0.48, 0.095), transform=fig.transFigure, arrowstyle="-|>", mutation_scale=7, color=INK2, lw=0.8))
    vendor_legend(fig, ncol=5, bbox=(0.55, -0.005), hollow="not read (repeat ceiling < 0.90)")
    save(fig, "Fig03_delta_by_judge")
if __name__ == "__main__": main()
