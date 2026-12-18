"""Fig A6 (pending). Label distributions per judge for coherence and factuality (reviewer p5cJ), judges in Fig 3 order.
Claim: label shares show whether a judge uses the whole scale. Greyscale-safe: single-hue ramp by lightness; factuality uses hatching.
Source: fig_labels.csv (judge, task, label, share). PLACEHOLDER until it exists (judge names are the real roster; shares are synthetic)."""
from style import *
import numpy as np
def main():
    rows, ph = load("fig_labels.csv"); judges = judge_order({r["judge"] for r in rows})
    fig, axes = plt.subplots(1, 2, figsize=(W2, 13.2 * CM), sharey=True)
    ramp = ["#d9d9d9", "#aeaeae", "#808080", "#505050", "#1e1e1e"]
    for ax, t, labs in zip(axes, ["coherence", "factuality"], [["1", "2", "3", "4", "5"], ["accurate", "inaccurate"]]):
        ax.set_title(TASK_LABEL[t], pad=6); left = np.zeros(len(judges)); cols = ramp if t == "coherence" else ["#d9d9d9", "#505050"]; hs = ["", ""] if t == "factuality" else [""] * 5
        if t == "factuality": hs = ["", "////"]
        for lab, c, h in zip(labs, cols, hs):
            v = np.array([next(r["share"] for r in rows if r["judge"] == j and r["task"] == t and r["label"] == lab) for j in judges])
            ax.barh(range(len(judges)), v, left=left, color=c, edgecolor="white" if not h else "#d9d9d9", hatch=h, lw=.4, label=lab, height=.78); left += v
        ax.set_xlim(0, 1); ax.grid(axis="y", visible=False); ax.set_xlabel("share of outputs"); ax.legend(ncol=len(labs), loc="upper center", bbox_to_anchor=(0.5, -0.07))
    axes[0].set_yticks(range(len(judges))); axes[0].set_yticklabels([short(j) for j in judges]); axes[0].set_ylim(len(judges) - .4, -.6)
    fig.subplots_adjust(left=0.24, right=0.98, top=0.96, bottom=0.13, wspace=0.08)
    save(fig, "FigA6_label_distributions", ph)
if __name__ == "__main__": main()
