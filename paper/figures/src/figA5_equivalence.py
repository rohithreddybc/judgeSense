"""Fig A5 (pending ratings). Equivalence ratings of paraphrase pairs and decoys, ink and grey with hatching.
Claim: raters separate true paraphrases from decoys. Source: fig_equivalence.csv (kind, rating, share, n_ratings, n_raters). PLACEHOLDER until it exists."""
from style import *
import numpy as np
def main():
    rows, ph = load("fig_equivalence.csv")
    fig, ax = plt.subplots(figsize=(W1, 6.2 * CM)); w = 0.4
    for k, (kind, fc, hatch) in enumerate((("paraphrase", "#8c8c8c", ""), ("decoy", "white", "////"))):
        rs = sorted((r for r in rows if r["kind"] == kind), key=lambda r: r["rating"])
        ax.bar(np.array([r["rating"] for r in rs]) + (k - .5) * w, [r["share"] for r in rs], w * .92, color=fc, hatch=hatch, edgecolor=INK, lw=.6, label=kind)
    ax.set_xticks(range(1, 6)); ax.grid(axis="x", visible=False)
    ax.set_xlabel("rated equivalence (1 different, 5 same)"); ax.set_ylabel("share of ratings"); ax.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.2))
    n = rows[0].get("n_ratings"); m = rows[0].get("n_raters")
    if n: ax.text(0.02, 0.96, f"n = {int(n)} ratings, {int(m)} raters", transform=ax.transAxes, va="top", fontsize=7, color=INK2)
    fig.subplots_adjust(left=0.2, right=0.98, top=0.86, bottom=0.2)
    save(fig, "FigA5_equivalence", ph)
if __name__ == "__main__": main()
