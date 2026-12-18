"""Fig A8. Judge accuracy ranks under template A and template B, per task, with the repeat baseline.
Claim: judges' accuracy ranks agree less between the two templates than between a template and its own repeat.
Source: fig_rank_stability.csv (rank_a, rank_b, acc_*_orig, acc_*_repeat). Kendall tau-b computed here; equals the RankStab* macros."""
from style import *
from scipy import stats
import numpy as np
def main():
    rows = read_csv(GEN / "fig_rank_stability.csv"); ven = vendor_of()
    fig, axes = plt.subplots(2, 2, figsize=(W2, 14.2 * CM), sharex=False)
    for ax, t in zip(axes.flat, TASKS):
        rs = [r for r in rows if r["task"] == t and r["rank_a"] is not None and r["rank_b"] is not None]
        n = max(max(r["rank_a"], r["rank_b"]) for r in rs);         ax.plot([0.5, n + .5], [0.5, n + .5], color=INK2, lw=.8)
        for r in rs: draw_point(ax, r["rank_a"], r["rank_b"], ven[r["judge"]], size=3.8)
        tau_ab = stats.kendalltau([r["rank_a"] for r in rs], [r["rank_b"] for r in rs])[0]
        # Repeats exist on original-order rows only, so the template-vs-repeat tau is set against the A-vs-B tau on the
        # same rows (acc_*_orig: rows where all four calls are usable), averaged over the two templates, as in
        # gap_analyses (macros RankStab*MatchTau, RankStab*RepTau). Accuracy over all rows of one template is not
        # comparable with accuracy on original-order rows: on relevance the correct passage is always at A there.
        ro = [r for r in rs if None not in (r["acc_a_orig"], r["acc_b_orig"], r["acc_a_repeat"], r["acc_b_repeat"])]
        tau_ab_o = stats.kendalltau([r["acc_a_orig"] for r in ro], [r["acc_b_orig"] for r in ro])[0]
        tau_rep = np.mean([stats.kendalltau([r[f"acc_{s}_orig"] for r in ro], [r[f"acc_{s}_repeat"] for r in ro])[0] for s in "ab"])
        ax.set_title(f"{TASK_LABEL[t]}\n\u03c4, A vs B: {tau_ab:.2f}\noriginal order: A vs B {tau_ab_o:.2f}, repeat {tau_rep:.2f}", pad=6, linespacing=1.2)
        ax.set_xlim(n + .5, 0.5); ax.set_ylim(n + .5, 0.5); ax.set_aspect("equal"); ax.set_xlabel("rank under template A"); ax.set_ylabel("rank under template B")
    vendor_legend(fig, ncol=5, bbox=(0.5, -0.005))
    fig.subplots_adjust(left=0.1, right=0.98, top=0.88, bottom=0.17, wspace=0.28, hspace=0.6)
    save(fig, "FigA8_rank_stability")
if __name__ == "__main__": main()
