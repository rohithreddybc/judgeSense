"""Fig 7. (a) Relevance with the answer at A and at B per judge; (b, c) position-following against JSS.
Claim: candidate order shifts DeltaJSS for most judges; the position-following corner is occupied by one preference cell with 19 pairs (hollow).
Source: fig_relevance_order_gap.csv (delta_original_order, delta_swapped_order), fig_delta_cells.csv (readable), fig_swap_vs_delta.csv."""
from style import *
LOW_N = 30
def main():
    g = read_csv(GEN / "fig_relevance_order_gap.csv"); s = read_csv(GEN / "fig_swap_vs_delta.csv"); ven = vendor_of()
    rd = {r["judge"]: r["readable"] for r in read_csv(GEN / "fig_delta_cells.csv") if r["task"] == "relevance"}
    js = judge_order({r["judge"] for r in g}); gi = {r["judge"]: r for r in g}
    fig = plt.figure(figsize=(W2, 17.6 * CM))
    gs = fig.add_gridspec(2, 2, height_ratios=[2.3, 1], hspace=0.5, wspace=0.28, left=0.225, right=0.96, top=0.94, bottom=0.15)
    a = fig.add_subplot(gs[0, :]); a.set_title("Relevance, answer in position A and in position B", pad=11); a.text(-0.28, 1.05, "a", transform=a.transAxes, fontsize=8, fontweight="bold", va="bottom")
    for i, j in enumerate(js):
        r = gi[j]; col = VENDOR_STYLE[ven[j]][0]; col = col if col != "#F0E442" else "#c8bb00"; ok = bool(rd.get(j, True))
        a.plot([r["delta_original_order"], r["delta_swapped_order"]], [i, i], color=col, lw=1.0, zorder=2, alpha=1 if ok else .5)
        draw_point(a, r["delta_original_order"], i, ven[j], filled=ok, size=4.2)
        c, m = VENDOR_STYLE[ven[j]]
        a.plot([r["delta_swapped_order"]], [i], m, ms=3.2 * (1.45 if m == "*" else 1), mfc="white", mec=col, mew=0.9, zorder=4)
    threshold_x(a); a.set_xlim(-0.275, 0.03); a.set_xticks([-0.25, -0.2, -0.15, -0.1, -0.05, 0]); fix_zero_ticks(a, 2)
    a.set_yticks(range(len(js))); a.set_yticklabels([short(j) for j in js]); a.set_ylim(len(js) - .4, -.8); a.grid(axis="y", visible=False)
    a.set_xlabel("ΔJSS")
    h = [Line2D([0], [0], marker="o", ls="", mfc=INK2, mec=INK, ms=4.2, label="answer at A (filled)"), Line2D([0], [0], marker="o", ls="", mfc="white", mec=INK2, ms=3.4, mew=0.9, label="answer at B (small, open)")]
    a.legend(handles=h, loc="lower left", fontsize=7)
    for k, t in enumerate(["preference", "relevance"]):
        b = fig.add_subplot(gs[1, k]); b.set_title(TASK_LABEL[t], pad=6); panel_tag(b, "bc"[k], 1.12)
        for r in s:
            if r["task"] != t: continue
            low = r["n_pairs"] < LOW_N
            draw_point(b, r["jss_both_orders"], r["position_following"], ven[r["judge"]], filled=not low, size=3.8)
            if low: b.annotate(f"n = {int(r['n_pairs'])}", (r["jss_both_orders"], r["position_following"]), xytext=(-4, -3), textcoords="offset points", ha="right", va="top", fontsize=7)
        b.set_xlim(0.78, 1.01); b.set_ylim(-0.02, 1.0); b.set_xlabel("JSS across both orders")
        if k == 0: b.set_ylabel("share following position")
    vendor_legend(fig, ncol=5, bbox=(0.6, -0.005), hollow="n < 30 pairs, or not read")
    save(fig, "Fig07_position")
if __name__ == "__main__": main()
