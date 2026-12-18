"""Fig A3. Unparseable rate against the shift in DeltaJSS when unparseable pairs are dropped, per cell, 2 x 2 panels.
Claim: shifts are small and grow with the unparseable rate; they matter for preference and relevance, which sit near the threshold.
Source: fig_parser_cells.csv (shift = delta_drop - delta_primary). Cells at the origin are counted, not drawn."""
from style import *
def main():
    rows = read_csv(GEN / "fig_parser_cells.csv"); ven = vendor_of()
    fig, axes = plt.subplots(2, 2, figsize=(W2, 10.4 * CM), sharex=True, sharey=True)
    for ax, t in zip(axes.flat, TASKS):
        ax.set_title(TASK_LABEL[t], pad=6); ax.axhline(0, color=INK2, lw=.8); n0 = 0
        for y in (SESOI * -1, SESOI): ax.axhline(y, color=AXIS, lw=.6, ls=(0, (4, 2)))
        for r in rows:
            if r["task"] != t or r["delta_drop"] is None or r["delta_primary"] is None: continue
            sh = r["delta_drop"] - r["delta_primary"]
            if r["unparseable_rate_primary"] == 0 and abs(sh) < 1e-9: n0 += 1; continue
            draw_point(ax, r["unparseable_rate_primary"], sh, ven[r["judge"]], size=4.0)
        ax.text(0.97, 0.06, f"{n0} cells at the origin", transform=ax.transAxes, ha="right", fontsize=7, color=INK2)
    ax = axes[0, 0]; ax.text(0.01, 0.98, "±0.02", transform=ax.transAxes, ha="left", va="top", fontsize=7, color=INK2)
    for ax in axes[1]: ax.set_xlabel("unparseable rate (primary parser)")
    for ax in axes[:, 0]: ax.set_ylabel("ΔJSS(drop) − ΔJSS(primary)")
    vendor_legend(fig, ncol=5, bbox=(0.5, -0.005))
    fig.subplots_adjust(left=0.12, right=0.98, top=0.95, bottom=0.2, wspace=0.1, hspace=0.3)
    save(fig, "FigA3_parser_shift")
if __name__ == "__main__": main()
