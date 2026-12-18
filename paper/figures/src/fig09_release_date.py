"""Fig 9. Release date against mean DeltaJSS over the four tasks, for the 16 judges readable on all four (descriptive association).
Claim: later release goes with smaller loss; filled = vendor-verified date (RQ4). No fitted line (it would invite prediction).
Source: fig_release_delta.csv, fig_paired_judges.csv (the 16-judge set). Size ladder omitted: no size column in the regenerated CSVs."""
from style import *
import numpy as np, datetime as dt
from scipy import stats
def d(s):
    p = str(s).split("-"); return dt.date(int(p[0]), int(p[1]), int(p[2]) if len(p) > 2 else 15).toordinal()
def main():
    keep = {r["judge"] for r in read_csv(GEN / "fig_paired_judges.csv")}
    ven = vendor_of(); pts = []
    for r in read_csv(GEN / "fig_release_delta.csv"):
        if r["judge"] not in keep: continue
        v = [r[k] for k in ("delta_coherence", "delta_factuality", "delta_preference", "delta_relevance_position_balanced")]
        pts.append((d(r["release_date"]), float(np.mean(v)), r["judge"], str(r["vendor_verified"]).lower() == "yes"))
    x = np.array([p[0] for p in pts]); y = np.array([p[1] for p in pts]); vv = np.array([p[3] for p in pts])
    fig, ax = plt.subplots(figsize=(W2, 7.4 * CM))
    for xi, yi, j, ver in pts: draw_point(ax, xi, yi, ven[j], filled=ver, size=5.0)
    rho = stats.spearmanr(x, y)[0]; rv = stats.spearmanr(x[vv], y[vv])[0]
    lab = f"Spearman ρ = {rho:.2f} (n = {len(pts)})" + ("" if vv.all() else f"; verified dates only {rv:.2f} (n = {int(vv.sum())})")
    ax.text(0.98, 0.04, lab, transform=ax.transAxes, fontsize=7, color=INK2, ha="right")
    threshold_y(ax)
    ticks = [dt.date(yr, 1, 1).toordinal() for yr in (2024, 2025, 2026, 2027)]
    ax.set_xticks(ticks); ax.set_xticklabels(["2024", "2025", "2026", "2027"]); ax.set_xlim(ticks[0] + 100, ticks[-1] - 90)
    ax.set_xlabel("release date"); ax.set_ylabel("mean ΔJSS, four tasks"); ax.set_ylim(y.min() - 0.02, 0.02)
    vendor_legend(fig, ncol=5, bbox=(0.5, -0.01), vendors=vendors_in(keep), hollow=(False if vv.all() else "date not vendor-verified"))
    fig.subplots_adjust(left=0.12, right=0.93, top=0.97, bottom=0.3)
    save(fig, "Fig09_release_date")
if __name__ == "__main__": main()
