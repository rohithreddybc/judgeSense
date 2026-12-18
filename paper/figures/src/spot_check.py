"""Spot check: for each real-data figure, run its script with saving suppressed, collect every plotted coordinate from the axes,
and confirm that three values read from the source CSVs appear among them (tolerance 5e-4). Exit 1 on any miss.
Usage: python spot_check.py"""
import importlib, sys
import numpy as np
import style
from style import GEN, read_csv
CAP = {}
def fake_save(fig, name, placeholder=False):
    vals = []
    for ax in fig.axes:
        for l in ax.lines: vals += list(np.ravel(l.get_xdata()).astype(float)) + list(np.ravel(l.get_ydata()).astype(float))
        for c in ax.collections:
            for o in c.get_offsets(): vals += [float(o[0]), float(o[1])]
        for t in ax.texts:
            if hasattr(t, "xy"):
                vals += [float(t.xy[0]), float(t.xy[1])]
                if getattr(t, "xyann", None) is not None: vals += [float(t.xyann[0]), float(t.xyann[1])]
    CAP[name] = np.array([v for v in vals if np.isfinite(v)]); import matplotlib.pyplot as plt; plt.close(fig)
style.save = fake_save
def row(f, **k):
    return next(r for r in read_csv(GEN / f) if all(r[a] == b for a, b in k.items()))
def checks():
    c1 = row("fig_delta_cells.csv", judge="claude-haiku", task="coherence"); c2 = row("fig_delta_cells.csv", judge="gemini-flash", task="factuality"); c3 = row("fig_delta_cells.csv", judge="llama-4-scout", task="relevance")
    yield "Fig03_delta_by_judge", "fig03_delta_by_judge", [c1["delta"], c2["delta"], c3["delta"]]
    w = row("fig_wild_loo.csv", contrast="coherence"); pdrop = row("fig_parser_pooled.csv", contrast="preference", policy="drop"); no = row("fig_noopus_pooled.csv", row="Fact")
    yield "Fig04_pooled_robustness", "fig04_pooled_robustness", [w["mean"], pdrop["mean"], no["mean_no_opus"]]
    k = [row("fig_ceiling_cells.csv", judge=j, task=t) for j, t in (("claude-haiku", "coherence"), ("gemini-flash", "factuality"), ("claude-sonnet", "relevance"))]
    yield "Fig05_ceiling", "fig05_ceiling", [v for r in k for v in (r["ceiling"], r["delta_original_order"])]
    b = row("fig_binarized_coherence.csv", judge="claude-haiku"); pr = row("fig_paired_ratios.csv", numerator="coherence", denominator="factuality")
    yield "Fig06_coherence_scale", "fig06_coherence_scale", [b["five_point"], b["binarised"], pr["ratio_of_means"]]
    g = row("fig_relevance_order_gap.csv", judge="claude-haiku"); s1 = row("fig_swap_vs_delta.csv", judge="claude-sonnet", task="preference"); s2 = row("fig_swap_vs_delta.csv", judge="claude-haiku", task="relevance")
    yield "Fig07_position", "fig07_position", [g["delta_original_order"], s1["jss_both_orders"], s1["position_following"], s2["jss_both_orders"], s2["position_following"]]
    rd = [row("fig_release_delta.csv", judge=j) for j in [r["judge"] for r in read_csv(GEN / "fig_paired_judges.csv")[:3]]]
    yield "Fig09_release_date", "fig09_release_date", [float(np.mean([r[k] for k in ("delta_coherence", "delta_factuality", "delta_preference", "delta_relevance_position_balanced")])) for r in rd]
    i = row("fig_instability.csv", task="coherence"); i2 = row("fig_instability.csv", task="factuality")
    yield "Fig10_annotators", "fig10_annotators", [i["mean_rho_cross_vendor"], i["cross_ci_lo"], i2["mean_rho_same_vendor"]]
    l1 = row("fig_loo_detail.csv", vendor_left_out="alibaba", contrast="factuality"); l2 = row("fig_loo_detail.csv", vendor_left_out="meta", contrast="factuality"); l3 = row("fig_loo_detail.csv", vendor_left_out="mistral", contrast="coherence")
    yield "FigA2_loo_detail", "figA2_loo_detail", [l1["mean"], l2["mean"], l3["mean"]]
    p = [row("fig_parser_cells.csv", judge=j, task=t) for j, t in (("claude-haiku", "preference"), ("glm-5.2", "factuality"), ("gemini-flash", "relevance"))]
    yield "FigA3_parser_shift", "figA3_parser_shift", [v for r in p for v in (r["unparseable_rate_primary"], r["delta_drop"] - r["delta_primary"])]
    r1 = row("fig_rank_stability.csv", judge="claude-haiku", task="coherence"); r2 = row("fig_rank_stability.csv", judge="claude-opus-4-7", task="coherence")
    yield "FigA8_rank_stability", "figA8_rank_stability", [r1["rank_a"], r1["rank_b"], r2["rank_a"], r2["rank_b"]]
def main():
    miss = 0; n = 0
    for name, mod, expect in checks():
        importlib.import_module(mod).main(); v = CAP[name]
        for e in expect:
            n += 1; ok = bool(np.any(np.abs(v - e) < 5e-4))
            if not ok: miss += 1; print(f"MISS {name}: {e}")
        print(f"{name}: {len(expect)} values checked")
    print(f"{n - miss}/{n} match"); return 1 if miss else 0
if __name__ == "__main__": sys.exit(main())
