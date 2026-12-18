"""Fig 1 (merges old Fig 1 and Fig 2; schematic). (a) study design, (b) the endpoint.
Claim: the endpoint is paraphrase agreement minus repeat agreement on the identical prompt. Counts from data/counts.json and the roster CSV.
Colours: ink and grey only (vendor colours are reserved for vendors)."""
from style import *
import json
from matplotlib.patches import FancyBboxPatch
def box(ax, x, y, w, h, title, body="", fc="#f4f4f4", ec=AXIS, dashed=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.08", fc=fc, ec=ec, lw=0.8, ls="--" if dashed else "-"))
    ax.text(x + w / 2, y + h - 0.12, title, ha="center", va="top", fontsize=7, fontweight="bold")
    if body: ax.text(x + w / 2, y + h - 0.62, body, ha="center", va="top", fontsize=7, color=INK2, linespacing=1.25)
def arr(ax, x0, y0, x1, y1): ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=0.9, mutation_scale=7, shrinkA=0, shrinkB=0))
def main():
    c = json.load(open(DATA / "counts.json"))["dataset_v2"]; nj = len(vendor_of()); nv = len(set(vendor_of().values()))
    fig = plt.figure(figsize=(W2, 8.2 * CM)); ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off"); ax.set_xlim(0, 13.1); ax.set_ylim(0, 8.2)
    ax.text(0.05, 8.0, "a", fontsize=8, fontweight="bold", va="top")
    items = "\n".join(f"{TASK_LABEL[t]} {c[t]['unique_items']}" for t in TASKS)
    box(ax, 0.3, 4.9, 2.6, 2.7, "Corpora", "one human-\nlabelled corpus\nper task")
    box(ax, 3.4, 4.9, 2.6, 2.7, "Items", items)
    box(ax, 6.5, 4.9, 2.8, 2.7, "Templates", "five per task;\neach item gets\ntwo of the same\nmeaning")
    box(ax, 9.8, 6.0, 3.1, 1.6, "Wave A", f"{nj} judges,\n{nv} vendors")
    box(ax, 9.8, 4.5, 3.1, 1.2, "Wave B (re-test)", "local judges", dashed=True)
    arr(ax, 2.9, 6.25, 3.4, 6.25); arr(ax, 6.0, 6.25, 6.5, 6.25); arr(ax, 9.3, 6.8, 9.8, 6.8); arr(ax, 9.3, 5.4, 9.8, 5.1)
    ax.text(0.05, 3.75, "b", fontsize=8, fontweight="bold", va="top")
    # Both templates are repeated (main.tex Eq. 2): the ceiling is the mean of the A-A and B-B agreements.
    xs = [0.3, 2.75, 5.2, 7.65]; labs = ["wording A", "wording A,\nrun again", "wording B", "wording B,\nrun again"]
    for x, t in zip(xs, labs):
        ax.add_patch(FancyBboxPatch((x, 2.5), 2.3, 0.95, boxstyle="round,pad=0,rounding_size=0.06", fc="white", ec=INK, lw=0.8))
        ax.text(x + 1.15, 2.975, t, ha="center", va="center", fontsize=7, linespacing=1.1)
        ax.add_patch(plt.Circle((x + 1.15, 1.95), 0.2, fc=INK2, ec=INK, lw=0.5)); arr(ax, x + 1.15, 2.5, x + 1.15, 2.17)
    ax.text(10.3, 2.975, "same item, same\njudge, label per run", fontsize=7, color=INK2, va="center", linespacing=1.15)
    # repeat bracket A vs A again; paraphrase bracket A vs B
    cA, cA2, cB, cB2 = (x + 1.15 for x in xs)
    for l, r in ((cA, cA2), (cB, cB2)):
        ax.plot([l, l, r, r], [1.75, 1.45, 1.45, 1.75], color=INK, lw=1.0, ls=(0, (3, 2)))
        ax.text((l + r) / 2, 1.3, "repeat agreement", ha="center", va="top", fontsize=7)
    ax.plot([cA, cA, cB, cB], [1.75, 0.75, 0.75, 1.75], color=INK, lw=1.0)
    ax.text((cA + cB) / 2, 0.6, "paraphrase agreement", ha="center", va="top", fontsize=7)
    ax.text(12.9, 0.35, "ΔJSS = paraphrase − mean repeat agreement", fontsize=7, fontweight="bold", ha="right", va="center")
    save(fig, "Fig01_design")
if __name__ == "__main__": main()
