"""Shared visual system for every JudgeSense exhibit.

One palette (dataviz skill reference palette, validated: no check fails; four
light slots sit under 3:1 contrast, so every mark is also given a vendor-specific
marker shape and a dark edge), one font family, one judge order, one task order,
and one drawing of the DeltaJSS threshold. Exhibit scripts import from here and
never choose a colour, size or order themselves.

Inputs are only the regenerated CSVs in paper/generated/figures (GEN). Exhibits
that wait on Wave B read a CSV of the same name and schema; if it is absent the
loader builds a synthetic table (placeholders.py) and the figure is watermarked
PLACEHOLDER. Drop the real CSV in GEN and rerun: no edit to any script.
"""
from __future__ import annotations
import csv, os
from pathlib import Path
import matplotlib
import matplotlib.text
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]                                   # judgeSense/
PROJECT = REPO.parent                                    # Project/
GEN = Path(os.environ.get("JS_GEN", REPO / "paper" / "generated" / "figures"))
GEN_TEX = GEN.parent                                     # paper/generated
DATA = REPO / "data"
OUT = Path(os.environ.get("JS_OUT", PROJECT / "judgeSense-paper" / "paper" / "springer" / "figures"))
OUT_TABLES = Path(os.environ.get("JS_OUT_TABLES", PROJECT / "judgeSense-paper" / "paper" / "springer" / "tables"))

# ---- sizes (sn-jnl text block is 13.1 cm; half width 6.4 cm; minimum text 7 pt at final size) ---
CM = 1 / 2.54
W1, W2 = 6.4 * CM, 13.1 * CM          # half and full sn-jnl text block (31pc = 13.1 cm); no scaling in LaTeX
MAX_H = 23.4 * CM

# ---- colour ----------------------------------------------------------------
INK, INK2, GRID, AXIS = "#191919", "#555555", "#e7e7e7", "#c2c2c2"
THRESH = "#191919"        # the -0.02 line: ink, dashed, labelled in every panel (survives greyscale by dash + label)
VENDORS = ["anthropic", "google", "meta", "mistral", "alibaba", "deepseek", "zhipu", "moonshot"]
VENDOR_LABEL = {"anthropic": "Anthropic", "google": "Google", "meta": "Meta", "mistral": "Mistral",
                "alibaba": "Alibaba", "deepseek": "DeepSeek", "zhipu": "Zhipu", "moonshot": "Moonshot"}
# fixed: vendor -> (colour, marker). Okabe-Ito (colour-blind safe); a distinct marker per vendor
# so identity survives greyscale and deuteranopia. Pairwise checks: src/colour_check.py.
_VC = ["#0072B2", "#E69F00", "#009E73", "#F0E442", "#CC79A7", "#56B4E9", "#D55E00", "#000000"]
_VM = ["o", "s", "^", "D", "h", "P", "X", "*"]
VENDOR_STYLE = {v: (c, m) for v, c, m in zip(VENDORS, _VC, _VM)}
EDGE = "#1a1a1a"

def short(j):
    """Display name of a judge (slug kept: it is the identifier in the released logs)."""
    return j

TASKS = ["coherence", "factuality", "preference", "relevance"]
TASK_LABEL = {"coherence": "Coherence", "factuality": "Factuality", "preference": "Preference",
              "relevance": "Relevance", "relevance_bal": "Relevance"}
TASK_ALIAS = {"relevance_bal": "relevance", "relevance, position-balanced": "relevance"}

SESOI = -0.02             # smallest effect of interest on DeltaJSS
READ_BAR = 0.90           # readability bar on the repeat ceiling

def setup():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "axes.labelcolor": INK2,
        "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
        "xtick.major.width": 0.5, "ytick.major.width": 0.5,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.4, "axes.axisbelow": True,
        "lines.linewidth": 1.0, "lines.markersize": 4.2,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "savefig.dpi": 300, "figure.dpi": 150, "legend.frameon": False,
        "axes.titleweight": "bold", "axes.titlelocation": "left",
    })
setup()

# ---- data ------------------------------------------------------------------
def _num(v):
    if v is None: return None
    s = v.strip()
    if s == "": return None
    try: return float(s)
    except ValueError:
        return {"true": True, "false": False}.get(s.lower(), s)

def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return [{k: _num(v) for k, v in r.items()} for r in csv.DictReader(f)]

def load(name):
    """(rows, is_placeholder). Real CSV in GEN wins; otherwise synthetic rows of the same schema."""
    p = GEN / name
    if p.exists():
        return read_csv(p), False
    from placeholders import make
    return make(name), True

_ROSTER = None
def vendor_of():
    global _ROSTER
    if _ROSTER is None:
        _ROSTER = {r["judge"]: r["vendor"] for r in read_csv(GEN / "fig_vendor_roster.csv")}
    return _ROSTER

def judge_order(judges=None):
    """Fixed order everywhere: vendor order, then judge name."""
    ven = vendor_of()
    js = sorted(ven if judges is None else set(judges), key=lambda j: (VENDORS.index(ven[j]), j))
    return js

# ---- drawing helpers -------------------------------------------------------
def vstyle(vendor):
    return VENDOR_STYLE[vendor]

def draw_point(ax, x, y, vendor, filled=True, size=4.4, zorder=4, **kw):
    c, m = VENDOR_STYLE[vendor]
    size = size * (1.45 if m == "*" else 1.0)
    ax.plot([x], [y], m, ms=size, mfc=c if filled else "white", mec=EDGE if filled else (c if c not in ("#F0E442",) else "#8a7f00"),
            mew=0.5 if filled else 0.9, zorder=zorder, **kw)

def threshold_x(ax, label=True, lw=0.9):
    """DeltaJSS = -0.02 on a horizontal DeltaJSS axis, plus the zero line."""
    ax.axvline(0, color=INK2, lw=0.7, zorder=1)
    ax.axvline(SESOI, color=THRESH, lw=lw, ls=(0, (4, 2)), zorder=2)
    if label:
        ax.text(SESOI, 1.005, "−0.02", color=THRESH, transform=ax.get_xaxis_transform(),
                ha="center", va="bottom", fontsize=7)

def threshold_y(ax, label=True, lw=0.9):
    ax.axhline(0, color=INK2, lw=0.7, zorder=1)
    ax.axhline(SESOI, color=THRESH, lw=lw, ls=(0, (4, 2)), zorder=2)
    if label:
        ax.text(1.005, SESOI, "−0.02", color=THRESH, transform=ax.get_yaxis_transform(),
                ha="left", va="center", fontsize=7)

def direction_arrow(ax, text, side="left", y=-0.2, x0=0.5, length=0.28):
    """Arrow under a DeltaJSS axis: which way is worse. Axes-fraction coordinates."""
    d = -1 if side == "left" else 1
    ax.annotate("", xy=(x0 + d * length, y), xytext=(x0, y), xycoords="axes fraction",
                arrowprops=dict(arrowstyle="-|>", color=INK2, lw=0.8, mutation_scale=6), annotation_clip=False)
    ax.text(x0 + d * length * 0.5, y - 0.025, text, transform=ax.transAxes, ha="center", va="top",
            fontsize=7, color=INK2)

def vendor_legend(fig_or_ax, ncol=8, loc="lower center", bbox=(0.5, -0.01), vendors=VENDORS, hollow=False):
    hs = [Line2D([0], [0], marker=VENDOR_STYLE[v][1], ls="", ms=4.5 * (1.45 if VENDOR_STYLE[v][1] == "*" else 1), mfc=VENDOR_STYLE[v][0],
                 mec=EDGE, mew=0.5, label=VENDOR_LABEL[v]) for v in vendors]
    if hollow:
        hs.append(Line2D([0], [0], marker="o", ls="", ms=4.5, mfc="white", mec=INK2, mew=0.9, label=hollow))
    return fig_or_ax.legend(handles=hs, ncol=ncol, loc=loc, bbox_to_anchor=bbox, handletextpad=0.1,
                            columnspacing=0.9, borderaxespad=0)

def panel_tag(ax, tag, dy=1.06):
    ax.text(-0.02, dy, tag, transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom", ha="left")

def watermark(fig):
    fig.text(0.5, 0.5, "PLACEHOLDER", fontsize=46, color="#b0b0b0", alpha=0.35, rotation=28,
             ha="center", va="center", fontweight="bold", zorder=100)
    fig.text(0.995, 0.995, "synthetic data, not results", fontsize=7, color="#8a8a8a", ha="right", va="top")

def save(fig, name, placeholder=False):
    OUT.mkdir(parents=True, exist_ok=True)
    if placeholder:
        watermark(fig)
    w, h = fig.get_size_inches()
    assert h <= MAX_H + 1e-6, f"{name}: height {h/CM:.1f} cm exceeds 23.4 cm"
    assert min(abs(w - W1), abs(w - W2)) < 1e-3, f"{name}: width {w/CM:.2f} cm is neither 6.4 nor 13.1 cm"
    fig.canvas.draw()
    small = sorted({(t.get_text()[:30], round(t.get_fontsize(), 1)) for t in fig.findobj(matplotlib.text.Text)
                    if t.get_visible() and t.get_text().strip() and t.get_fontsize() < 6.99})
    assert not small, f"{name}: text under 7 pt: {small[:5]}"
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=200)
    plt.close(fig)
    print(f"wrote {OUT / (name + '.pdf')}" + ("  [PLACEHOLDER]" if placeholder else ""))

def pooled_task(t):
    return TASK_ALIAS.get(t, t)

# ---- tables ----------------------------------------------------------------
def tex_num(x, nd=3):
    """siunitx-ready signed decimal; braces keep non-numeric text inside an S column."""
    if x is None: return "{--}"
    return f"{x:.{nd}f}".replace("-", "-")

def tex_p(p):
    """Four decimals keep 0.0502 distinguishable from 0.05 (the decision threshold)."""
    if p is None: return "{--}"
    return "{$<$0.0001}" if p < 0.0001 else f"{p:.4f}"

def write_table(name, tex):
    tex = tex.replace("\\begin{tabular}", "{\\footnotesize\\setlength{\\tabcolsep}{3.5pt}\n\\begin{tabular}", 1).replace("\\end{tabular}", "\\end{tabular}}", 1)
    OUT_TABLES.mkdir(parents=True, exist_ok=True)
    (OUT_TABLES / f"{name}.tex").write_text(tex, encoding="utf-8")
    print(f"wrote {OUT_TABLES / (name + '.tex')}")

TABLE_NOTE = ("% Requires: \\usepackage{booktabs,siunitx}  and  \\sisetup{detect-all, table-align-text-post=false}\n"
              "% Generated by paper/figures/src; do not edit by hand. Caption and label belong in main.tex.\n")

def vendors_in(judges):
    ven = vendor_of(); return [v for v in VENDORS if any(ven[j] == v for j in judges)]

def span_label(fig, ax_list, text, y=0.0, dy=0.0):
    """One shared x label centred under a list of axes (figure coordinates)."""
    x0 = min(a.get_position().x0 for a in ax_list); x1 = max(a.get_position().x1 for a in ax_list)
    fig.text((x0 + x1) / 2, y, text, ha="center", va="bottom", fontsize=7, color=INK2)

def fix_zero_ticks(ax, nd=2):
    from matplotlib.ticker import FuncFormatter
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: "0" if abs(x) < 1e-9 else f"{x:.{nd}f}"))
