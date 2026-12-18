"""Table 2. Notation. Static definitions; no data values."""
from style import *
# Notation of main.tex Section 4 (Eqs. 1-3), so that the table and the equations use one symbol per object.
ROWS = [("$j$, $t$", "a judge (model plus fixed decoding settings); a task: factuality, coherence, relevance or preference"),
        ("$I_t$", "the items of task $t$ that enter the cell's estimate"),
        ("$a_i$, $b_i$", "the two templates of item $i$'s instruction pair"),
        ("$D_t$", "the label set of task $t$"),
        ("$y_{jt}(i,s)$", "the label judge $j$ returns for item $i$ of task $t$ under template $s$"),
        ("$y'_{jt}(i,s)$", "the label returned when that call is issued again, unchanged"),
        ("$\\mathrm{JSS}_{\\text{para}}(j,t)$", "paraphrase agreement: share of items with the same label under both templates, Eq.~(\\ref{eq:jsspara})"),
        ("$\\mathrm{JSS}_{\\text{rep}}(j,t)$", "repeat ceiling: agreement of each template with its own repeat, averaged over the two templates, Eq.~(\\ref{eq:jssrep})"),
        ("$\\Delta\\mathrm{JSS}(j,t)$", "$\\mathrm{JSS}_{\\text{para}}-\\mathrm{JSS}_{\\text{rep}}$, the endpoint, Eq.~(\\ref{eq:delta}); negative when rewording costs agreement"),
        ("$0.02$", "practical threshold: the smallest $|\\Delta\\mathrm{JSS}|$ declared to matter"),
        ("$0.90$", "readability bar: a cell is read only if its repeat ceiling reaches it"),
        ("$G$", "the number of vendor clusters, 8 in Wave A"),
        ("CR1", "cluster-robust variance with vendors as clusters"), ]
def main():
    lines = [TABLE_NOTE, "\\begin{tabular}{@{}l p{0.78\\linewidth}@{}}", "\\toprule", "Symbol & Meaning \\\\", "\\midrule"]
    lines += [f"{a} & {b} \\\\" for a, b in ROWS] + ["\\bottomrule", "\\end{tabular}"]
    write_table("Tab2_notation", "\n".join(lines) + "\n")
if __name__ == "__main__": main()
