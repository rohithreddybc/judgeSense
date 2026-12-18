"""Table 4. Positioning against prior work (differentiation by name; reviewer attack 17).
ONLY the JudgeSense row is filled from this paper. Other rows are classes of prior work whose cells and citations must come from the
literature step (prompt 08); they print 'tbd' so nothing unverified is asserted. Edit ROWS below, not the .tex."""
from style import *
ROWS = [("This paper", "yes", "yes", "yes", "25 judges, 8 vendors"),
        ("Agreement-rate studies of prompt sensitivity", "tbd", "tbd", "tbd", "tbd"),
        ("Judge-bias and robustness benchmarks", "tbd", "tbd", "tbd", "tbd"),
        ("Judge reliability under repeated sampling", "tbd", "tbd", "tbd", "tbd")]
def main():
    lines = [TABLE_NOTE, "\\begin{tabular}{@{}p{0.3\\linewidth} c c c l@{}}", "\\toprule",
             "Work & \\shortstack{Repeat\\\\baseline} & \\shortstack{Wordings\\\\checked} & \\shortstack{Several\\\\vendors} & Judges \\\\", "\\midrule"]
    lines += [" & ".join(r) + " \\\\" for r in ROWS] + ["\\bottomrule", "\\end{tabular}", "", "% Add \\citep{...} to each prior-work row after the literature step."]
    write_table("Tab4_positioning", "\n".join(lines) + "\n")
if __name__ == "__main__": main()
