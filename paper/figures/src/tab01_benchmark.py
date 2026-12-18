"""Table 1. The benchmark: items, rows, readable judges, best judge accuracy. Rater agreement is pending (ratings not yet received) and prints '--'.
Source: data/counts.json (dataset_v2), fig_delta_pooled.csv (judges), fig_rank_stability.csv (accuracy under template A).
Best heuristic column omitted: no regenerated CSV holds it."""
from style import *
import json
def main():
    c = json.load(open(DATA / "counts.json"))["dataset_v2"]; rk = read_csv(GEN / "fig_rank_stability.csv")
    pj = {pooled_task(r["task"]): r["n_judges"] for r in read_csv(GEN / "fig_delta_pooled.csv") if r["task"] in TASKS or r["task"].startswith("relevance, pos")}
    lines = [TABLE_NOTE, "\\begin{tabular}{@{}l S[table-format=3.0] S[table-format=3.0] S[table-format=2.0] l S[table-format=1.3] S[table-format=1.3] S[table-format=1.3]@{}}", "\\toprule",
             "Task & {Items} & {\\shortstack{Scored\\\\rows}} & {\\shortstack{Readable\\\\(of " + str(len(vendor_of())) + ")}} & \\shortstack[l]{Best judge,\\\\template A} & {Acc. A} & {Acc. B} & {\\shortstack{Rater\\\\agreement}} \\\\", "\\midrule"]
    for t in TASKS:
        rs = [r for r in rk if r["task"] == t and r["acc_a"] is not None]; b = max(rs, key=lambda r: r["acc_a"])
        lines.append(f"{TASK_LABEL[t]} & {c[t]['unique_items']} & {c[t]['rows']} & {int(pj[t])} & \\texttt{{{b['judge']}}} & {tex_num(b['acc_a'])} & {tex_num(b['acc_b'])} & {{--}} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "", "% Rater agreement pending the two raters' scores. Accuracy is the judge's accuracy against the item label under template A."]
    write_table("Tab1_benchmark", "\n".join(lines).replace("\\texttt{claude", "\\texttt{claude") + "\n")
if __name__ == "__main__": main()
