"""Table 3. Threshold tests per task: a post hoc sensitivity analysis, since the 0.02 threshold and Holm plan were fixed after the
first judge's results and the tiers in this revision (referee decisions R1, R2).
Claim: coherence robust, factuality vendor-sensitive, preference and relevance fragile.
Source: fig_wild_loo, fig_parser_pooled, fig_loo_detail, fig_cr2_balanced (CR2 with Bell-McCaffrey df, added in revision R1b). Tiers, with vendor deletion inside the definition:
  robust           Holm rejects -0.02 (one-sided) under CR1, CR2, the wild bootstrap and the drop-unparseable policy, and in every
                   leave-one-vendor-out fit that removes at least one of the task's judges;
  vendor-sensitive the four tests reject and every leave-out mean stays beyond -0.02, but at least one leave-out fit retains;
  fragile          any of the four tests retains, or a leave-out mean does not stay beyond -0.02.
Leave-one-vendor-out is shown as k/m over deletions that remove at least one judge. Relevance carries a double dagger: its
balanced estimate assumes equal repeat ceilings at A and B, which Wave A did not measure. Bold marks only the tier.
Wave B column omitted; Fig 11 carries Wave B.
Interval: one-sided 95% upper bound shown as the 90% two-sided t interval so that it agrees with the one-sided test."""
from style import *
from scipy import stats
def main():
    wl = read_csv(GEN / "fig_wild_loo.csv"); pp = {(r["contrast"], r["policy"]): r for r in read_csv(GEN / "fig_parser_pooled.csv")}
    loo = read_csv(GEN / "fig_loo_detail.csv"); cr2 = {r["contrast"]: r for r in read_csv(GEN / "fig_cr2_balanced.csv")}
    lines = [TABLE_NOTE, "\\begin{tabular}{@{}l S[table-format=-1.3] c S[table-format=1.4] S[table-format=1.4] S[table-format=1.4] S[table-format=1.4] c l@{}}", "\\toprule",
             "\\shortstack[l]{Task\\\\(judges)} & {\\shortstack{Mean\\\\$\\Delta$JSS}} & \\shortstack{90\\% CI\\\\(CR1)} & {$p$ CR1} & {$p$ CR2} & {$p$ wild} & {$p$ drop} & \\shortstack{Leave-out\\\\fits rejecting} & Tier \\\\",
             "\\midrule"]
    for c in ["coherence", "factuality", "preference", "relevance_bal"]:
        w = next(r for r in wl if r["contrast"] == c); prim = pp[(c, "primary")]; drop = pp[(c, "drop")]
        h = stats.t.ppf(0.95, w["n_vendors"] - 1) * w["se_cr1"]
        rs = [r for r in loo if r["contrast"] == c and r["n_judges_dropped"] > 0]; k = sum(1 for r in rs if r["holm_reject_sesoi"])
        tests = bool(prim["holm_reject_sesoi"]) and bool(w["holm_reject_sesoi_wild"]) and bool(drop["holm_reject_sesoi"]) and bool(cr2[c]["holm_reject_sesoi_cr2"])
        beyond = all(r["mean"] < -0.02 for r in rs)
        tier = "robust" if tests and k == len(rs) else ("\\shortstack[l]{vendor-\\\\sensitive}" if tests and beyond else "fragile")
        verdict = "\\textbf{" + tier + "}" + ("$^{\\ddagger}$" if c == "relevance_bal" else "")
        lines.append(f"{TASK_LABEL[c]} ({int(w['n_judges'])}) & {tex_num(w['mean'])} & [{tex_num(w['mean'] - h).replace('-', '$-$')}, {tex_num(w['mean'] + h).replace('-', '$-$')}] & "
                     f"{tex_p(prim['holm_adj_sesoi'])} & {tex_p(cr2[c]['holm_adj_sesoi_cr2'])} & {tex_p(w['holm_adj_sesoi_wild'])} & {tex_p(drop['holm_adj_sesoi'])} & {k}/{len(rs)} & {verdict} \\\\")
    # Sensitivity row (referee round 2): preference position-balanced as relevance is, from r2_analyses.py.
    # Its p values are Holm-adjusted in the four-task family with balanced preference in place of
    # original-order preference; the tier follows the same rule.
    pb = read_csv(GEN / "fig_pref_balanced.csv")[0]
    hb = stats.t.ppf(0.95, pb["n_vendors"] - 1) * pb["se_cr1"]
    tb = "robust" if pb["tier"] == "robust" else ("\\shortstack[l]{vendor-\\\\sensitive}" if pb["tier"] == "vendor-sensitive" else "fragile")
    tb = "\\textbf{" + tb + "}"
    lines += ["\\midrule",
              f"\\shortstack[l]{{preference,\\\\balanced$^{{\\S}}$ ({int(pb['n_judges'])})}} & {tex_num(pb['mean'])} & [{tex_num(pb['mean'] - hb).replace('-', '$-$')}, {tex_num(pb['mean'] + hb).replace('-', '$-$')}] & "
              f"{tex_p(pb['holm_adj_sesoi_cr1'])} & {tex_p(pb['holm_adj_sesoi_cr2'])} & {tex_p(pb['holm_adj_sesoi_wild'])} & {tex_p(pb['holm_adj_sesoi_drop'])} & {int(pb['loo_reject'])}/{int(pb['loo_fits'])} & {tb} \\\\"]
    lines += ["\\bottomrule", "\\end{tabular}", "",
              "% Caption note: p values are Holm-adjusted, one-sided tests that mean $\\Delta$JSS is no smaller than $-0.02$ (four-task family, position-balanced relevance).",
              "% Tiers as in the docstring; $\\ddagger$: conditional on equal repeat ceilings at the two candidate positions, unmeasured in Wave A."]
    write_table("Tab3_confirmatory", "\n".join(lines) + "\n")
    f = OUT_TABLES / "Tab3_confirmatory.tex"  # nine columns since CR2 was added: tighter padding than the shared 3.5pt
    f.write_text(f.read_text(encoding="utf-8").replace("\\tabcolsep}{3.5pt}", "\\tabcolsep}{2.4pt}", 1), encoding="utf-8")
if __name__ == "__main__": main()
