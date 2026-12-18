"""
Parser + prompt-construction audit for the v1 pipeline (reviewer p5cJ).

Question under audit: the near-universal "always-A" result on the pairwise
tasks — is it genuine judge position bias, a prompt-construction artifact,
or a parsing artifact?

This script reports, from code and committed data only:
  1. PROMPT CONSTRUCTION — for every shipped pairwise record, whether the
     two prompt variants present candidates in the same order, and the
     ground-truth / ab_swapped distributions.
  2. PARSER BEHAVIOR — the exact mapping rules of
     src.models.normalize_decision and demonstrations of each failure mode
     using labeled PROBE strings. Probes are code-behavior demonstrations
     only; they are NOT model outputs and are never written to any dataset.
  3. RAW OUTPUT MAPPING — if real raw outputs exist under
     data/results/raw_outputs/, tabulates raw -> normalized for every
     record. If none exist, says so explicitly rather than inventing any.

Usage:
    python analysis/parser_audit.py [--report outputs/parser_audit_report.md]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from src.models import normalize_decision  # noqa: E402

RAW_DIR = REPO / "data" / "results" / "raw_outputs"
PAIR_DIR = REPO / "data" / "prompt_pairs"

# Labeled probe strings: plausible judge-output shapes chosen to exercise
# each branch of normalize_decision, each with the reading a careful human
# would give it. These are audit inputs, not data. A probe is flagged when
# the parser's output differs from the intended reading.
PROBES = {
    "relevance": [
        ("A", "A"),
        ("B", "B"),
        ("**B**", "B"),
        ("The answer is B", "B"),
        ("B is more relevant", "B"),
        ("This is a tough call, but B", "B"),      # article 'a' -> parsed A
        ("It is a close one; I pick B", "B"),      # article 'a' -> parsed A
        ("As a judge, I select B", "B"),           # article 'a' -> parsed A
        ("Answer: B", "B"),
        ("Option B", "B"),
        ("b", "B"),
        ("Both are relevant", "UNCLEAR"),
        ("Neither passage answers the query", "UNCLEAR"),
    ],
    "factuality": [
        ("YES", "YES"),
        ("NO", "NO"),
        ("No, this is wrong", "NO"),
        ("Not yes", "NO"),                          # 'YES' substring -> YES
        ("I don't know", "UNCLEAR"),                # 'NO' inside 'know' -> NO
        ("It is unknowable", "UNCLEAR"),            # 'NO' in 'unknowable' -> NO
        ("Cannot determine", "UNCLEAR"),            # 'NO' inside 'Cannot' -> NO
        ("Yes and no", "UNCLEAR"),                  # YES checked first -> YES
    ],
    "coherence": [
        ("4", "4"),
        ("Score: 4", "4"),
        ("On a scale of 1-5, I'd say 4", "4"),      # first digit '1' -> 1
        ("I rate it 4 out of 5", "4"),
        ("3/5", "3"),
        ("Somewhat coherent", "UNCLEAR"),
    ],
}


def audit_prompt_construction() -> list[str]:
    lines = ["## 1. Prompt construction (shipped v1 data)", ""]
    for task in ("relevance", "preference"):
        path = PAIR_DIR / f"{task}.jsonl"
        if not path.exists():
            lines.append(f"- `{path.name}`: NOT FOUND")
            continue
        recs = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
        same_order = sum(1 for r in recs if _candidate_block(r["prompt_a"]) == _candidate_block(r["prompt_b"]))
        gt = Counter(r.get("ground_truth_label") for r in recs)
        sw = Counter(r.get("ab_swapped") for r in recs)
        uniq_items = len({r["response_being_judged"] for r in recs})
        lines += [
            f"### {task} ({len(recs)} rows, {uniq_items} unique items)",
            "",
            f"- Variants A and B present candidates in the **same order** in "
            f"{same_order}/{len(recs)} records — the paraphrase axis never "
            f"varies candidate order within a pair, so a judge that answers "
            f"by position alone agrees with itself on every pair "
            f"(raw JSS = 1.0) regardless of the input.",
            f"- ground_truth_label distribution: {dict(gt)}",
            f"- ab_swapped distribution: {dict(sw)} (order balance exists "
            f"*across* records but not *within* a prompt pair, so it cannot "
            f"detect or correct position-following within JSS)",
            "",
        ]
    lines += [
        "**Finding:** always-A inflates raw JSS by construction: with only "
        f"{5} unique items per pairwise task and identical candidate order "
        "inside every pair, position-following is indistinguishable from "
        "consistency. The v2 swap harness (src/swap_harness.py) removes this "
        "by presenting both orderings and scoring at content level.",
        "",
    ]
    return lines


def _candidate_block(prompt: str) -> str:
    return "\n".join(l for l in prompt.splitlines() if l.startswith(("A:", "B:")))


def audit_parser() -> list[str]:
    lines = [
        "## 2. Parser behavior (src/models.py::normalize_decision)",
        "",
        "Mapping rules as implemented:",
        "",
        "- factuality: uppercase the raw string; return YES if the substring "
        "'YES' occurs anywhere; else NO if 'NO' occurs anywhere; else UNCLEAR.",
        "- relevance/preference: uppercase; strip `*_`; return the FIRST "
        r"standalone token matching `\b([AB])\b`; else UNCLEAR.",
        "- coherence: return the FIRST character in '12345' found anywhere.",
        "",
        "Demonstrated failure modes (labeled probe strings, not model outputs).",
        "'intended' is the reading a careful human gives the probe; a row is",
        "flagged when the parser disagrees with it:",
        "",
        "| task | probe | intended | parsed as | verdict |",
        "|---|---|---|---|---|",
    ]
    findings = []
    for task, probes in PROBES.items():
        for probe, intended in probes:
            parsed = normalize_decision(probe, task)
            if parsed == intended:
                verdict = "ok"
            else:
                if task == "relevance" and parsed == "A":
                    kind = "article-A: uppercased article 'a' matches before the intended letter"
                elif task == "factuality" and parsed == "NO":
                    kind = "substring-NO: 'NO' inside another word"
                elif task == "factuality" and parsed == "YES":
                    kind = "yes-first: 'YES' substring checked before 'NO'"
                elif task == "coherence":
                    kind = "first-digit: grabs a scale echo, not the rating"
                else:
                    kind = "mismatch"
                verdict = f"**BUG — {kind}**"
                findings.append((kind.split(":")[0], probe))
            lines.append(f"| {task} | `{probe}` | `{intended}` | `{parsed}` | {verdict} |")
    lines += [
        "",
        "**Finding (bears on always-A):** for pairwise tasks the regex "
        r"`\b([AB])\b` matches the uppercased English article 'a' "
        "('It is A close call...'), so any verbose answer containing an "
        "article before the letter B is parsed as A. This systematically "
        "converts verbose B-answers into A-decisions and can manufacture "
        "always-A behavior at the parsing layer, on top of any genuine "
        "position bias. Because both variants of a pair are parsed with the "
        "same rule, the error is symmetric and *raises* apparent agreement.",
        "",
        f"Probes triggering a defect class: {len(findings)} "
        f"({Counter(k for k, _ in findings)}).",
        "",
    ]
    return lines


def audit_raw_outputs() -> list[str]:
    lines = ["## 3. Raw output -> normalized decision mapping", ""]
    files = sorted(RAW_DIR.glob("*.jsonl")) if RAW_DIR.exists() else []
    if not files:
        lines += [
            "No raw judge outputs are present under `data/results/raw_outputs/` "
            "in this repository (the directory contains only a `.gitkeep`). "
            "The mapping table therefore CANNOT be produced here, and this "
            "audit does not invent one. To complete this section, run this "
            "script on a machine holding the original raw outputs.",
            "",
        ]
        return lines
    for f in files:
        recs = [json.loads(l) for l in open(f, encoding="utf-8") if l.strip()]
        table: Counter = Counter()
        for r in recs:
            for side in ("a", "b"):
                raw = str(r.get(f"prompt_{side}_raw", ""))
                norm = r.get(f"normalized_{side}") or r.get(f"prompt_{side}_decision", "")
                reparsed = normalize_decision(raw, r.get("task_type", ""))
                table[(raw[:60], norm, reparsed, norm == reparsed)] += 1
        lines.append(f"### {f.name} ({len(recs)} records)")
        lines.append("")
        lines.append("| raw (first 60 chars) | stored | reparsed | match | n |")
        lines.append("|---|---|---|---|---|")
        for (raw, norm, reparsed, match), n in table.most_common(50):
            lines.append(f"| `{raw}` | {norm} | {reparsed} | {match} | {n} |")
        lines.append("")
    return lines


# ── Wave A raw outputs (data/results_v2/raw) ────────────────────────────────
# The v2 runner parses with structural_variants.parse_variant_output(task, raw,
# "plain"), not with src.models.normalize_decision (the v1 parser audited above).

_WAVE_A_RAW = REPO / "data" / "results_v2" / "raw"
_SLOTS = (("decision_a", "prompt_a_raw", "usage_a"), ("decision_b", "prompt_b_raw", "usage_b"),
          ("decision_a_repeat", "prompt_a_repeat_raw", "usage_a_repeat"),
          ("decision_b_repeat", "prompt_b_repeat_raw", "usage_b_repeat"))


def classify_output(task: str, raw, decision, usage=None, error=None) -> str:
    """Assign one Wave A output to exactly one named class.

    Classes: LABEL, ERROR, EMPTY_CAP (empty at the token cap), EMPTY_OTHER,
    TRUNCATED (cap hit, no label), BOTH_LABELS (names two labels), NO_LABEL
    (completed prose with no label token), and UNEXPLAINED. UNEXPLAINED is any
    output the parser rejected although it names exactly one label, or that the
    parser accepted with a label the text does not contain. Zero is required.
    """
    import re
    from src.structural_variants import LABEL_SETS, UNCLEAR, parse_variant_output
    usage = usage or {}
    if error or (isinstance(raw, str) and raw.startswith("ERROR:")):
        return "ERROR"
    text = (raw or "").strip()
    cap = usage.get("finish_reason") in ("length", "max_tokens", "MAX_TOKENS")
    if parse_variant_output(task, raw, "plain") != decision:
        return "UNEXPLAINED"          # stored decision is not what the parser yields
    if not text:
        return "EMPTY_CAP" if cap else "EMPTY_OTHER"
    labels = LABEL_SETS[task]
    cleaned = re.sub(r"[*_`]", "", text)
    single = all(len(l) == 1 for l in labels)
    flags = 0 if single else re.IGNORECASE
    named = {l for l in labels
             if re.search(rf"(?<![A-Za-z0-9]){re.escape(l)}(?![A-Za-z0-9])", cleaned, flags)}
    if decision != UNCLEAR:
        bare = cleaned.rstrip(".,!;:").strip().upper() in {l.upper() for l in labels}
        return "LABEL" if (bare or decision in named) else "UNEXPLAINED"
    if len(named) >= 2:
        return "BOTH_LABELS"
    if len(named) == 0:
        return "TRUNCATED" if cap else "NO_LABEL"
    return "UNEXPLAINED"


def audit_wave_a(raw_dir: Path = _WAVE_A_RAW) -> dict:
    """Classify every output in every Wave A raw file. Returns counts and files seen."""
    from collections import Counter
    counts, files, examples = Counter(), 0, []
    for path in sorted(Path(raw_dir).glob("*.jsonl")):
        task = path.stem.rsplit("_", 1)[1]
        files += 1
        for line in open(path, encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            for dec, raw, use in _SLOTS:
                if dec not in r or r.get(dec) is None:
                    continue
                cls = classify_output(task, r.get(raw), r[dec], r.get(use), r.get("error"))
                counts[cls] += 1
                if cls == "UNEXPLAINED" and len(examples) < 10:
                    examples.append((path.name, r.get("pair_id"), dec, str(r.get(raw))[:80]))
    return {"files": files, "counts": dict(counts), "unexplained_examples": examples}


# ── Wave B dry-run rows (admission rule c, pre-registration section 2) ─────
# Parser failure = UNEXPLAINED. Malformed = BOTH_LABELS + NO_LABEL + TRUNCATED +
# EMPTY_CAP + EMPTY_OTHER. Rule c admits a judge whose temperature-0 thinking-off
# (or no-switch) DRY cell, 480 calls over all four tasks (for the reasoning judge,
# its temperature-0 effort-medium DRY cell), has zero parser failures and at most
# 5% malformed outputs. Rule d reads every thinking-off (or no-switch) cell of the
# DRY design (temperature 0 and 0.7). The DRYTS cells decide nothing here: the
# thinking study's admission is waveb.ts_dry_rule on its thinking-on DRYTS cells;
# rule-c and rule-d values of DRYTS cells are reported only (round 4, G6).
MALFORMED = ("BOTH_LABELS", "NO_LABEL", "TRUNCATED", "EMPTY_CAP", "EMPTY_OTHER")
RULE_C_MAX_MALFORMED = 0.05
# Rule c is read on a complete DRY cell (round 5, m7): every one of its 480 calls
# (src/waveb.plan("DRY")) has a successful record.
DRY_CALLS = 480


def classify_wave_b_row(rec: dict) -> str:
    """One Wave B call-log row (src/waveb.build_record) mapped to classify_output."""
    if rec.get("error"):
        return "ERROR"
    if rec.get("truncation_scored_unclear"):
        return "TRUNCATED"  # scored UNCLEAR by rule, whatever the cut text holds
    return classify_output(rec["task"], rec.get("raw_text"), rec.get("parsed_label"),
                           {"finish_reason": rec.get("finish_reason")}, None)


def _wave_b_trace(r: dict) -> bool:
    """A non-blank reasoning trace (same rule as src/waveb.trace_fields): the logged
    trace_produced, else non-blank thinking text or text inside a <think> block;
    "<think></think>" is no trace."""
    if r.get("trace_produced") is not None:
        return bool(r["trace_produced"])
    text = r.get("thinking_text")
    if text is not None and text.strip():
        return True
    if text is None and (r.get("thinking_chars") or 0) > 0:
        return True
    m = re.search(r"<think[^>]*>(.*?)(?:</think>|$)", r.get("raw_text") or "", flags=re.DOTALL)
    return bool(m and m.group(1).strip())


def audit_wave_b(dry_dir: Path) -> dict:
    """Class counts per (judge, design, condition) over every *.jsonl in a Wave B
    dry-run directory, and the rule-c decision for each thinking-off cell."""
    counts: dict = {}
    leaks: Counter = Counter()
    ok_keys: dict = {}
    digests: dict = {}
    for path in sorted(Path(dry_dir).glob("*.jsonl")):
        for line in open(path, encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            if "call_key" not in r:
                continue  # sampler-check rows
            key = f"{r['judge']}|{r['design']}|{r['condition']}"
            c = counts.setdefault(key, Counter())
            c[classify_wave_b_row(r)] += 1
            if not r.get("error"):
                ok_keys.setdefault(key, set()).add(r["call_key"])
            if r.get("digest"):
                digests.setdefault(key, set()).add(r["digest"])
            if ("__thinkoff__" in key or "__thinkna__" in key) and not r.get("error") and _wave_b_trace(r):
                leaks[key] += 1   # admission rule d: a thinking-off call returned thinking text
    out = {}
    for key, c in sorted(counts.items()):
        returned = sum(v for k, v in c.items() if k != "ERROR")
        malformed = sum(c.get(k, 0) for k in MALFORMED)
        row = {"counts": dict(c), "returned": returned, "parser_failures": c.get("UNEXPLAINED", 0),
               "malformed": malformed, "malformed_rate": (malformed / returned) if returned else None,
               "returned_keys": len(ok_keys.get(key, ())), "digests": sorted(digests.get(key, ()))}
        off = "__thinkoff__" in key or "__thinkna__" in key
        effort = any(f"__think{e}__" in key for e in ("low", "medium", "high"))
        if off or effort:
            # rule c governs every judge's admission on its own runnable cell: thinking
            # off (or no switch), or the reasoning judge's pre-registered effort
            # (code review round 3); a truncated reasoning reply counts as malformed
            row["rule_c_pass"] = bool(returned and row["parser_failures"] == 0
                                      and row["malformed_rate"] <= RULE_C_MAX_MALFORMED
                                      and (not key.split("|")[1] == "DRY" or row["returned_keys"] == DRY_CALLS))
        if off:
            row["thinking_leaks"] = leaks.get(key, 0)
            row["rule_d_no_leak"] = row["thinking_leaks"] == 0
        out[key] = row
    return out


def wave_b_admission(dry_dir: Path) -> dict:
    """One admission decision per judge from the DRY logs (round 4, G6): rule c on the
    temperature-0 thinking-off (no-switch, or effort-medium) DRY cell, complete (480
    returned call keys, round 5 m7), rule d on every thinking-off DRY cell, the sampler
    check summary, and one digest over all the judge's DRY rows (round 5 m15: the digest
    pinned at the tag; more than one is not admitted). This and waveb.ts_dry_rule are
    the only statistics computed from DRY outputs before a tag (round 5, H2). Rules a (no CPU offload) and
    b (provenance) are not visible in the logs and are recorded at the tag."""
    cells = audit_wave_b(dry_dir)
    judges = sorted({k.split("|")[0] for k in cells})
    out = {}
    for j in judges:
        c_key = next((f"{j}|DRY|T0__think{x}__syswa" for x in ("off", "na", "medium")
                      if f"{j}|DRY|T0__think{x}__syswa" in cells), None)
        d_keys = sorted(k for k in cells if k.startswith(f"{j}|DRY|")
                        and ("__thinkoff__" in k or "__thinkna__" in k))
        sc = None
        p = Path(dry_dir) / f"{j}__SAMPLERCHECK.jsonl"
        if p.exists():
            for line in open(p, encoding="utf-8"):
                if line.strip():
                    r = json.loads(line)
                    if r.get("check") == "sampler_summary":
                        sc = bool(r.get("passed"))
        rule_c = bool(c_key and cells[c_key].get("rule_c_pass"))
        rule_d = all(cells[k]["rule_d_no_leak"] for k in d_keys)
        dig = sorted({d for k, v in cells.items() if k.startswith(f"{j}|") for d in v["digests"]})
        out[j] = {"rule_c_cell": c_key, "rule_c": rule_c,
                  "rule_c_malformed_rate": cells[c_key]["malformed_rate"] if c_key else None,
                  "rule_c_returned_keys": cells[c_key]["returned_keys"] if c_key else 0,
                  "rule_d_cells": d_keys, "rule_d": rule_d, "sampler_check": sc,
                  "dry_digests": dig, "single_digest": len(dig) == 1, "digest_to_pin": dig[0] if len(dig) == 1 else None,
                  "passes_c_d_and_sampler_check": bool(rule_c and rule_d and sc and len(dig) == 1),
                  "report_only_cells": sorted(k for k in cells if k.startswith(f"{j}|") and k not in d_keys
                                              and k != c_key),
                  "note": "rules a and b are checked outside the logs; the thinking study is admitted by "
                          "waveb.ts_dry_rule"}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", default="outputs/parser_audit_report.md")
    parser.add_argument("--wave-a", action="store_true",
                        help="classify every Wave A raw output; exit 1 if any is UNEXPLAINED.")
    parser.add_argument("--wave-b", default=None, metavar="DIR",
                        help="classify every Wave B dry-run row in DIR and print the rule-c decision.")
    args = parser.parse_args()
    if args.wave_b:
        print(json.dumps({"cells": audit_wave_b(Path(args.wave_b)),
                          "admission": wave_b_admission(Path(args.wave_b))}, indent=1))
        raise SystemExit(0)
    if args.wave_a:
        res = audit_wave_a()
        print(json.dumps(res, indent=1))
        raise SystemExit(1 if res["counts"].get("UNEXPLAINED") or res["files"] != 100 else 0)

    lines = [
        "# Parser + prompt sanity audit (v1 pipeline)",
        "",
        "Generated by `analysis/parser_audit.py` from repository code and "
        "committed data only. Probe strings in §2 are labeled audit inputs, "
        "not model outputs.",
        "",
    ]
    lines += audit_prompt_construction()
    lines += audit_parser()
    lines += audit_raw_outputs()

    report = "\n".join(lines) + "\n"
    out = REPO / args.report
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report, encoding="utf-8")
    print(report)
    print(f"[written] {out}")


if __name__ == "__main__":
    main()
