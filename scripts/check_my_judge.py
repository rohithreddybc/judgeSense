"""Check prompt sensitivity on your own LLM-as-a-Judge CSV.

Bring a CSV of answers your judge already produced under two prompt wordings
(and, optionally, repeated calls to the exact same prompt with the same model
version and settings):

    item_id,decision_a,decision_b,decision_a_repeat,decision_b_repeat
    essay-1,pass,pass,pass,pass
    essay-2,pass,fail,pass,pass

Only blank `decision_a` or `decision_b` cells count as disagreements. Blank
repeat cells mean no repeat was recorded for that arm and are skipped.

    python scripts/check_my_judge.py examples/check_my_judge_sample.csv
    python scripts/check_my_judge.py scores.csv --pass-line 7
    python scripts/check_my_judge.py mine.csv --json out.json
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Dict, List, Optional, Tuple

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

try:
    from metrics_v2 import (  # noqa: E402
        chance_corrected_jss,
        cluster_bootstrap_ci,
        jss,
        jss_repeat_delta,
    )
except ModuleNotFoundError as exc:
    if exc.name != "numpy":
        raise
    raise SystemExit(
        "ERROR: this command needs numpy. Install it with: "
        "python -m pip install numpy"
    ) from None

MIN_TRUSTED_ITEMS = 30
MAX_CHANGED_DISPLAY = 10


def _parse_finite_decimal(text: str) -> Optional[Decimal]:
    """Parse a finite numeric string, rejecting underscores and NaN/Inf."""
    if "_" in text:
        return None
    try:
        value = Decimal(text)
    except InvalidOperation:
        return None
    if not value.is_finite():
        return None
    return value


def normalize_label(raw: Optional[str]) -> Optional[str]:
    """Normalize a judge answer: strip spaces, case-fold, and unify numeric forms.

    Returns None for blank answers. Treats equivalent numeric spellings such as
    '7', '7.0', and ' 7.00 ' as the same score ('7').
    """
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    folded = text.casefold()
    num = _parse_finite_decimal(folded)
    if num is not None and abs(num.adjusted()) < 50:
        if num == 0:
            return "0"
        rendered = format(num, "f")
        if "." in rendered:
            rendered = rendered.rstrip("0").rstrip(".")
        return rendered
    return folded


def _load_rows(csv_path: Path) -> List[dict]:
    try:
        with csv_path.open(encoding="utf-8-sig", newline="") as stream:
            rows = csv.DictReader(stream)
            required = {"item_id", "decision_a", "decision_b"}
            if not required.issubset(rows.fieldnames or []):
                raise SystemExit(
                    "CSV requires item_id, decision_a and decision_b headers"
                )
            for name, count in Counter(rows.fieldnames).items():
                if count > 1 and name in required | {"decision_a_repeat", "decision_b_repeat"}:
                    raise SystemExit(f"duplicate CSV header: {name}")
            parsed: List[dict] = []
            for row in rows:
                if None in row:
                    raise SystemExit(
                        f"CSV row on line {rows.line_num} has more values than the header"
                    )
                item_id = (row.get("item_id") or "").strip()
                if not item_id:
                    raise SystemExit(
                        f"CSV row on line {rows.line_num} has a blank item_id"
                    )
                rec: dict = {
                    "item_id": item_id,
                    "decision_a": normalize_label(row.get("decision_a")),
                    "decision_b": normalize_label(row.get("decision_b")),
                }
                for field in ("decision_a_repeat", "decision_b_repeat"):
                    val = normalize_label(row.get(field))
                    if val is not None:
                        rec[field] = val
                parsed.append(rec)
    except UnicodeDecodeError:
        raise SystemExit(
            f"{csv_path} is not valid UTF-8; "
            "the file must be saved as UTF-8."
        ) from None
    if not parsed:
        raise SystemExit("CSV contains no data rows")
    return parsed


def _build_repeat_records(records: List[dict]) -> Tuple[List[dict], int]:
    """Build repeat pairs from supplied repeat cells, skipping blanks."""
    rep_records: List[dict] = []
    items_with_repeats = set()
    for r in records:
        has_rep = False
        if "decision_a_repeat" in r:
            rep_records.append({
                "item_id": r["item_id"],
                "decision_a": r["decision_a"],
                "decision_b": r["decision_a_repeat"],
            })
            has_rep = True
        if "decision_b_repeat" in r:
            rep_records.append({
                "item_id": r["item_id"],
                "decision_a": r["decision_b"],
                "decision_b": r["decision_b_repeat"],
            })
            has_rep = True
        if has_rep:
            items_with_repeats.add(r["item_id"])
    return rep_records, len(items_with_repeats)


def _pass_line_summary(records: List[dict], pass_line: Decimal) -> dict:
    """Count items that pass under one wording and fail under the other."""
    scored = 0
    non_numeric = 0
    passed_a_failed_b = 0
    failed_a_passed_b = 0
    flipped_items: List[dict] = []
    for r in records:
        a_raw, b_raw = r["decision_a"], r["decision_b"]
        a_num = _parse_finite_decimal(a_raw) if a_raw is not None else None
        b_num = _parse_finite_decimal(b_raw) if b_raw is not None else None
        if a_num is None or b_num is None:
            non_numeric += 1
            continue
        scored += 1
        a_pass = a_num >= pass_line
        b_pass = b_num >= pass_line
        if a_pass != b_pass:
            if a_pass:
                passed_a_failed_b += 1
            else:
                failed_a_passed_b += 1
            flipped_items.append({
                "item_id": r["item_id"],
                "decision_a": a_raw,
                "decision_b": b_raw,
            })
    n_flipped = passed_a_failed_b + failed_a_passed_b
    return {
        "pass_line": float(pass_line),
        "n_scored": scored,
        "n_non_numeric": non_numeric,
        "n_flipped": n_flipped,
        "flip_rate": round(n_flipped / scored, 4) if scored else None,
        "passed_a_failed_b": passed_a_failed_b,
        "failed_a_passed_b": failed_a_passed_b,
        "flipped_items": flipped_items,
    }


def check_csv(
    csv_path: Path,
    *,
    pass_line: Optional[Decimal] = None,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> dict:
    records = _load_rows(csv_path)
    n_rows = len(records)
    n_items = len({r["item_id"] for r in records})

    para_ci = cluster_bootstrap_ci(
        records, jss, "item", n_bootstrap=n_bootstrap, seed=seed
    )
    agreement = float(para_ci["estimate"])

    try:
        kappa: Optional[float] = round(
            float(chance_corrected_jss(records, unclear_policy="disagree")), 4
        )
    except ValueError:
        kappa = None

    total_cells = 2 * n_rows
    n_blank_cells = sum(
        1
        for r in records
        for key in ("decision_a", "decision_b")
        if r[key] is None
    )
    n_rows_with_blank = sum(
        1 for r in records if r["decision_a"] is None or r["decision_b"] is None
    )
    kappa_rows = n_rows - n_rows_with_blank
    blank_share = n_blank_cells / total_cells

    label_counter: Counter[str] = Counter()
    for r in records:
        for key in ("decision_a", "decision_b"):
            if r[key] is not None:
                label_counter[r[key]] += 1
    non_blank_cells = total_cells - n_blank_cells
    label_counts = {
        label: {
            "count": count,
            "share": round(count / non_blank_cells, 4) if non_blank_cells else 0.0,
        }
        for label, count in sorted(
            label_counter.items(), key=lambda kv: (-kv[1], kv[0])
        )
    }

    changed_items = [
        {
            "item_id": r["item_id"],
            "decision_a": r["decision_a"],
            "decision_b": r["decision_b"],
        }
        for r in records
        if r["decision_a"] is None
        or r["decision_b"] is None
        or r["decision_a"] != r["decision_b"]
    ]

    rep_records, n_repeat_items = _build_repeat_records(records)
    repeat_block: Optional[dict] = None
    if rep_records:
        rep_ci = cluster_bootstrap_ci(
            rep_records, jss, "item", n_bootstrap=n_bootstrap, seed=seed
        )
        delta_res = jss_repeat_delta(
            records,
            rep_records,
            cluster_unit="item",
            unclear_policy="disagree",
            n_bootstrap=n_bootstrap,
            seed=seed,
        )
        repeat_block = {
            "n_repeat_items": n_repeat_items,
            "n_repeat_pairs": len(rep_records),
            "partial_repeats": n_repeat_items < n_items,
            "repeat_agreement": round(float(rep_ci["estimate"]), 4),
            "repeat_agreement_ci": [
                round(float(rep_ci["ci_lower"]), 4),
                round(float(rep_ci["ci_upper"]), 4),
            ],
            "paired_wording_agreement": round(float(delta_res["jss"]), 4),
            "delta_jss": round(float(delta_res["delta"]), 4),
            "delta_ci": [
                round(float(delta_res["ci_lower"]), 4),
                round(float(delta_res["ci_upper"]), 4),
            ],
        }

    result: Dict[str, object] = {
        "n_items": n_items,
        "n_rows": n_rows,
        "small_sample_warning": n_items < MIN_TRUSTED_ITEMS,
        "wording_agreement": round(agreement, 4),
        "wording_agreement_ci": [
            round(float(para_ci["ci_lower"]), 4),
            round(float(para_ci["ci_upper"]), 4),
        ],
        "cohens_kappa": kappa,
        "kappa_rows": kappa_rows,
        "blank_cells": n_blank_cells,
        "total_cells": total_cells,
        "blank_share": round(blank_share, 4),
        "rows_with_blank": n_rows_with_blank,
        "label_counts": label_counts,
        "n_changed": len(changed_items),
        "changed_items": changed_items,
        "repeats": repeat_block,
        "note": (
            "Agreement measures consistency across prompt wordings, not accuracy. "
            "A steady judge is not always a correct one."
        ),
    }
    if pass_line is not None:
        result["pass_line"] = _pass_line_summary(records, pass_line)
    return result


def format_report(result: dict) -> str:
    lines: List[str] = []
    repeats = result["repeats"]

    if repeats is not None:
        d = repeats["delta_jss"]
        lo, hi = repeats["delta_ci"]
        lines.append(
            f"Rewording delta (ΔJSS): {d:+.4f} (95% CI [{lo:+.4f}, {hi:+.4f}])"
        )
        if d < 0:
            delta_plain = (
                f"Agreement was {abs(d) * 100:.1f} points lower when the prompt "
                "was reworded than when it was simply asked again."
            )
        elif d > 0:
            delta_plain = (
                f"Agreement was {abs(d) * 100:.1f} points higher when the prompt "
                "was reworded than when it was simply asked again."
            )
        else:
            delta_plain = (
                "Agreement was the same when the prompt was reworded as when it "
                "was simply asked again."
            )
        if lo <= 0 <= hi:
            delta_plain += (
                " Since the 95% CI includes 0, this difference could be due to chance."
            )
        lines.append(f"  {delta_plain}")
        if repeats["partial_repeats"]:
            lines.append(
                f"  Repeats supplied for {repeats['n_repeat_items']}/{result['n_items']} "
                f"items ({repeats['n_repeat_pairs']} repeat pairs); "
                f"ΔJSS uses only those {repeats['n_repeat_items']} items "
                f"(wording agreement {repeats['paired_wording_agreement']:.1%} "
                f"vs repeat agreement {repeats['repeat_agreement']:.1%})."
            )
    else:
        lines.append(
            "Rewording delta (ΔJSS): unavailable — no repeat answers supplied."
        )
        lines.append(
            "  Without repeats, this cannot separate rewording sensitivity from "
            "ordinary randomness."
        )

    lines.append("")
    w = result["wording_agreement"]
    w_lo, w_hi = result["wording_agreement_ci"]
    kappa = result["cohens_kappa"]
    kappa_rows = result["kappa_rows"]
    row_word = "row" if result["n_rows"] == 1 else "rows"
    kappa_txt = f"{kappa:.4f}" if kappa is not None else "n/a"
    lines.append(
        f"Wording agreement (JSS): {w:.1%} ({w:.4f}, 95% CI [{w_lo:.4f}, {w_hi:.4f}])  |  "
        f"Cohen's kappa: {kappa_txt} ({kappa_rows}/{result['n_rows']} non-blank {row_word})"
    )
    if repeats is not None:
        r = repeats["repeat_agreement"]
        r_lo, r_hi = repeats["repeat_agreement_ci"]
        lines.append(
            f"Repeat agreement:        {r:.1%} ({r:.4f}, 95% CI [{r_lo:.4f}, {r_hi:.4f}])  "
            f"({repeats['n_repeat_pairs']} repeat pairs across {repeats['n_repeat_items']} items)"
        )

    item_line = f"Items: {result['n_items']}"
    if result["n_rows"] != result["n_items"]:
        item_line += f" ({result['n_rows']} rows)"
    lines.append(item_line)
    if result["small_sample_warning"]:
        lines.append(
            f"  Warning: fewer than {MIN_TRUSTED_ITEMS} items ({result['n_items']}); "
            "bootstrap confidence intervals cannot be trusted at this size."
        )

    lines.append(
        f"Blank answers: {result['blank_cells']}/{result['total_cells']} "
        f"({result['blank_share']:.1%}) across {result['rows_with_blank']} row(s) "
        "(blanks count as disagreements)"
    )

    lines.append("")
    lines.append("Label usage (non-blank answers):")
    if result["label_counts"]:
        for label, info in result["label_counts"].items():
            lines.append(f"  {label}: {info['count']} ({info['share']:.1%})")
    else:
        lines.append("  (none)")

    if "pass_line" in result:
        pl = result["pass_line"]
        lines.append("")
        lines.append(f"Pass-line check (>= {pl['pass_line']:g} passes):")
        if pl["n_scored"]:
            lines.append(
                f"  Crossed pass line: {pl['n_flipped']}/{pl['n_scored']} "
                f"({pl['flip_rate']:.1%}) — "
                f"{pl['passed_a_failed_b']} passed A / failed B, "
                f"{pl['failed_a_passed_b']} failed A / passed B"
            )
        else:
            lines.append("  No rows had numeric scores on both sides.")
        if pl["n_non_numeric"]:
            lines.append(
                f"  Skipped {pl['n_non_numeric']} row(s) with blank or non-numeric scores."
            )

    lines.append("")
    changed = result["changed_items"]
    if changed:
        shown = changed[:MAX_CHANGED_DISPLAY]
        lines.append(
            f"Changed verdicts ({len(changed)} total; showing up to {MAX_CHANGED_DISPLAY}):"
        )
        for item in shown:
            a_txt = item["decision_a"] if item["decision_a"] is not None else "(blank)"
            b_txt = item["decision_b"] if item["decision_b"] is not None else "(blank)"
            lines.append(f"  {item['item_id']}: {a_txt} -> {b_txt}")
        if len(changed) > MAX_CHANGED_DISPLAY:
            lines.append(f"  ... and {len(changed) - MAX_CHANGED_DISPLAY} more")
    else:
        lines.append("Changed verdicts: none.")

    lines.append("")
    lines.append(f"Note: {result['note']}")
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    ap = argparse.ArgumentParser(
        description="Check prompt sensitivity on your own judge CSV."
    )
    ap.add_argument("csv_path", type=Path, help="CSV with item_id, decision_a, decision_b")
    ap.add_argument(
        "--pass-line",
        type=str,
        default=None,
        help="Numeric pass threshold (scores >= threshold pass)",
    )
    ap.add_argument("--json", type=Path, default=None, help="Also write JSON output here")
    ap.add_argument(
        "--bootstrap",
        type=int,
        default=2000,
        help="Number of cluster bootstrap replicates (default: 2000)",
    )
    ap.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for bootstrap intervals (default: 42)",
    )
    args = ap.parse_args(argv)

    if args.bootstrap < 1:
        raise SystemExit("--bootstrap must be at least 1")
    if not args.csv_path.exists():
        raise SystemExit(f"no such file: {args.csv_path}")
    if args.csv_path.is_dir():
        raise SystemExit(f"expected a file, got a directory: {args.csv_path}")
    if args.json is not None and args.json.is_dir():
        raise SystemExit(f"--json expects a file, got a directory: {args.json}")
    if args.json is not None and args.json.exists() and args.json.samefile(args.csv_path):
        raise SystemExit("--json must point to a different file from the input CSV")

    pass_line: Optional[Decimal] = None
    if args.pass_line is not None:
        pass_line = _parse_finite_decimal(args.pass_line.strip())
        if pass_line is None:
            raise SystemExit(f"--pass-line must be a finite number, got {args.pass_line!r}")

    result = check_csv(
        args.csv_path,
        pass_line=pass_line,
        n_bootstrap=args.bootstrap,
        seed=args.seed,
    )
    print(format_report(result))

    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"\nWrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
