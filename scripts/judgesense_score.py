"""Score somebody else's judge on JudgeSense.

The benchmark is only worth as much as the number of people who can compute it
on their own judge. This takes a predictions file and returns JSS, the repeat
ceiling, and ΔJSS with a clustered interval -- no API keys, no provider clients,
no dependency on how the predictions were produced.

INPUT: JSON Lines, one object per benchmark row, or .csv with the same
field names as headers. Leave optional repeat cells blank when unavailable.

    {"pair_id": "fact_v2_0001",
     "decision_a": "YES", "decision_b": "NO",
     "decision_a_repeat": "YES", "decision_b_repeat": "NO"}

  pair_id            must match the shipped data/v2/*.jsonl
  decision_a/_b      the judge's answer to prompt_a / prompt_b
  *_repeat           OPTIONAL, and the reason to bother: without them only raw
                     JSS can be reported, and raw JSS cannot separate wording
                     sensitivity from a judge that simply disagrees with itself.
                     Issue each prompt a SECOND time, unchanged, to fill these.

Anything the task's label set does not contain is treated as malformed and
charged as disagreement, matching the paper. Nothing is coerced to a label.

JSON output includes dataset_hashes for all available benchmark files loaded,
even when --task filters the scored rows. The SHA-256 digest normalizes only
CRLF to LF; the keys are paths relative to the repository.

    python scripts/judgesense_score.py preds.jsonl
    python scripts/judgesense_score.py preds.jsonl --task factuality --json out.json
    python scripts/judgesense_score.py preds.jsonl --markdown
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

REPO = Path(__file__).resolve().parent.parent
INSTALLED = Path(__file__).resolve().parent / "judgesense"  # where pip puts src/
sys.path.insert(0, str(INSTALLED if INSTALLED.is_dir() else REPO / "src"))

try:
    from metrics_v2 import cluster_bootstrap_ci, jss  # noqa: E402
    from multiplicity import (  # noqa: E402
        bootstrap_p_value, minimum_detectable_effect, practically_meaningful,
    )
except ModuleNotFoundError as exc:
    if exc.name != "numpy":
        raise
    raise SystemExit(
        "ERROR: this command needs numpy. Install it with: "
        "python -m pip install numpy"
    ) from None
from structural_variants import LABEL_SETS, UNCLEAR  # noqa: E402

TASKS = ("factuality", "coherence", "relevance", "preference")
DATA = INSTALLED.parent / "judgesense_data" if INSTALLED.is_dir() else REPO / "data" / "v2"


def _load_benchmark(dataset_hashes: Optional[Dict[str, str]] = None) -> Dict[str, dict]:
    """Load all available task files, optionally recording their normalized hashes."""
    index: Dict[str, dict] = {}
    for task in TASKS:
        path = DATA / f"{task}.jsonl"
        if not path.exists():
            continue
        raw = path.read_bytes()
        if dataset_hashes is not None:
            dataset_hashes[f"data/v2/{path.name}"] = hashlib.sha256(
                raw.replace(b"\r\n", b"\n")).hexdigest()
        # Parse the same bytes we hashed, preserving universal-newline behavior.
        for line in io.StringIO(raw.decode("utf-8"), newline=None):
            line = line.strip()
            if line:
                row = json.loads(line)
                row["_task"] = task
                index[str(row["pair_id"])] = row
    return index


def _norm(value, task: str) -> str:
    """Map a prediction onto the task's label set, or UNCLEAR."""
    if value is None:
        return UNCLEAR
    text = str(value).strip().upper()
    if task == "coherence":
        whole, _, fraction = text.partition(".")
        if fraction and not fraction.strip("0"):
            text = whole
    for label in LABEL_SETS[task]:
        if text == str(label).upper():
            return str(label)
    return UNCLEAR


def _is_missing_decision(value) -> bool:
    """Return True for absent, null, empty, or whitespace-only decisions."""
    return value is None or (isinstance(value, str) and not value.strip())


def _pair_outcomes(recs: list[dict]) -> dict[str, int]:
    """Count normalized prompt pairs, excluding repeat arms."""
    counts = {"same": 0, "different": 0, "one_unreadable": 0, "both_unreadable": 0}
    for r in recs:
        a, b = r["decision_a"], r["decision_b"]
        if a == UNCLEAR and b == UNCLEAR:
            counts["both_unreadable"] += 1
        elif a == UNCLEAR or b == UNCLEAR:
            counts["one_unreadable"] += 1
        elif a == b:
            counts["same"] += 1
        else:
            counts["different"] += 1
    return counts


def _read_predictions(pred_path: Path):
    with pred_path.open(encoding="utf-8-sig", newline="") as stream:
        if pred_path.suffix.lower() == ".csv":
            rows = csv.DictReader(stream)
            required = {"pair_id", "decision_a", "decision_b"}
            if not required.issubset(rows.fieldnames or []):
                fieldnames = rows.fieldnames or []
                if len(fieldnames) == 1 and ";" in fieldnames[0]:
                    raise SystemExit(
                        "CSV file uses semicolons instead of commas; "
                        "save it with commas and try again"
                    )
                raise SystemExit("CSV requires pair_id, decision_a and decision_b headers")
            for row in rows:
                if None in row:
                    raise SystemExit(
                        f"CSV row on line {rows.line_num} has more values than the header"
                    )
                for field in ("decision_a_repeat", "decision_b_repeat"):
                    if not (row.get(field) or "").strip():
                        row.pop(field, None)
                yield rows.line_num, row
            return

        for line_no, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                raise SystemExit(
                    f"invalid JSON in {pred_path}: line {line_no}"
                ) from None
            if not isinstance(row, dict):
                raise SystemExit(
                    f"expected a JSON object in {pred_path}: line {line_no}"
                )
            yield line_no, row


def _predictions(pred_path: Path):
    """Yield (line_no, row) from a predictions file.

    Older PowerShell ``>`` redirection saves UTF-16, so a decode traceback is
    the first thing a Windows contributor can hit; it does not tell them how
    to fix their file, so exit with a one-line message instead.
    """
    try:
        yield from _read_predictions(pred_path)
    except UnicodeDecodeError:
        raise SystemExit(
            f"{pred_path} is not valid UTF-8; "
            "the file must be saved as UTF-8."
        ) from None


def score(pred_path: Path, only_task: Optional[str] = None,
          n_bootstrap: int = 2000, *,
          unknown_examples: Optional[List[tuple[int, str]]] = None) -> dict:
    dataset_hashes: Dict[str, str] = {}
    bench = _load_benchmark(dataset_hashes)
    if not bench:
        raise SystemExit("no benchmark data found under data/v2/")

    per_task: Dict[str, List[dict]] = defaultdict(list)
    unknown = 0
    duplicates = 0
    missing = 0
    missing_decisions = 0
    seen = set()
    for line_no, p in _predictions(pred_path):
        raw_pid = p.get("pair_id")
        pid = "" if raw_pid is None else str(raw_pid).strip()
        if not pid:
            missing += 1
            continue
        row = bench.get(pid)
        if row is None:
            unknown += 1
            if unknown_examples is not None and len(unknown_examples) < 3:
                unknown_examples.append((line_no, pid))
            continue
        if pid in seen:
            duplicates += 1
            continue                        # last-write-wins would need a rule; be strict
        seen.add(pid)
        task = row["_task"]
        if only_task and task != only_task:
            continue
        if (_is_missing_decision(p.get("decision_a"))
                or _is_missing_decision(p.get("decision_b"))):
            missing_decisions += 1
        rec = {
            "pair_id": pid,
            "item_id": row.get("item_id", pid),
            "prompt_pair_id": row.get("prompt_pair_id", pid),
            "decision_a": _norm(p.get("decision_a"), task),
            "decision_b": _norm(p.get("decision_b"), task),
        }
        if p.get("decision_a_repeat") is not None:
            rec["decision_a_repeat"] = _norm(p.get("decision_a_repeat"), task)
        if p.get("decision_b_repeat") is not None:
            rec["decision_b_repeat"] = _norm(p.get("decision_b_repeat"), task)
        per_task[task].append(rec)

    out: Dict[str, dict] = {
        "tasks": {},
        "dataset_hashes": dataset_hashes,
        "unknown_pair_ids": unknown,
        "duplicate_pair_ids": duplicates,
        "missing_pair_ids": missing,
        "missing_decision_rows": missing_decisions,
    }
    for task, recs in sorted(per_task.items()):
        expected = sum(1 for r in bench.values() if r["_task"] == task)
        para = cluster_bootstrap_ci(recs, jss, "item", n_bootstrap=n_bootstrap)

        # The ceiling uses BOTH arms' repeats where they are supplied, not just
        # arm A. A ceiling measured under one template cannot absorb the noise
        # the other template generates, so that noise would be charged to
        # paraphrasing and ΔJSS would overstate the effect.
        rep_recs = []
        for r in recs:
            if r.get("decision_a_repeat") is not None:
                rep_recs.append({**r, "decision_a": r["decision_a"],
                                 "decision_b": r["decision_a_repeat"]})
            if r.get("decision_b_repeat") is not None:
                rep_recs.append({**r, "decision_a": r["decision_b"],
                                 "decision_b": r["decision_b_repeat"]})
        n_repeat_rows = sum("decision_a_repeat" in r or "decision_b_repeat" in r
                            for r in recs)
        entry = {
            "n_rows": len(recs),
            "pair_outcomes": _pair_outcomes(recs),
            "n_repeat_rows": n_repeat_rows,
            "n_one_sided_repeat_rows": sum(
                ("decision_a_repeat" in r) != ("decision_b_repeat" in r) for r in recs
            ),
            "n_expected": expected,
            "coverage": round(len(recs) / expected, 4) if expected else None,
            "jss": round(para["estimate"], 4),
            "jss_ci": [round(para["ci_lower"], 4), round(para["ci_upper"], 4)],
            "n_clusters": para["n_clusters"],
            "malformed_rate": round(
                sum(1 for r in recs
                    for k in ("decision_a", "decision_b") if r[k] == UNCLEAR)
                / max(1, 2 * len(recs)), 4),
        }
        if rep_recs:
            rep = cluster_bootstrap_ci(rep_recs, jss, "item", n_bootstrap=n_bootstrap)
            delta = para["estimate"] - rep["estimate"]
            entry.update({
                "jss_repeat": round(rep["estimate"], 4),
                "delta_jss": round(delta, 4),
                "practically_meaningful": practically_meaningful(delta),
            })
        else:
            entry["delta_jss"] = None
            entry["note"] = ("no repeat arms supplied; ΔJSS is undefined and raw "
                             "JSS cannot separate wording sensitivity from "
                             "decoding noise")
        if 0 < n_repeat_rows < len(recs):
            entry["repeat_warning"] = (
                "Partial repeat coverage: the ceiling uses only rows with repeats.")
        out["tasks"][task] = entry
    return out


def main() -> int:
    # Redirected output on Windows may use a code page without Δ.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(
        description="Score a judge on JudgeSense from a predictions file.")
    ap.add_argument("predictions", type=Path)
    ap.add_argument("--task", choices=TASKS, default=None)
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--json", type=Path, default=None, help="also write JSON here")
    ap.add_argument("--markdown", action="store_true",
                    help="print the results table as Markdown")
    args = ap.parse_args()

    if args.bootstrap < 1:
        raise SystemExit("--bootstrap must be at least 1")
    if not args.predictions.exists():
        raise SystemExit(f"no such file: {args.predictions}")
    if args.predictions.is_dir():
        raise SystemExit(f"expected a file, got a directory: {args.predictions}")
    if args.json is not None and args.json.is_dir():
        raise SystemExit(f"--json expects a file, got a directory: {args.json}")
    if args.json is not None and args.json.exists() and args.json.samefile(args.predictions):
        raise SystemExit("--json must point to a different file from the predictions")
    unknown_examples = []
    result = score(args.predictions, args.task, args.bootstrap,
                   unknown_examples=unknown_examples)
    if not result["tasks"]:
        scope = f" for task {args.task}" if args.task else ""
        raise SystemExit(
            f"No predictions matched the benchmark{scope}. "
            "Check that your predictions use pair_id values from data/v2/ "
            "(for example, fact_v2_0001)."
        )

    if args.markdown:
        print("\n| task | n | repeats | cov | JSS | ceiling | dJSS | 95% CI | malformed |")
        print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |")
    else:
        print(f"\n  {'task':12} {'n':>6} {'repeats':>11} {'cov':>6} {'JSS':>7} {'ceiling':>8} "
              f"{'dJSS':>8}  {'95% CI':>18}  {'malformed':>9}")
        print("  " + "-" * 96)
    for task, e in result["tasks"].items():
        d = e.get("delta_jss")
        d_txt = f"{d:+.4f}" if d is not None else "--"
        ceil = f"{e['jss_repeat']:.4f}" if "jss_repeat" in e else "--"
        ci = f"[{e['jss_ci'][0]:.3f}, {e['jss_ci'][1]:.3f}]"
        repeat_txt = f"{e['n_repeat_rows']}/{e['n_rows']}"
        if args.markdown:
            print(f"| {task} | {e['n_rows']} | {repeat_txt} | {e['coverage'] or 0:.2f} "
                  f"| {e['jss']:.4f} | {ceil} | {d_txt} | {ci} "
                  f"| {e['malformed_rate']:.3f} |")
        else:
            d_plain = d_txt if d is not None else "    --  "
            ceil_plain = ceil if "jss_repeat" in e else "   --   "
            print(f"  {task:12} {e['n_rows']:>6} {repeat_txt:>11} {e['coverage'] or 0:>6.2f} "
                  f"{e['jss']:>7.4f} {ceil_plain:>8} {d_plain:>8}  {ci:>18}  "
                  f"{e['malformed_rate']:>9.3f}")

    if result["tasks"]:
        print("\n  Pair outcomes:")
    for task, e in result["tasks"].items():
        counts = e["pair_outcomes"]
        print(
            f"  {task}: same={counts['same']}, different={counts['different']}, "
            f"one unreadable={counts['one_unreadable']}, "
            f"both unreadable={counts['both_unreadable']}"
        )

    for task, e in result["tasks"].items():
        if "repeat_warning" in e:
            print(f"\n  {task}: {e['repeat_warning']}")
        one_sided = e["n_one_sided_repeat_rows"]
        detail = f"rows with a repeat for only one wording: {one_sided}."
        if one_sided:
            detail += " The repeat ceiling uses only the supplied wording for those rows."
        print(f"  {task}: {detail}")

    if result["unknown_pair_ids"]:
        print(f"\n  {result['unknown_pair_ids']} prediction(s) had a pair_id not in "
              f"the benchmark and were ignored.")
        for line_no, pid in unknown_examples:
            print(f"    line {line_no}: {pid!r}")
    if result["missing_pair_ids"]:
        print(f"\n  {result['missing_pair_ids']} prediction(s) had no pair_id "
              f"and were ignored.")
    if result["missing_decision_rows"]:
        print(f"\n  {result['missing_decision_rows']} scored row(s) missing decision_a or decision_b. "
              "Check field names. Missing answers count as unreadable.")
    if result["duplicate_pair_ids"]:
        print(f"\n  {result['duplicate_pair_ids']} duplicate prediction(s) had a "
              f"pair_id already seen and were ignored.")
    missing = [t for t, e in result["tasks"].items() if e.get("delta_jss") is None]
    if missing:
        print(f"\n  No repeat arms for: {', '.join(missing)}.")
        print("  ΔJSS is the endpoint this benchmark is built around. Without a")
        print("  repeat arm you cannot tell a judge that is sensitive to wording")
        print("  from one that simply disagrees with itself. Re-issue each prompt")
        print("  once more, unchanged, and supply decision_a_repeat/_b_repeat.")

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"\n  wrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
