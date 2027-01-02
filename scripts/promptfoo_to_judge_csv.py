"""Turn promptfoo results files into the CSV ``check_my_judge.py`` reads.

If you already judged the same items under two wordings of your judge prompt
with promptfoo, the verdicts are sitting in its results files. This converts
two of them (one per wording, plus optional repeat runs) into:

    item_id,decision_a,decision_b,decision_a_repeat,decision_b_repeat

so nobody has to ask the judge again:

    promptfoo eval -o wording-a.json   # judge prompt, wording A
    promptfoo eval -o wording-b.json   # same items, wording B
    python scripts/promptfoo_to_judge_csv.py wording-a.json wording-b.json \
        -o judge.csv
    python scripts/check_my_judge.py judge.csv

Which field is the verdict depends on how you used promptfoo, so choose with
``--verdict`` (the same choice applies to every file):

- ``pass`` (default): the grading result's pass/fail. Right when the judge is
  the grader, e.g. an ``llm-rubric`` assertion.
- ``output``: the raw response output. Right when the judge prompt itself is
  the thing being tested, so pass/fail only says whether it was right. Numeric
  outputs pair with ``check_my_judge.py --pass-line``.

Test cases are matched between files by description + vars. Anything that
cannot be matched -- a case present in only one wording, a duplicate, a case
with no usable verdict -- is listed on stderr, never dropped silently. If a
results file holds several prompts or providers, this stops and asks which
one to use (``--prompt-a`` / ``--prompt-b`` / ``--provider``) rather than
mixing them.

JSON (``results.results``) and JSONL exports are both read.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple


class PromptfooError(SystemExit):
    """A results file cannot be converted as asked."""


def _load_rows(path: Path) -> List[dict]:
    """Read result rows from a promptfoo JSON or JSONL export."""
    try:
        text = path.read_text(encoding="utf-8-sig")
    except OSError as exc:
        raise PromptfooError(f"cannot read {path}: {exc.strerror or exc}") from None
    except UnicodeDecodeError:
        raise PromptfooError(f"{path} is not valid UTF-8") from None
    try:
        if path.suffix == ".jsonl":
            raise json.JSONDecodeError("JSONL", text, 0)
        data = json.loads(text)
    except json.JSONDecodeError:
        # JSONL: one result row per line.
        rows = []
        for line_no, line in enumerate(text.splitlines(), start=1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                raise PromptfooError(
                    f"{path} is neither promptfoo JSON nor JSONL "
                    f"(line {line_no} does not parse)"
                ) from None
        if not rows:
            raise PromptfooError(f"{path} contains no results")
        return rows
    # CLI JSON nests rows at results.results; older/library shapes vary.
    if isinstance(data, dict) and isinstance(data.get("results"), dict):
        rows = data["results"].get("results")
    elif isinstance(data, dict) and "results" in data:
        rows = data.get("results")
    elif isinstance(data, dict):
        rows = [data]  # a single result row
    else:
        rows = data
    if not isinstance(rows, list) or not rows:
        raise PromptfooError(f"{path}: no result rows found (expected results.results)")
    return rows


def _prompt_identity(row: dict) -> Optional[str]:
    prompt = row.get("prompt")
    if isinstance(prompt, dict):
        for field in ("label", "display"):
            if prompt.get(field):
                return str(prompt[field])
    elif isinstance(prompt, str) and prompt:
        return prompt
    if row.get("promptIdx") is not None:
        return f"prompt {row['promptIdx']}"
    return None


def _provider_identity(row: dict) -> Optional[str]:
    provider = row.get("provider")
    if isinstance(provider, dict):
        for field in ("id", "label"):
            if provider.get(field):
                return str(provider[field])
    elif isinstance(provider, str) and provider:
        return provider
    return None


def _select(
    rows: List[dict],
    path: Path,
    *,
    prompt: Optional[str],
    provider: Optional[str],
    prompt_flag: str,
) -> List[dict]:
    """Keep one prompt/provider, stopping to ask when a file holds several."""
    for kind, identity, wanted, flag in (
        ("prompt", _prompt_identity, prompt, prompt_flag),
        ("provider", _provider_identity, provider, "--provider"),
    ):
        seen = sorted({name for row in rows if (name := identity(row)) is not None})
        if wanted is not None:
            rows = [row for row in rows if identity(row) == wanted]
            if not rows:
                raise PromptfooError(
                    f"{path}: no results for {kind} {wanted!r}; "
                    f"found: {', '.join(seen) or 'none named'}"
                )
        elif len(seen) > 1:
            raise PromptfooError(
                f"{path} holds {len(seen)} {kind}s, so they would be mixed "
                f"together. Re-run with {flag} to choose one of: "
                + ", ".join(repr(name) for name in seen)
            )
    return rows


def _case_key(row: dict) -> Tuple[str, dict]:
    """(description, vars) identifying a test case across wording files."""
    test_case = row.get("testCase") if isinstance(row.get("testCase"), dict) else {}
    description = row.get("description") or test_case.get("description") or ""
    vars_ = row.get("vars")
    if not isinstance(vars_, dict):
        vars_ = test_case.get("vars") if isinstance(test_case.get("vars"), dict) else {}
    return str(description), vars_


def _item_id(description: str, vars_: dict, key: str) -> str:
    for field in ("item_id", "id"):
        if vars_.get(field) not in (None, ""):
            return str(vars_[field])
    if description:
        return description
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:12]
    return f"case-{digest}"


def _call_failure(row: dict, mode: str) -> Optional[str]:
    """Why this row is a failed call, not a verdict, or None.

    A provider error is saved with ``success`` false and ``failureReason`` 2;
    counting it as a "fail" verdict would blame the judge for an outage. A
    broken grader likewise records ``pass`` false with
    ``metadata.graderError`` on the grading result or a component. Note ``error`` is also filled on an ordinary fail (with the grader's reason), so it must not be used here. Only ``--verdict pass`` is affected: with ``--verdict output`` a row that has an output is still a real answer, even if grading it went wrong.
    """
    if mode == "pass":
        if row.get("failureReason") == 2:
            return "the provider call failed"
        grading = row.get("gradingResult")

        def grader_broke(result: object) -> bool:
            if not isinstance(result, dict):
                return False
            metadata = result.get("metadata")
            if isinstance(metadata, dict) and metadata.get("graderError"):
                return True
            return any(
                grader_broke(component)
                for component in result.get("componentResults") or []
            )

        if grader_broke(grading):
            return "the grader failed"
    return None


def _verdict(row: dict, mode: str) -> Optional[str]:
    if mode == "pass":
        grading = row.get("gradingResult")
        passed = grading.get("pass") if isinstance(grading, dict) else None
        if not isinstance(passed, bool):
            passed = row.get("success")
        if isinstance(passed, bool):
            return "pass" if passed else "fail"
        return None
    response = row.get("response")
    output = response.get("output") if isinstance(response, dict) else None
    if output is None:
        return None
    if isinstance(output, str) and not output.strip():
        # The judge answered with nothing: keep the row, cell blank, so the
        # check counts it as changed instead of looking steadier than it was.
        return ""
    if isinstance(output, bool):
        return "true" if output else "false"
    if isinstance(output, (dict, list)):
        return json.dumps(output, sort_keys=True)
    return str(output).strip()


def _index(
    rows: List[dict], *, mode: str, label: str, problems: List[str]
) -> Dict[str, Tuple[str, str]]:
    """Map case key -> (item_id, verdict); duplicates/unusable are listed."""
    indexed: Dict[str, Tuple[str, str]] = {}
    duplicates = set()
    for row in rows:
        if not isinstance(row, dict):
            problems.append(f"{label}: a result row is not an object, skipped")
            continue
        description, vars_ = _case_key(row)
        key = json.dumps(
            {"description": description, "vars": vars_},
            sort_keys=True,
            default=str,
        )
        item_id = _item_id(description, vars_, key)
        failure = _call_failure(row, mode)
        if failure is not None:
            problems.append(f"{label}: {item_id!r} left out, {failure}")
            continue
        verdict = _verdict(row, mode)
        if verdict is None:
            problems.append(
                f"{label}: {item_id!r} has no usable {mode} verdict, skipped"
            )
            continue
        if key in indexed:
            duplicates.add(key)
            problems.append(
                f"{label}: {item_id!r} appears more than once, "
                "so none of its rows can be matched safely"
            )
            continue
        indexed[key] = (item_id, verdict)
    for key in duplicates:
        indexed.pop(key, None)
    return indexed


def convert(
    path_a: Path,
    path_b: Path,
    *,
    repeat_a: Optional[Path] = None,
    repeat_b: Optional[Path] = None,
    verdict: str = "pass",
    prompt_a: Optional[str] = None,
    prompt_b: Optional[str] = None,
    provider: Optional[str] = None,
) -> Tuple[List[dict], List[str]]:
    """Return (CSV rows, problems) matching wording A against wording B."""
    problems: List[str] = []

    def load(path: Path, label: str, prompt: Optional[str], flag: str) -> dict:
        rows = _select(
            _load_rows(path), path, prompt=prompt, provider=provider, prompt_flag=flag
        )
        return _index(rows, mode=verdict, label=label, problems=problems)

    arms = {
        "decision_a": load(path_a, "wording A", prompt_a, "--prompt-a"),
        "decision_b": load(path_b, "wording B", prompt_b, "--prompt-b"),
    }
    if repeat_a is not None:
        arms["decision_a_repeat"] = load(
            repeat_a, "wording A repeat", prompt_a, "--prompt-a"
        )
    if repeat_b is not None:
        arms["decision_b_repeat"] = load(
            repeat_b, "wording B repeat", prompt_b, "--prompt-b"
        )

    matched = set(arms["decision_a"]) & set(arms["decision_b"])
    labels = {
        "decision_a": "wording A",
        "decision_b": "wording B",
        "decision_a_repeat": "wording A repeat",
        "decision_b_repeat": "wording B repeat",
    }
    for field, indexed in arms.items():
        for key in sorted(set(indexed) - matched):
            if field.endswith("_repeat") and key in (
                set(arms["decision_a"]) | set(arms["decision_b"])
            ):
                reason = "its case did not match across wordings"
            elif field.endswith("_repeat"):
                reason = "no such case in the wording files"
            else:
                other = "wording B" if field == "decision_a" else "wording A"
                reason = f"no match in {other}"
            problems.append(
                f"unmatched: {indexed[key][0]!r} in {labels[field]} ({reason})"
            )

    rows: List[dict] = []
    item_ids = Counter(arms["decision_a"][key][0] for key in matched)
    for key in sorted(matched, key=lambda k: arms["decision_a"][k][0]):
        item_id = arms["decision_a"][key][0]
        if item_ids[item_id] > 1:
            # Same description/id, different vars: keep rows distinguishable.
            digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:8]
            item_id = f"{item_id}-{digest}"
        row = {"item_id": item_id}
        for field, indexed in arms.items():
            row[field] = indexed[key][1] if key in indexed else ""
        rows.append(row)
    return rows, problems


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Convert two promptfoo results files (judge prompt wordings A "
            "and B) into the CSV scripts/check_my_judge.py reads."
        )
    )
    parser.add_argument("wording_a", type=Path, help="promptfoo results JSON/JSONL, wording A")
    parser.add_argument("wording_b", type=Path, help="promptfoo results JSON/JSONL, wording B")
    parser.add_argument("--repeat-a", type=Path, help="repeat run of wording A")
    parser.add_argument("--repeat-b", type=Path, help="repeat run of wording B")
    parser.add_argument(
        "--verdict",
        choices=("pass", "output"),
        default="pass",
        help=(
            "pass: grading pass/fail is the verdict (judge as grader); "
            "output: raw response is the verdict (judge prompt under test). "
            "Default: pass"
        ),
    )
    parser.add_argument("--prompt-a", help="which prompt to use if wording A holds several")
    parser.add_argument("--prompt-b", help="which prompt to use if wording B holds several")
    parser.add_argument("--provider", help="which provider to use if a file holds several")
    parser.add_argument("-o", "--output", type=Path, help="CSV to write (default: stdout)")
    args = parser.parse_args(argv)

    try:
        rows, problems = convert(
            args.wording_a,
            args.wording_b,
            repeat_a=args.repeat_a,
            repeat_b=args.repeat_b,
            verdict=args.verdict,
            prompt_a=args.prompt_a,
            prompt_b=args.prompt_b,
            provider=args.provider,
        )
    except PromptfooError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    for problem in problems:
        print(f"warning: {problem}", file=sys.stderr)
    if not rows:
        print("ERROR: no test cases matched between the two files", file=sys.stderr)
        return 1

    fields = ["item_id", "decision_a", "decision_b"]
    if args.repeat_a is not None:
        fields.append("decision_a_repeat")
    if args.repeat_b is not None:
        fields.append("decision_b_repeat")

    stream = (
        args.output.open("w", encoding="utf-8", newline="")
        if args.output
        else sys.stdout
    )
    try:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    finally:
        if args.output:
            stream.close()
    print(
        f"matched {len(rows)} test case(s); {len(problems)} unmatched/problem(s) listed above",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
