"""promptfoo results -> check_my_judge CSV, matched by test case."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location(
    "promptfoo_to_judge_csv", ROOT / "scripts" / "promptfoo_to_judge_csv.py"
)
importer = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(importer)


def _row(description, answer, *, passed=True, output="pass", prompt="Judge: {{answer}}",
         provider="echo"):
    return {
        "provider": {"id": provider},
        "prompt": {"raw": f"Judge: {answer}", "display": prompt},
        "vars": {"answer": answer},
        "description": description,
        "response": {"output": output},
        "success": passed,
        "gradingResult": {"pass": passed, "score": 1 if passed else 0},
    }


def _write(tmp_path, name, rows):
    path = tmp_path / name
    path.write_text(
        json.dumps({"results": {"version": 3, "results": rows}}), encoding="utf-8"
    )
    return path


def test_example_files_match():
    # Trimmed from real promptfoo eval exports (echo provider).
    rows, problems = importer.convert(
        ROOT / "examples" / "promptfoo_wording_a.json",
        ROOT / "examples" / "promptfoo_wording_b.json",
    )
    assert rows == [
        {"item_id": "essay-1", "decision_a": "pass", "decision_b": "pass"},
        {"item_id": "essay-2", "decision_a": "pass", "decision_b": "pass"},
    ]
    assert problems == []


def test_unmatched_case_is_listed_not_dropped(tmp_path):
    a = _write(tmp_path, "a.json", [_row("essay-1", "x"), _row("essay-only-a", "y")])
    b = _write(tmp_path, "b.json", [_row("essay-1", "x")])
    rows, problems = importer.convert(a, b)
    assert len(rows) == 1
    assert any("essay-only-a" in problem for problem in problems)


def test_output_verdict_uses_raw_response_not_grading(tmp_path):
    a = _write(tmp_path, "a.json", [_row("essay-1", "x", passed=False, output="7")])
    b = _write(tmp_path, "b.json", [_row("essay-1", "x", passed=True, output="5")])
    rows, problems = importer.convert(a, b, verdict="output")
    assert rows == [{"item_id": "essay-1", "decision_a": "7", "decision_b": "5"}]
    assert problems == []


def test_repeat_files_fill_repeat_columns(tmp_path):
    a = _write(tmp_path, "a.json", [_row("essay-1", "x")])
    b = _write(tmp_path, "b.json", [_row("essay-1", "x")])
    repeat_a = _write(tmp_path, "ra.json", [_row("essay-1", "x", passed=False)])
    rows, _ = importer.convert(a, b, repeat_a=repeat_a)
    assert rows[0]["decision_a_repeat"] == "fail"
    assert "decision_b_repeat" not in rows[0]


def test_several_prompts_stop_and_ask(tmp_path):
    a = _write(
        tmp_path,
        "a.json",
        [_row("essay-1", "x"), _row("essay-1", "x", prompt="Other: {{answer}}")],
    )
    b = _write(tmp_path, "b.json", [_row("essay-1", "x")])
    with pytest.raises(importer.PromptfooError, match="--prompt-a"):
        importer.convert(a, b)
    rows, _ = importer.convert(a, b, prompt_a="Judge: {{answer}}")
    assert len(rows) == 1


def test_several_providers_stop_and_ask(tmp_path):
    a = _write(
        tmp_path, "a.json", [_row("essay-1", "x"), _row("essay-2", "y", provider="other")]
    )
    b = _write(tmp_path, "b.json", [_row("essay-1", "x")])
    with pytest.raises(importer.PromptfooError, match="--provider"):
        importer.convert(a, b)


def test_duplicate_case_is_listed_not_matched(tmp_path):
    a = _write(tmp_path, "a.json", [_row("essay-1", "x"), _row("essay-1", "x")])
    b = _write(tmp_path, "b.json", [_row("essay-1", "x")])
    rows, problems = importer.convert(a, b)
    assert rows == []
    assert any("more than once" in problem for problem in problems)


def test_jsonl_and_missing_verdict(tmp_path):
    a = tmp_path / "a.jsonl"
    a.write_text(json.dumps(_row("essay-1", "x")) + "\n", encoding="utf-8")
    ungraded = _row("essay-1", "x")
    del ungraded["gradingResult"], ungraded["success"]
    b = _write(tmp_path, "b.json", [ungraded])
    rows, problems = importer.convert(a, b)
    assert rows == []
    assert any("no usable pass verdict" in problem for problem in problems)


def test_main_writes_csv(tmp_path, capsys):
    out = tmp_path / "judge.csv"
    code = importer.main(
        [
            str(ROOT / "examples" / "promptfoo_wording_a.json"),
            str(ROOT / "examples" / "promptfoo_wording_b.json"),
            "-o",
            str(out),
        ]
    )
    assert code == 0
    assert out.read_text(encoding="utf-8").splitlines() == [
        "item_id,decision_a,decision_b",
        "essay-1,pass,pass",
        "essay-2,pass,pass",
    ]
    assert "matched 2" in capsys.readouterr().err


def test_failed_calls_are_listed_not_counted_as_fail(tmp_path):
    provider_error = _row("essay-1", "x", passed=False)
    provider_error["failureReason"] = 2
    grader_error = _row("essay-2", "y", passed=False)
    grader_error["gradingResult"]["componentResults"] = [
        {"pass": False, "metadata": {"graderError": True}}
    ]
    a = _write(tmp_path, "a.json", [provider_error, grader_error, _row("essay-3", "z")])
    b = _write(
        tmp_path,
        "b.json",
        [_row("essay-1", "x"), _row("essay-2", "y"), _row("essay-3", "z")],
    )
    rows, problems = importer.convert(a, b)
    assert [row["item_id"] for row in rows] == ["essay-3"]
    assert any("essay-1" in p and "provider call failed" in p for p in problems)
    assert any("essay-2" in p and "grader failed" in p for p in problems)


def test_empty_output_keeps_row_with_blank_cell(tmp_path):
    a = _write(tmp_path, "a.json", [_row("essay-1", "x", output="")])
    b = _write(tmp_path, "b.json", [_row("essay-1", "x", output="pass")])
    rows, problems = importer.convert(a, b, verdict="output")
    assert rows == [{"item_id": "essay-1", "decision_a": "", "decision_b": "pass"}]
    assert problems == []


def test_real_fail_with_error_set_is_kept(tmp_path):
    # promptfoo fills `error` on an ordinary fail too (the grader's reason),
    # so it must not be treated as a failed call.
    real_fail = _row("essay-1", "x", passed=False)
    real_fail["error"] = "Expected output to contain 'pass'"
    a = _write(tmp_path, "a.json", [real_fail])
    b = _write(tmp_path, "b.json", [_row("essay-1", "x")])
    rows, problems = importer.convert(a, b)
    assert rows == [
        {"item_id": "essay-1", "decision_a": "fail", "decision_b": "pass"}
    ]
    assert problems == []


def test_output_verdict_keeps_answer_despite_grading_failure(tmp_path):
    # With --verdict output, a row that has an output is a real answer even
    # if grading it went wrong.
    row = _row("essay-1", "x", passed=False, output="fail")
    row["failureReason"] = 2
    row["gradingResult"]["componentResults"] = [
        {"pass": False, "metadata": {"graderError": True}}
    ]
    a = _write(tmp_path, "a.json", [row])
    b = _write(tmp_path, "b.json", [_row("essay-1", "x", output="pass")])
    rows, problems = importer.convert(a, b, verdict="output")
    assert rows == [
        {"item_id": "essay-1", "decision_a": "fail", "decision_b": "pass"}
    ]
    assert problems == []
