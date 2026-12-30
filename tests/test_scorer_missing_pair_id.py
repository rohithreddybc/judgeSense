"""Rows without a pair_id must be reported separately from unknown pair_ids."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

_spec = importlib.util.spec_from_file_location(
    "judgesense_score", ROOT / "scripts" / "judgesense_score.py"
)
scorer = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(scorer)


def test_missing_pair_id_is_reported_in_text_and_json(tmp_path, monkeypatch, capsys):
    bench = scorer._load_benchmark()
    pid = next(p for p, r in bench.items() if r["_task"] == "factuality")
    preds = tmp_path / "preds.jsonl"
    out_json = tmp_path / "out.json"
    rows = [
        {"pair_id": pid, "decision_a": "YES", "decision_b": "YES"},
        {"decision_a": "YES", "decision_b": "YES"},
        {"pair_id": None, "decision_a": "YES", "decision_b": "YES"},
        {"pair_id": "not_in_benchmark", "decision_a": "YES", "decision_b": "YES"},
    ]
    preds.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")

    monkeypatch.setattr(
        sys,
        "argv",
        ["judgesense_score.py", str(preds), "--task", "factuality",
         "--bootstrap", "50", "--json", str(out_json)],
    )
    assert scorer.main() == 0

    captured = capsys.readouterr()
    assert "2 prediction(s) had no pair_id" in captured.out
    assert "1 prediction(s) had a pair_id not in the benchmark" in captured.out

    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["missing_pair_ids"] == 2
    assert payload["unknown_pair_ids"] == 1
    assert payload["tasks"]["factuality"]["n_rows"] == 1


def test_no_missing_pair_ids_reports_zero_and_no_warning(tmp_path, monkeypatch, capsys):
    bench = scorer._load_benchmark()
    pid = next(p for p, r in bench.items() if r["_task"] == "factuality")
    preds = tmp_path / "preds.jsonl"
    out_json = tmp_path / "out.json"
    preds.write_text(
        json.dumps({"pair_id": pid, "decision_a": "YES", "decision_b": "YES"}),
        encoding="utf-8",
    )

    monkeypatch.setattr(
        sys,
        "argv",
        ["judgesense_score.py", str(preds), "--task", "factuality",
         "--bootstrap", "50", "--json", str(out_json)],
    )
    assert scorer.main() == 0

    captured = capsys.readouterr()
    assert "had no pair_id" not in captured.out
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["missing_pair_ids"] == 0


def test_missing_decisions_reported_once_per_scored_row(tmp_path, monkeypatch, capsys):
    bench = scorer._load_benchmark()
    ids = [p for p, row in bench.items() if row["_task"] == "factuality"]
    other = next(p for p, row in bench.items() if row["_task"] != "factuality")
    rows = [
        {"pair_id": ids[0], "decision_a": "YES", "decison_b": "NO"},
        {"pair_id": ids[1], "decision_b": "NO"},
        {"pair_id": ids[2]},
        {"pair_id": ids[3], "decision_a": None, "decision_b": ""},
        {"pair_id": ids[3]}, {"pair_id": other}, {"pair_id": "unknown"}, {},
    ]
    preds = tmp_path / "preds.jsonl"
    output = tmp_path / "scores.json"
    preds.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["judgesense_score.py", str(preds), "--task",
                                    "factuality", "--bootstrap", "50", "--json", str(output)])
    assert scorer.main() == 0
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["missing_decision_rows"] == 3
    assert "3 scored row(s) missing decision_a or decision_b" in capsys.readouterr().out

    for row in rows:
        row.setdefault("decision_a", None)
        row.setdefault("decision_b", None)
    preds.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    assert scorer.main() == 0
    complete = json.loads(output.read_text(encoding="utf-8"))
    assert complete["missing_decision_rows"] == 0
    assert "missing decision_a or decision_b" not in capsys.readouterr().out
    assert payload["tasks"] == complete["tasks"]


def test_unknown_examples_use_physical_lines_and_leave_scores_unchanged(tmp_path, monkeypatch, capsys):
    pid = next(iter(scorer._load_benchmark()))
    valid = json.dumps({"pair_id": pid, "decision_a": "YES", "decision_b": "NO"})
    preds = tmp_path / "preds.jsonl"
    output = tmp_path / "scores.json"
    monkeypatch.setattr(sys, "argv", ["judgesense_score.py", str(preds), "--bootstrap",
                                     "50", "--json", str(output)])
    preds.write_text(valid, encoding="utf-8")
    assert scorer.main() == 0
    baseline = json.loads(output.read_text(encoding="utf-8"))
    capsys.readouterr()

    bad = [json.dumps({"pair_id": f"unknown-{i}"}) for i in range(4)]
    preds.write_text("\n".join([bad[0], "", valid, *bad[1:]]), encoding="utf-8")
    assert scorer.main() == 0
    message = capsys.readouterr().out
    for i, line in enumerate((1, 4, 5)):
        assert f"line {line}: 'unknown-{i}'" in message
    assert "unknown-3" not in message
    result = json.loads(output.read_text(encoding="utf-8"))
    assert result["unknown_pair_ids"] == 4
    assert result["tasks"] == baseline["tasks"]
