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
    assert payload["missing_decision_rows"] == 4
    assert "4 scored row(s) missing decision_a or decision_b" in capsys.readouterr().out

    for row in rows:
        row.setdefault("decision_a", None)
        row.setdefault("decision_b", None)
    preds.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    assert scorer.main() == 0
    explicit_null = json.loads(output.read_text(encoding="utf-8"))
    assert explicit_null["missing_decision_rows"] == 4
    assert "4 scored row(s) missing decision_a or decision_b" in capsys.readouterr().out
    assert payload["tasks"] == explicit_null["tasks"]


def test_blank_and_null_jsonl_decisions_counted_without_changing_scores(tmp_path, monkeypatch, capsys):
    bench = scorer._load_benchmark()
    fact_ids = [p for p, row in bench.items() if row["_task"] == "factuality"]
    coh_id = next(p for p, row in bench.items() if row["_task"] == "coherence")
    other_id = next(p for p, row in bench.items() if row["_task"] == "relevance")
    rows = [
        {"pair_id": fact_ids[0], "decision_a": None, "decision_b": "YES"},
        {"pair_id": fact_ids[1], "decision_a": "YES", "decision_b": ""},
        {"pair_id": fact_ids[2], "decision_a": " \t\n ", "decision_b": "NO"},
        {"pair_id": fact_ids[3], "decision_a": "YES"},
        {"pair_id": fact_ids[4], "decision_a": "", "decision_b": None},
        {"pair_id": fact_ids[5], "decision_a": "maybe", "decision_b": "YES"},
        {"pair_id": fact_ids[6], "decision_a": "YES", "decision_b": "NO"},
        {"pair_id": coh_id, "decision_a": 4, "decision_b": "4.0"},
        # Duplicate, filtered/ignored rows must not inflate missing_decision_rows.
        {"pair_id": fact_ids[0], "decision_a": "", "decision_b": ""},
        {"pair_id": "unknown_pair", "decision_a": "", "decision_b": ""},
        {"pair_id": other_id, "decision_a": None, "decision_b": None},
    ]
    preds = tmp_path / "preds.jsonl"
    output = tmp_path / "scores.json"
    preds.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    monkeypatch.setattr(
        sys,
        "argv",
        ["judgesense_score.py", str(preds), "--bootstrap", "50", "--json", str(output)],
    )
    assert scorer.main() == 0
    payload = json.loads(output.read_text(encoding="utf-8"))
    # First 5 factuality rows are missing (ids[4] missing both counted once);
    # maybe, valid YES/NO, numeric coherence, duplicate, and unknown are not.
    assert payload["missing_decision_rows"] == 6  # 5 factuality + 1 relevance (other_id)
    assert payload["duplicate_pair_ids"] == 1
    assert payload["unknown_pair_ids"] == 1
    assert "6 scored row(s) missing decision_a or decision_b" in capsys.readouterr().out

    # Task filtering must exclude other_id from missing_decision_rows.
    monkeypatch.setattr(
        sys,
        "argv",
        ["judgesense_score.py", str(preds), "--task", "factuality",
         "--bootstrap", "50", "--json", str(output)],
    )
    assert scorer.main() == 0
    filtered = json.loads(output.read_text(encoding="utf-8"))
    assert filtered["missing_decision_rows"] == 5
    assert "5 scored row(s) missing decision_a or decision_b" in capsys.readouterr().out
    assert filtered["tasks"]["factuality"] == payload["tasks"]["factuality"]


def test_blank_csv_decision_cells_reported_without_changing_scores(tmp_path, monkeypatch, capsys):
    bench = scorer._load_benchmark()
    fact_ids = [p for p, row in bench.items() if row["_task"] == "factuality"]
    coh_id = next(p for p, row in bench.items() if row["_task"] == "coherence")
    csv_path = tmp_path / "preds.csv"
    jsonl_path = tmp_path / "preds.jsonl"
    out_csv = tmp_path / "csv.json"
    out_jsonl = tmp_path / "jsonl.json"

    csv_path.write_text(
        "\n".join([
            "pair_id,decision_a,decision_b",
            f"{fact_ids[0]},YES,",
            f"{fact_ids[1]},,NO",
            f"{fact_ids[2]},   ,NO",
            f"{fact_ids[3]},,",
            f"{fact_ids[4]},maybe,YES",
            f"{coh_id},3,3",
        ]) + "\n",
        encoding="utf-8",
    )
    jsonl_rows = [
        {"pair_id": fact_ids[0], "decision_a": "YES", "decision_b": ""},
        {"pair_id": fact_ids[1], "decision_a": "", "decision_b": "NO"},
        {"pair_id": fact_ids[2], "decision_a": "   ", "decision_b": "NO"},
        {"pair_id": fact_ids[3], "decision_a": "", "decision_b": ""},
        {"pair_id": fact_ids[4], "decision_a": "maybe", "decision_b": "YES"},
        {"pair_id": coh_id, "decision_a": 3, "decision_b": "3"},
    ]
    jsonl_path.write_text("\n".join(map(json.dumps, jsonl_rows)), encoding="utf-8")

    monkeypatch.setattr(
        sys, "argv",
        ["judgesense_score.py", str(csv_path), "--bootstrap", "50", "--json", str(out_csv)],
    )
    assert scorer.main() == 0
    csv_payload = json.loads(out_csv.read_text(encoding="utf-8"))
    assert csv_payload["missing_decision_rows"] == 4
    assert "4 scored row(s) missing decision_a or decision_b" in capsys.readouterr().out

    monkeypatch.setattr(
        sys, "argv",
        ["judgesense_score.py", str(jsonl_path), "--bootstrap", "50", "--json", str(out_jsonl)],
    )
    assert scorer.main() == 0
    jsonl_payload = json.loads(out_jsonl.read_text(encoding="utf-8"))
    assert jsonl_payload["missing_decision_rows"] == 4
    assert csv_payload["tasks"]["factuality"]["pair_outcomes"] == {
        "same": 0, "different": 0, "one_unreadable": 4, "both_unreadable": 1
    }
    assert csv_payload["tasks"]["coherence"]["pair_outcomes"] == {
        "same": 1, "different": 0, "one_unreadable": 0, "both_unreadable": 0
    }
    assert csv_payload["dataset_hashes"] == jsonl_payload["dataset_hashes"]
    assert csv_payload["missing_decision_rows"] == jsonl_payload["missing_decision_rows"]


def test_complete_valid_and_invalid_nonblank_decisions_report_zero_missing(tmp_path, monkeypatch, capsys):
    bench = scorer._load_benchmark()
    coh_id = next(p for p, row in bench.items() if row["_task"] == "coherence")
    fact_id = next(p for p, row in bench.items() if row["_task"] == "factuality")
    rows = [
        {"pair_id": coh_id, "decision_a": 0, "decision_b": 5},
        {"pair_id": fact_id, "decision_a": "probably yes", "decision_b": "YES"},
    ]
    preds = tmp_path / "preds.jsonl"
    output = tmp_path / "scores.json"
    preds.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    monkeypatch.setattr(
        sys, "argv",
        ["judgesense_score.py", str(preds), "--bootstrap", "50", "--json", str(output)],
    )
    assert scorer.main() == 0
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["missing_decision_rows"] == 0
    assert "missing decision_a or decision_b" not in capsys.readouterr().out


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
