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
