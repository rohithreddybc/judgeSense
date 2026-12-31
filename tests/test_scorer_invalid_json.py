"""Malformed JSON lines in a predictions file must exit with file and line number."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

_spec = importlib.util.spec_from_file_location(
    "judgesense_score", ROOT / "scripts" / "judgesense_score.py"
)
scorer = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(scorer)


def test_invalid_json_line_exits_with_file_and_line_number(tmp_path, monkeypatch):
    bench = {
        "fact_synth_0001": {
            "pair_id": "fact_synth_0001",
            "item_id": "item_0001",
            "prompt_pair_id": "pp_0001",
            "_task": "factuality",
        }
    }
    monkeypatch.setattr(scorer, "_load_benchmark", lambda *_: bench)

    preds = tmp_path / "preds.jsonl"
    out_json = tmp_path / "out.json"
    payload_marker = "SENSITIVE_PAYLOAD_MARKER"
    preds.write_text(
        json.dumps(
            {
                "pair_id": "fact_synth_0001",
                "decision_a": "YES",
                "decision_b": "YES",
            }
        )
        + "\n\n"
        + f'{{"pair_id": "{payload_marker}", broken\n',
        encoding="utf-8",
    )

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "judgesense_score.py",
            str(preds),
            "--task",
            "factuality",
            "--bootstrap",
            "10",
            "--json",
            str(out_json),
        ],
    )

    with pytest.raises(SystemExit) as exc_info:
        scorer.main()

    msg = str(exc_info.value)
    assert isinstance(exc_info.value.code, str)
    assert preds.name in msg
    assert "line 3" in msg
    assert payload_marker not in msg
    assert "Traceback" not in msg
    assert exc_info.value.__cause__ is None
    assert exc_info.value.__suppress_context__ is True
    assert not out_json.exists()


@pytest.mark.parametrize("line", ['["PAYLOAD_MARKER", 2]', '"PAYLOAD_MARKER"', "3", "null"])
def test_line_that_is_not_an_object_exits_with_file_and_line_number(
    tmp_path, monkeypatch, line
):
    preds = tmp_path / "preds.jsonl"
    out_json = tmp_path / "out.json"
    preds.write_text(
        '{"pair_id": "fact_v2_0001", "decision_a": "YES", "decision_b": "YES"}\n\n'
        + line + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        sys, "argv", ["judgesense_score.py", str(preds), "--json", str(out_json)]
    )

    with pytest.raises(SystemExit) as exc_info:
        scorer.main()

    msg = str(exc_info.value)
    assert "expected a JSON object" in msg
    assert preds.name in msg
    assert "line 3" in msg
    assert "PAYLOAD_MARKER" not in msg
    assert not out_json.exists()


def test_benchmark_json_decode_error_is_not_converted_to_system_exit(
    tmp_path, monkeypatch
):
    data_dir = tmp_path / "v2"
    data_dir.mkdir()
    (data_dir / "factuality.jsonl").write_text("{not valid json\n", encoding="utf-8")

    preds = tmp_path / "preds.jsonl"
    preds.write_text("", encoding="utf-8")

    monkeypatch.setattr(scorer, "DATA", data_dir)
    monkeypatch.setattr(sys, "argv", ["judgesense_score.py", str(preds)])

    with pytest.raises(json.JSONDecodeError):
        scorer.main()
