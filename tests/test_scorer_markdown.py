"""--markdown prints the scorer table as Markdown; plain output is unchanged."""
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


def _run(tmp_path, monkeypatch, capsys, *extra_args):
    bench = scorer._load_benchmark()
    pid = next(p for p, r in bench.items() if r["_task"] == "factuality")
    preds = tmp_path / "preds.jsonl"
    preds.write_text(
        json.dumps({
            "pair_id": pid,
            "decision_a": "YES",
            "decision_b": "YES",
            "decision_a_repeat": "YES",
            "decision_b_repeat": "YES",
        }),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["judgesense_score.py", str(preds), "--task", "factuality",
         "--bootstrap", "50", *extra_args],
    )
    assert scorer.main() == 0
    return capsys.readouterr().out


def test_markdown_flag_prints_markdown_table(tmp_path, monkeypatch, capsys):
    out = _run(tmp_path, monkeypatch, capsys, "--markdown")
    lines = [line for line in out.splitlines() if line.startswith("|")]
    assert lines[0] == (
        "| task | n | repeats | cov | JSS | ceiling | dJSS | 95% CI | malformed |"
    )
    assert lines[1] == "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |"
    # Same numbers as the plain table for this single agreeing row.
    assert lines[2].startswith("| factuality | 1 | 1/1 |")
    assert "| 1.0000 | 1.0000 | +0.0000 |" in lines[2]
    assert lines[2].endswith("| 0.000 |")
    # The plain fixed-width table is not printed alongside it.
    assert "------" not in out


def test_plain_output_has_no_markdown_table(tmp_path, monkeypatch, capsys):
    out = _run(tmp_path, monkeypatch, capsys)
    assert "|" not in out
    assert "factuality" in out
    assert "1.0000" in out
