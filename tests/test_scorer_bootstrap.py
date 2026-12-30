"""The scorer CLI rejects nonpositive bootstrap counts before scoring."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCORER = ROOT / "scripts" / "judgesense_score.py"


@pytest.fixture
def predictions(tmp_path):
    path = tmp_path / "predictions.jsonl"
    path.write_text(json.dumps({
        "pair_id": "fact_v2_0001",
        "decision_a": "YES",
        "decision_b": "YES",
    }) + "\n", encoding="utf-8")
    return path


@pytest.mark.parametrize("count", ["0", "-1"])
def test_cli_rejects_nonpositive_bootstrap(predictions, tmp_path, count):
    output = tmp_path / "report.json"
    result = subprocess.run(
        [sys.executable, str(SCORER), str(predictions), "--bootstrap", count,
         "--json", str(output)],
        capture_output=True, text=True, encoding="utf-8", check=False,
    )

    assert result.returncode != 0
    assert result.stderr.strip() == "--bootstrap must be at least 1"
    assert result.stdout == ""
    assert not output.exists()


def test_cli_accepts_one_bootstrap_sample(predictions, tmp_path):
    output = tmp_path / "report.json"
    result = subprocess.run(
        [sys.executable, str(SCORER), str(predictions), "--bootstrap", "1",
         "--json", str(output)],
        capture_output=True, text=True, encoding="utf-8", check=False,
    )

    assert result.returncode == 0, result.stderr
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["tasks"]["factuality"]["n_rows"] == 1
    assert report["tasks"]["factuality"]["jss"] == 1.0


def test_json_creates_missing_parents(predictions, tmp_path):
    output = tmp_path / "results" / "nested" / "report.json"
    result = subprocess.run(
        [sys.executable, str(SCORER), str(predictions), "--bootstrap", "1",
         "--json", str(output)],
        capture_output=True, text=True, encoding="utf-8",
    )

    assert result.returncode == 0, result.stderr
    task = json.loads(output.read_text(encoding="utf-8"))["tasks"]["factuality"]
    assert task["n_rows"] == 1
    assert task["jss"] == 1.0
