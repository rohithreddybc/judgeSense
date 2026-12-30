"""Protect the input before reading predictions or writing the report."""
import subprocess
import sys
from pathlib import Path

import pytest

SCORER = Path(__file__).resolve().parents[1] / "scripts" / "judgesense_score.py"


@pytest.mark.parametrize("alias", ["same", "hardlink"])
def test_rejects_predictions_as_output(tmp_path, alias):
    predictions = tmp_path / "predictions.jsonl"
    predictions.write_bytes(b"invalid JSON")
    output = predictions
    if alias == "hardlink":
        output = tmp_path / "report.json"
        output.hardlink_to(predictions)

    result = subprocess.run(
        [sys.executable, str(SCORER), str(predictions), "--json", str(output)],
        capture_output=True, text=True,
    )

    assert result.returncode != 0
    assert result.stderr.splitlines() == ["--json must point to a different file from the predictions"]
    assert result.stdout == ""
    assert predictions.read_bytes() == b"invalid JSON"
