"""The public scorer should preserve Unicode when stdout is redirected."""
import json
import os
import subprocess
import sys
from pathlib import Path


def test_redirected_scorer_output_is_utf8(tmp_path):
    root = Path(__file__).resolve().parents[1]
    script = root / "scripts" / "judgesense_score.py"
    predictions = tmp_path / "preds.jsonl"
    benchmark = root / "data" / "v2" / "factuality.jsonl"
    with benchmark.open(encoding="utf-8") as rows:
        pair_id = json.loads(next(rows))["pair_id"]
    predictions.write_text(json.dumps({
        "pair_id": pair_id, "decision_a": "YES", "decision_b": "YES",
    }) + "\n", encoding="utf-8")
    result = subprocess.run(
        [sys.executable, str(script), str(predictions), "--bootstrap", "50"],
        env={**os.environ, "PYTHONIOENCODING": "cp1252"},
        capture_output=True,
    )
    assert result.returncode == 0, result.stderr
    assert "ΔJSS" in result.stdout.decode("utf-8")
