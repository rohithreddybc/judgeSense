"""The public scorer must fail rather than report success with no matched rows."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

# Use the real scorer and metrics with a tiny synthetic benchmark, no API calls.
ROOT = Path(__file__).resolve().parent.parent
SCORER = ROOT / "scripts" / "judgesense_score.py"
PAIR_ID = "fact_v2_0001"


class TestScorerEmptyResults(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.data = self.root / "v2"
        self.data.mkdir()
        (self.data / "factuality.jsonl").write_text(
            json.dumps({"pair_id": PAIR_ID, "item_id": "item_1"}) + "\n",
            encoding="utf-8",
        )
        self.preds = self.root / "predictions.jsonl"
        self.output = self.root / "report.json"

    def run_scorer(self, rows, *args):
        content = (
            rows
            if isinstance(rows, str)
            else "\n".join(json.dumps(row) for row in rows)
        )
        self.preds.write_text(content, encoding="utf-8")
        # Override only the data directory; execute the real CLI entry point.
        code = (
            "import runpy, sys; from pathlib import Path; "
            "ns = runpy.run_path(sys.argv.pop(1)); "
            "ns['main'].__globals__['DATA'] = Path(sys.argv.pop(1)); "
            "raise SystemExit(ns['main']())"
        )
        return subprocess.run(
            [
                sys.executable,
                "-c",
                code,
                str(SCORER),
                str(self.data),
                str(self.preds),
                "--bootstrap",
                "10",
                "--json",
                str(self.output),
                *args,
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )

    def assert_empty_predictions(self, result):
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("predictions file is empty", result.stderr.lower())
        self.assertNotIn("no predictions matched", result.stderr.lower())
        self.assertNotIn("Traceback", result.stderr)
        self.assertFalse(self.output.exists())

    def assert_no_matches(self, result):
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("no predictions matched", result.stderr.lower())
        self.assertIn("pair_id", result.stderr)
        self.assertIn(PAIR_ID, result.stderr)
        self.assertNotIn("Traceback", result.stderr)
        self.assertFalse(self.output.exists())

    def test_empty_file(self):
        self.assert_empty_predictions(self.run_scorer([]))

    def test_blank_lines_only_file(self):
        self.assert_empty_predictions(self.run_scorer("\n  \t\n\n"))

    def test_unknown_pair_id(self):
        self.assert_no_matches(self.run_scorer([{"pair_id": "unknown"}]))

    def test_task_filter_excludes_matching_row(self):
        self.assert_no_matches(
            self.run_scorer([{"pair_id": PAIR_ID}], "--task", "coherence")
        )

    def test_matched_row_still_scores(self):
        result = self.run_scorer(
            [{"pair_id": PAIR_ID, "decision_a": "YES", "decision_b": "YES"}]
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(self.output.read_text(encoding="utf-8"))
        self.assertEqual(report["tasks"]["factuality"]["n_rows"], 1)
        self.assertEqual(report["tasks"]["factuality"]["jss"], 1.0)


if __name__ == "__main__":
    unittest.main()
