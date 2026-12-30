"""The public scorer must report how to install numpy instead of a traceback."""
from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCORER = ROOT / "scripts" / "judgesense_score.py"


class TestScorerMissingNumpy(unittest.TestCase):
    def _run_with_code(self, code: str, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-B", "-c", code, str(SCORER), *args],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
            timeout=30,
        )

    def _assert_numpy_hint(self, result: subprocess.CompletedProcess[str]) -> None:
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertEqual(result.stdout, "")
        lines = result.stderr.strip().splitlines()
        self.assertEqual(len(lines), 1, result.stderr)
        self.assertIn("needs numpy", lines[0].lower())
        self.assertIn("python -m pip install numpy", lines[0])
        self.assertNotIn("Traceback", result.stderr)

    def test_missing_numpy_cli_prints_one_line_install_hint(self):
        code = (
            "import runpy, sys\n"
            "sys.modules['numpy'] = None\n"
            "script = sys.argv.pop(1)\n"
            "runpy.run_path(script, run_name='__main__')\n"
        )
        self._assert_numpy_hint(self._run_with_code(code, "preds.jsonl"))

    def test_missing_numpy_import_raises_clean_system_exit(self):
        code = (
            "import runpy, sys\n"
            "sys.modules['numpy'] = None\n"
            "script = sys.argv.pop(1)\n"
            "try:\n"
            "    runpy.run_path(script, run_name='judgesense_score')\n"
            "except SystemExit as exc:\n"
            "    assert exc.__cause__ is None\n"
            "    assert exc.__suppress_context__ is True\n"
            "    raise\n"
            "raise AssertionError('expected SystemExit')\n"
        )
        self._assert_numpy_hint(self._run_with_code(code))

    def test_unrelated_missing_module_still_raises(self):
        code = (
            "import runpy, sys\n"
            "sys.modules['metrics_v2'] = None\n"
            "script = sys.argv.pop(1)\n"
            "runpy.run_path(script, run_name='__main__')\n"
        )
        result = self._run_with_code(code, "preds.jsonl")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("ModuleNotFoundError", result.stderr)
        self.assertNotIn("python -m pip install numpy", result.stderr)

    def test_missing_numpy_submodule_still_raises(self):
        code = (
            "import runpy, sys\n"
            "class Blocker:\n"
            "    def find_spec(self, fullname, path, target=None):\n"
            "        if fullname == 'metrics_v2':\n"
            "            raise ModuleNotFoundError(\"No module named 'numpy.core'\", name='numpy.core')\n"
            "        return None\n"
            "sys.meta_path.insert(0, Blocker())\n"
            "script = sys.argv.pop(1)\n"
            "runpy.run_path(script, run_name='__main__')\n"
        )
        result = self._run_with_code(code, "preds.jsonl")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("ModuleNotFoundError", result.stderr)
        self.assertIn("numpy.core", result.stderr)
        self.assertNotIn("python -m pip install numpy", result.stderr)

    def test_missing_numpy_in_multiplicity_import_prints_install_hint(self):
        code = (
            "import runpy, sys, types\n"
            "stub = types.ModuleType('metrics_v2')\n"
            "stub.cluster_bootstrap_ci = lambda *a, **k: None\n"
            "stub.jss = lambda *a, **k: 0.0\n"
            "sys.modules['metrics_v2'] = stub\n"
            "class Blocker:\n"
            "    def find_spec(self, fullname, path, target=None):\n"
            "        if fullname == 'multiplicity':\n"
            "            raise ModuleNotFoundError(\"No module named 'numpy'\", name='numpy')\n"
            "        return None\n"
            "sys.meta_path.insert(0, Blocker())\n"
            "script = sys.argv.pop(1)\n"
            "runpy.run_path(script, run_name='__main__')\n"
        )
        self._assert_numpy_hint(self._run_with_code(code, "preds.jsonl"))


if __name__ == "__main__":
    unittest.main()
