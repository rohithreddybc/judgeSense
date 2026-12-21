"""
JudgeSense Wave C2: Wave C at the provider's default thinking and effort, for three more judges.

Rules: docs/WAVE_C2_PREREGISTRATION.md. This file holds only what differs from src/wavec.py, which stays
byte-identical to the tag waveC-prereg and does all the work. It loads its own copy of that module, so the
settings below never reach Wave C. Use: `python -m src.wavec2 --all ...`, with the options of src/wavec.py.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
from pathlib import Path

_spec = importlib.util.spec_from_file_location("wavec_as_c2", Path(__file__).with_name("wavec.py"))
w = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(w)

w.WAVE = "C2"
w.DOCS_DIR = w._REPO / "docs" / "wave_c2"
w.ROSTER_PATH = w.DOCS_DIR / "roster.json"
w.HASHES_PATH = w.DOCS_DIR / "hashes.json"
w.RESULTS_DIR = w._REPO / "data" / "results_waveC2"
w.PREREG_TAG = "waveC2-prereg"
w.CODE_FILES = ("src/wavec.py", "src/wavec2.py")
w.ROSTER = json.loads(w.ROSTER_PATH.read_text(encoding="utf-8"))
w.CAP_USD = 70.0                                 # with the total of Wave C this stays below the grant of 100 USD
w.Window.__init__.__defaults__ = (w.CAP_USD,)    # a default argument keeps the value of its definition
w.SHORT_LIMIT = 8192                             # the roster's limit: the benchmark never uses a lower one
w.ASSUMED_OUTPUT = dict(w.ASSUMED_OUTPUT, high=1000)     # for --estimate only

_label, _analyse, _write_cost = w.label, w.analyse, w.write_reproduction_cost


def label(run: str) -> str:
    return _label(run).replace("(Wave C,", "(Wave C2,", 1)


def analyse(records, n_boot=None) -> dict:
    out = _analyse(records, n_boot)
    return dict(out, role=out["role"].replace("Wave C:", "Wave C2:", 1))


def write_reproduction_cost(root: Path, out_dir: Path) -> None:
    _write_cost(root, out_dir)
    p = out_dir / "REPRODUCTION_COST.md"
    if p.exists():
        p.write_text(p.read_text(encoding="utf-8").replace("reproducing Wave C\n", "reproducing Wave C2\n", 1),
                     encoding="utf-8")


def git_state() -> dict:
    """The check of src/wavec.py, with the outputs of this wave excluded in place of those of Wave C."""
    def git(*a):
        return subprocess.run(["git", "-C", str(w._REPO), *a], capture_output=True, text=True)
    head = git("rev-parse", "HEAD")
    if head.returncode != 0:
        return {"commit": None, "dirty": None}
    st = git("status", "--porcelain", "--untracked-files=all", "--", ".", ":(exclude)data/results_waveC2",
             ":(exclude)docs/wave_c2/REPRODUCTION_COST.*")
    return {"commit": head.stdout.strip(), "dirty": bool(st.stdout.strip())}


w.label, w.analyse, w.write_reproduction_cost, w.git_state = label, analyse, write_reproduction_cost, git_state

if __name__ == "__main__":
    raise SystemExit(w.main())
