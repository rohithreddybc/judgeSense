"""Offline simulation of Wave C2 in credit window 1, with the simulation of Wave C applied to src/wavec2.py.

    python docs/wave_c2/simulate_window.py MINUTES_PER_BATCH OUTPUT_FACTOR [START]

A factor of 1 is 600 output tokens per call for Haiku 5.5 and 1,000 for the other two judges.
"""
import runpy
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "src")]
import src  # noqa: E402
from src.wavec2 import w  # noqa: E402

src.wavec = sys.modules["src.wavec"] = w
runpy.run_path(str(REPO / "docs" / "wave_c" / "simulate_window.py"), run_name="__main__")
