"""The public scorer must agree with the pipeline that produced the paper.

scripts/judgesense_score.py exists so a third party can compute ΔJSS on their
own judge without our provider clients, our keys, or our runner. It is a second
implementation of the same measurement, which makes it worth exactly as much as
its agreement with the first: a scorer that quietly disagrees with the published
numbers would have every outside user reporting figures incomparable to ours.

This runs the shipped scorer over committed judge output and checks it lands on
the committed metrics.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

_spec = importlib.util.spec_from_file_location(
    "judgesense_score", ROOT / "scripts" / "judgesense_score.py")
scorer = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(scorer)

JUDGE = "claude-haiku"
SUMMARY = ROOT / "data" / "results_v2" / "metrics_summary.json"


def _predictions(tmp_path: Path, tasks) -> Path:
    rows = []
    for task in tasks:
        raw = ROOT / "data" / "results_v2" / "raw" / f"{JUDGE}_{task}.jsonl"
        if not raw.exists():
            pytest.skip(f"{raw.name} not present")
        for line in raw.open(encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            rows.append({
                "pair_id": r["pair_id"],
                "decision_a": r.get("decision_a"),
                "decision_b": r.get("decision_b"),
                "decision_a_repeat": r.get("decision_a_repeat"),
                "decision_b_repeat": r.get("decision_b_repeat"),
            })
    path = tmp_path / "preds.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    return path


def test_scorer_rejects_directory_as_predictions_file(tmp_path, monkeypatch):
    out_json = tmp_path / "out.json"
    monkeypatch.setattr(
        sys, "argv", ["judgesense_score.py", str(tmp_path), "--json", str(out_json)]
    )

    with pytest.raises(SystemExit) as exc_info:
        scorer.main()

    assert exc_info.value.code == f"expected a file, got a directory: {tmp_path}"
    assert not out_json.exists()


def test_scorer_rejects_directory_as_json_output(tmp_path, monkeypatch):
    preds = tmp_path / "preds.jsonl"
    preds.write_text("", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["judgesense_score.py", str(preds), "--json", str(tmp_path)])
    with pytest.raises(SystemExit) as exc_info:
        scorer.main()
    assert exc_info.value.code == f"--json expects a file, got a directory: {tmp_path}"


@pytest.mark.parametrize("task", ["factuality", "coherence"])
def test_scorer_reproduces_the_committed_metrics(tmp_path, task):
    if not SUMMARY.exists():
        pytest.skip("metrics_summary.json not present")
    committed = json.loads(SUMMARY.read_text(encoding="utf-8"))
    cell = committed.get(JUDGE, {}).get(task)
    if not cell or not (cell.get("jss_repeat_delta") or {}).get("delta"):
        pytest.skip(f"no committed delta for {JUDGE}/{task}")

    got = scorer.score(_predictions(tmp_path, [task]), only_task=task,
                       n_bootstrap=200)["tasks"][task]
    exp = cell["jss_repeat_delta"]

    assert got["jss"] == pytest.approx(cell["jss_strict"], abs=1e-4)
    assert got["jss_repeat"] == pytest.approx(exp["jss_rep"], abs=1e-4)
    assert got["delta_jss"] == pytest.approx(exp["delta"], abs=1e-4)


def test_missing_repeat_arms_yield_no_delta_and_say_why(tmp_path):
    """Raw JSS without a ceiling cannot separate wording sensitivity from a
    judge that disagrees with itself. The tool must refuse to imply otherwise."""
    path = tmp_path / "p.jsonl"
    raw = ROOT / "data" / "results_v2" / "raw" / f"{JUDGE}_factuality.jsonl"
    if not raw.exists():
        pytest.skip("no committed output")
    rows = []
    for line in raw.open(encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            rows.append({"pair_id": r["pair_id"], "decision_a": r.get("decision_a"),
                         "decision_b": r.get("decision_b")})
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")

    got = scorer.score(path, only_task="factuality", n_bootstrap=100)["tasks"]["factuality"]
    assert got["delta_jss"] is None
    assert "repeat" in got["note"].lower()


def test_unrecognised_labels_are_malformed_not_coerced(tmp_path):
    """The paper's parser never rounds an unmappable answer to the nearest
    label; neither may the public scorer, or outside numbers would be inflated
    relative to ours."""
    bench = scorer._load_benchmark()
    pid = next(p for p, r in bench.items() if r["_task"] == "factuality")
    path = tmp_path / "p.jsonl"
    path.write_text(json.dumps(
        {"pair_id": pid, "decision_a": "probably yes", "decision_b": "YES"}),
        encoding="utf-8")
    got = scorer.score(path, only_task="factuality", n_bootstrap=50)["tasks"]["factuality"]
    assert got["malformed_rate"] == pytest.approx(0.5)


def test_pair_outcomes_in_text_and_json(tmp_path, monkeypatch, capsys):
    pairs = [
        ("factuality", " yes ", "YES"),
        ("factuality", "NO", "YES"),
        ("factuality", "YES.", "NO"),
        ("factuality", "YES", None),
        ("factuality", "?", "?"),
        ("coherence", 3, "3"),
    ]
    bench = {str(i): {"_task": task} for i, (task, _, _) in enumerate(pairs)}
    monkeypatch.setattr(scorer, "_load_benchmark", lambda *_: bench)
    rows = [
        {"pair_id": str(i), "decision_a": a, "decision_b": b, "decision_a_repeat": a}
        for i, (_, a, b) in enumerate(pairs)
    ]
    preds = tmp_path / "preds.jsonl"
    output = tmp_path / "out.json"
    preds.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    monkeypatch.setattr(
        sys,
        "argv",
        ["judgesense_score.py", str(preds), "--bootstrap", "20", "--json", str(output)],
    )
    assert scorer.main() == 0

    tasks = json.loads(output.read_text(encoding="utf-8"))["tasks"]
    fact = tasks["factuality"]
    assert fact["jss"] == 0.2
    assert fact["jss_repeat"] == 0.6
    assert fact["delta_jss"] == -0.4
    assert fact["malformed_rate"] == 0.4
    assert fact["pair_outcomes"] == {
        "same": 1,
        "different": 1,
        "one_unreadable": 2,
        "both_unreadable": 1,
    }
    assert tasks["coherence"]["pair_outcomes"] == {
        "same": 1,
        "different": 0,
        "one_unreadable": 0,
        "both_unreadable": 0,
    }
    for task in tasks.values():
        assert sum(task["pair_outcomes"].values()) == task["n_rows"]
    text = capsys.readouterr().out
    assert (
        "factuality: same=1, different=1, one unreadable=2, both unreadable=1" in text
    )
    assert "coherence: same=1, different=0, one unreadable=0, both unreadable=0" in text


def test_scorer_accepts_utf8_bom_predictions(tmp_path):
    bench = scorer._load_benchmark()
    pid = next(p for p, r in bench.items() if r["_task"] == "factuality")
    row = json.dumps({"pair_id": pid, "decision_a": "YES", "decision_b": "YES"})
    plain = tmp_path / "plain.jsonl"
    plain.write_text(row, encoding="utf-8")
    bom = tmp_path / "bom.jsonl"
    bom.write_bytes(b"\xef\xbb\xbf" + row.encode("utf-8"))
    expected = scorer.score(plain, only_task="factuality", n_bootstrap=50)
    got = scorer.score(bom, only_task="factuality", n_bootstrap=50)
    assert got["tasks"]["factuality"] == expected["tasks"]["factuality"]
