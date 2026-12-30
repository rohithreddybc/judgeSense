"""Report stable hashes of the actual benchmark files the scorer loaded."""
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "judgesense_score_hash_test", ROOT / "scripts" / "judgesense_score.py")
scorer = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(scorer)

# Literal Unicode line separator inside a JSON string must not split the row.
FACT = ('{"pair_id":"fact_synth_1","note":"A\u2028B"}\n'
        '{"pair_id":"fact_synth_2"}\n').encode("utf-8")
COHERENCE = b'{"pair_id":"coherence_synth_1"}\n'


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    data = tmp_path / "v2"
    data.mkdir()
    (data / "coherence.jsonl").write_bytes(COHERENCE)
    (data / "relevance.jsonl").write_bytes(b"")
    # preference.jsonl deliberately absent.
    predictions = tmp_path / "predictions.jsonl"
    predictions.write_text("\n".join(json.dumps(row) for row in [
        {"pair_id": "fact_synth_1", "decision_a": "YES", "decision_b": "YES"},
        {"pair_id": "fact_synth_2", "decision_a": "NO", "decision_b": "YES"},
        {"pair_id": "coherence_synth_1", "decision_a": "3", "decision_b": "3"},
    ]), encoding="utf-8")
    monkeypatch.setattr(scorer, "DATA", data)
    return data, predictions


@pytest.mark.parametrize("payload,normalized", [
    (FACT, FACT),
    (FACT.replace(b"\n", b"\r\n"), FACT),
    (FACT.replace(b"\n", b"\r\n", 1), FACT),
    (FACT.replace(b"A", b"Z"), FACT.replace(b"A", b"Z")),
    (FACT + b"\n", FACT + b"\n"),
    (FACT.replace(b"\n", b"\r", 1), FACT.replace(b"\n", b"\r", 1)),
    (FACT[:-1], FACT[:-1]),
], ids=["lf", "crlf", "mixed", "changed-byte", "blank-row", "lone-cr", "no-final-newline"])
def test_json_hashes(inputs, tmp_path, monkeypatch, payload, normalized):
    data, predictions = inputs
    (data / "factuality.jsonl").write_bytes(payload)
    output = tmp_path / "score.json"
    monkeypatch.setattr(sys, "argv", ["judgesense_score.py", str(predictions),
        "--task", "factuality", "--bootstrap", "10", "--json", str(output)])
    assert scorer.main() == 0
    result = json.loads(output.read_text(encoding="utf-8"))
    assert set(result["tasks"]) == {"factuality"}
    assert result["tasks"]["factuality"]["n_rows"] == 2
    assert result["tasks"]["factuality"]["jss"] == 0.5
    assert result["dataset_hashes"] == {
        "data/v2/factuality.jsonl": hashlib.sha256(normalized).hexdigest(),
        "data/v2/coherence.jsonl": hashlib.sha256(COHERENCE).hexdigest(),
        "data/v2/relevance.jsonl": hashlib.sha256(b"").hexdigest(),
    }


def test_hashes_match_full_and_single_task(inputs):
    data, predictions = inputs
    (data / "factuality.jsonl").write_bytes(FACT)
    full = scorer.score(predictions, n_bootstrap=10)
    selected = scorer.score(predictions, only_task="factuality", n_bootstrap=10)
    assert set(full["tasks"]) == {"factuality", "coherence"}
    assert full["dataset_hashes"] == selected["dataset_hashes"]
    assert full["tasks"]["factuality"] == selected["tasks"]["factuality"]
