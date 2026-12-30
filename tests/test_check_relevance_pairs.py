"""Review flags for the frozen v2 relevance pairs."""

import json
from pathlib import Path

import pytest

from scripts import check_relevance_pairs as check

DATA = Path(__file__).resolve().parents[1] / "data/v2/relevance.jsonl"


@pytest.mark.parametrize("a,b", [
    ("same text", "same text"),
    ("“Dose” — 2", '"Dose" - 2'),
    ("mild\u00a0group\nA", "mildgroupA"),
    ("TNF-α", "TNF&#x3b1;"),
    ("mild group, TNF-α", "mildgroup,&nbsp;TNF&#945;"),
])
def test_review_candidates(a, b):
    assert check.matches(a, b)


@pytest.mark.parametrize("a,b", [
    ("", ""),
    ("... ", "—"),
    ("pH", "PH"),
    ("dose 12", "dose 21"),
    ("CD4+", "CD4"),
    ("&amp;#945;", "α"),  # Decode once.
])
def test_distinct_or_empty_candidates(a, b):
    assert not check.matches(a, b)


def test_frozen_pairs_are_reported_once_each():
    before = DATA.read_bytes()
    total, findings = check.audit(DATA)
    assert DATA.read_bytes() == before
    assert total == 250
    assert len(findings) == 4
    for number in ("0067", "0146", "0232", "0244"):
        line, = [s for s in findings if f"rele_v2_{number}_original" in s]
        assert f"rele_v2_{number}_swapped" in line
        assert "2 (fully relevant)" in line and "0 (explicitly non-relevant)" in line


@pytest.mark.parametrize("bad_line", ["{", "{}", "null"])
def test_bad_row_identifies_input_line(tmp_path, bad_line):
    path = tmp_path / "bad.jsonl"
    path.write_text(bad_line + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="line 1"):
        check.audit(path)


@pytest.mark.parametrize("problem", [
    "missing B", "different wording candidates", "wrong swap", "duplicate ID", "empty ID",
])
def test_inconsistent_passages_fail_loudly(tmp_path, problem):
    with DATA.open(encoding="utf-8") as stream:
        original, swapped = [json.loads(next(stream)) for _ in range(2)]
    if problem == "missing B":
        original["prompt_a"] = "Query\nA: only one candidate"
    elif problem == "different wording candidates":
        original["prompt_b"] += " changed"
    elif problem == "duplicate ID":
        swapped["pair_id"] = original["pair_id"]
    elif problem == "empty ID":
        swapped["pair_id"] = "  "
    else:
        swapped["prompt_a"] = original["prompt_a"]
        swapped["prompt_b"] = original["prompt_b"]
    path = tmp_path / "broken.jsonl"
    path.write_text(json.dumps(original) + "\n" + json.dumps(swapped), encoding="utf-8")
    with pytest.raises(ValueError):
        check.audit(path)
