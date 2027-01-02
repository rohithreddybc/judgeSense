import csv
import json

import pytest

from scripts import judgesense_score as scorer


def test_csv_matches_jsonl(tmp_path):
    ids = [pid for pid, row in scorer._load_benchmark().items() if row["_task"] == "factuality"]
    rows = [
        dict(pair_id=ids[0], decision_a="YES", decision_b="NO"),
        dict(pair_id=ids[1], decision_a="NO", decision_b="NO",
             decision_a_repeat="YES", decision_b_repeat="NO"),
    ]
    source = tmp_path / "predictions.jsonl"
    source.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    sheet = tmp_path / "predictions.CSV"
    with sheet.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[1]))
        writer.writeheader()
        writer.writerows(rows)
    assert scorer.score(sheet, n_bootstrap=50) == scorer.score(source, n_bootstrap=50)


def test_csv_header_with_spaces_after_commas(tmp_path):
    ids = [pid for pid, row in scorer._load_benchmark().items() if row["_task"] == "factuality"]
    rows = [
        dict(pair_id=ids[0], decision_a="YES", decision_b="NO"),
        dict(pair_id=ids[1], decision_a="NO", decision_b="NO",
             decision_a_repeat="YES", decision_b_repeat="NO"),
    ]
    source = tmp_path / "predictions.jsonl"
    source.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    sheet = tmp_path / "predictions.csv"
    sheet.write_text(
        "pair_id, decision_a, decision_b, decision_a_repeat, decision_b_repeat\n"
        f"{ids[0]},YES,NO,,\n"
        f"{ids[1]},NO,NO,YES,NO\n",
        encoding="utf-8",
    )
    assert scorer.score(sheet, n_bootstrap=50) == scorer.score(source, n_bootstrap=50)


def test_csv_requires_decision_headers(tmp_path):
    sheet = tmp_path / "predictions.csv"
    sheet.write_text("pair_id,decision_a\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="decision_b"):
        scorer.score(sheet)


def test_csv_rejects_row_with_extra_columns(tmp_path):
    ids = [pid for pid, row in scorer._load_benchmark().items() if row["_task"] == "factuality"]
    sheet = tmp_path / "predictions.csv"
    sheet.write_text(
        f"pair_id,decision_a,decision_b\n"
        f"{ids[0]},YES,YES\n"
        f"{ids[1]},YES,YES,oops\n",
        encoding="utf-8",
    )
    with pytest.raises(SystemExit, match=r"CSV row on line 3 has more values than the header"):
        scorer.score(sheet, n_bootstrap=50)
