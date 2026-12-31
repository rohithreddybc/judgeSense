import pytest

from scripts import check_my_judge


def test_duplicate_decision_header(tmp_path):
    path = tmp_path / "judge.csv"
    path.write_text("item_id,decision_a,decision_b,decision_b\nx,pass,fail,pass\n")

    with pytest.raises(SystemExit, match="duplicate CSV header: decision_b"):
        check_my_judge._load_rows(path)
