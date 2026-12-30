import json

import pytest

from judgesense_community import __main__ as cli


@pytest.mark.parametrize("models", [
    [],
    [{"model": "z", "size_gb": 1}, {"model": "a", "size_gb": 2}],
])
def test_suggest_json(models, monkeypatch, capsys):
    monkeypatch.setattr(cli.suggest, "suggest", lambda: models)
    assert cli.main(["suggest", "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == models


@pytest.mark.parametrize("limit, names", [("1", ["z"]), ("0.5", [])])
def test_suggest_json_with_size_limit(limit, names, monkeypatch, capsys):
    models = [{"model": "z", "size_gb": 1}, {"model": "a", "size_gb": 2}]
    monkeypatch.setattr(cli.suggest, "suggest", lambda: models)
    assert cli.main(["suggest", "--json", "--max-gb", limit]) == 0
    assert [m["model"] for m in json.loads(capsys.readouterr().out)] == names
