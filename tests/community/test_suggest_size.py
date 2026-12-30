from judgesense_community import __main__ as cli


def test_size_limit(monkeypatch, capsys):
    models = [{"model": "small", "size_gb": 3, "fits": "laptop"},
              {"model": "large", "size_gb": 3.5, "fits": "desktop"}]
    monkeypatch.setattr(cli.suggest, "suggest", lambda: models)

    assert cli.main(["suggest"]) == 0
    assert capsys.readouterr().out == "small  3 GB  laptop\nlarge  3.5 GB  desktop\n"

    assert cli.main(["suggest", "--max-gb", "3"]) == 0
    assert capsys.readouterr().out == "small  3 GB  laptop\n"

    assert cli.main(["suggest", "--max-gb", "2.5"]) == 0
    assert capsys.readouterr().out == "No suggestions of 2.5 GB or less.\n"
