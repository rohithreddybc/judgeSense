import pytest

from judgesense_community import apps


@pytest.mark.parametrize("model", ["", "test-model"])
def test_copilot(monkeypatch, tmp_path, model):
    def fake_exec(args, prompt, cwd):
        assert args[0] == "copilot"
        assert args[args.index("--available-tools") + 1] == "--deny-tool=read"
        assert "--disable-builtin-mcps" in args and "--no-custom-instructions" in args
        assert "--silent" in args and "--prompt" in args
        assert args[args.index("--prompt") + 1] == "judge"
        assert prompt == "" and cwd == str(tmp_path)
        if model:
            assert args[-2:] == ["--model", model]
        else:
            assert "--model" not in args
        return "YES\n", 42

    monkeypatch.setattr(apps, "_exec", fake_exec)
    assert apps.ADAPTERS["copilot"](model, "judge", str(tmp_path)) == apps._result("YES", 42)
