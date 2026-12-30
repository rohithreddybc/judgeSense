import os
import sys

import pytest

from judgesense_community import apps, core


@pytest.mark.parametrize("model", ["", "local/sample"])
def test_opencode_command(monkeypatch, tmp_path, model):
    # Keep the real stdin, working directory and child environment.
    real_exec = apps._exec
    fake = """
import json, os, sys
assert json.loads(os.environ["OPENCODE_PERMISSION"]) == {"*": "deny"}
assert os.environ["OPENCODE_DISABLE_PROJECT_CONFIG"] == "1"
config = json.loads(os.environ["OPENCODE_CONFIG_CONTENT"])
assert config["share"] == "disabled" and config["permission"] == "deny"
agent = config["agent"]["judgesense"]
assert agent["permission"] == "deny" and agent["prompt"] == sys.argv[1]
assert not any(key.endswith("_API_KEY") for key in os.environ)
print(json.dumps({"type": "step_start"}))
print(json.dumps({"type": "reasoning", "part": {"text": "hidden"}}))
print(json.dumps({"type": "text", "part": {"text": sys.stdin.buffer.read().decode("utf-8")}}))
print(json.dumps({"type": "step_finish", "part": {"reason": "stop", "tokens": {"input": 30, "output": 11}}}))
"""

    def fake_exec(args, data, cwd, env):
        assert args[:2] == ["opencode", "run"] and "--pure" in args
        assert args[args.index("--title") + 1] == "JudgeSense"
        assert args[args.index("--format") + 1] == "json"
        assert args[args.index("--agent") + 1] == "judgesense"
        assert "--continue" not in args and "--session" not in args
        assert cwd == str(tmp_path) and data not in args
        model_args = args[args.index("--model"):] if "--model" in args else []
        assert model_args == (["--model", model] if model else [])
        return real_exec([sys.executable, "-c", fake, core.SYSTEM_PROMPT], data, cwd, env)

    monkeypatch.setenv("OPENAI_API_KEY", "unused")
    monkeypatch.setenv("OPENCODE_API_KEY", "unused")
    monkeypatch.setenv("OPENCODE_PERMISSION", '{"*":"allow"}')
    monkeypatch.setattr(apps, "_exec", fake_exec)
    prompt = 'line one\n"café" & <text> ' * 1800
    got = apps.ADAPTERS["opencode"](model, prompt, str(tmp_path))
    assert got["text"] == prompt
    assert got["input_tokens"] == 30 and got["output_tokens"] == 11
    assert got["model_reported"] is None
    assert os.environ["OPENCODE_PERMISSION"] == '{"*":"allow"}'


TEXT = '{"type":"text","part":{"text":"answer"}}\n'
STOP = '{"type":"step_finish","part":{"reason":"stop"}}\n'


@pytest.mark.parametrize("output", [
    STOP + TEXT, TEXT + STOP + TEXT,
    "", "bad-json", TEXT, STOP, '{"type":"text","part":{"text":" "}}\n' + STOP,
    TEXT + STOP + '{"type":"error","error":{"name":"failed"}}\n',
    '{"type":"tool_use","part":{"tool":"read"}}\n' + TEXT + STOP,
    TEXT + '{"type":"step_finish","part":{"reason":"length"}}\n',
])
def test_opencode_rejects_incomplete_or_unsafe_output(monkeypatch, tmp_path, output):
    monkeypatch.setattr(apps, "_exec", lambda *args: (output, 10))
    with pytest.raises(apps.AppError):
        apps.opencode("", "judge", str(tmp_path))


def test_opencode_command_failure(monkeypatch, tmp_path):
    real_exec = apps._exec

    def fail(args, data, cwd, env):
        return real_exec([sys.executable, "-c", "raise SystemExit(7)"], data, cwd, env)

    monkeypatch.setattr(apps, "_exec", fail)
    with pytest.raises(apps.AppError, match="exited with code 7"):
        apps.opencode("", "judge", str(tmp_path))
