import ast
import base64
import hashlib
import json
import random
import shutil
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from judgesense_community import __main__ as cli  # noqa: E402
from judgesense_community import apps, batch, board, core, run, submit, suggest, validate  # noqa: E402

CONSTANT = {"factuality": "YES", "coherence": "1", "preference": "A", "relevance": "A"}


class Fake(BaseHTTPRequestHandler):
    calls, fail_after, payloads = 0, None, []

    def log_message(self, *a):
        pass

    def _send(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/api/version":
            self._send(200, {"version": "0.0.1"})
        else:
            self._send(200, {"models": [{"name": "fake:1b", "digest": "abc123",
                                         "details": {"quantization_level": "Q4_K_M"}}]})

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/api/show":
            return self._send(200, {"capabilities": ["completion", "thinking"]})
        Fake.calls += 1
        Fake.payloads.append(req)
        if Fake.fail_after is not None and Fake.calls > Fake.fail_after:
            return self._send(400, {"error": "boom"})
        time.sleep(int(hashlib.sha256(f"{Fake.calls}".encode()).hexdigest(), 16) % 4 / 1000)
        text = "YES" if "YES" in req["messages"][1]["content"] else "3"
        self._send(200, {"message": {"content": f"<think>no</think>{text}"}, "done_reason": "stop"})


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setattr(suggest, "open_titles", lambda: [])


@pytest.fixture
def server(monkeypatch):
    monkeypatch.setattr(run, "BACKOFF", 0)
    Fake.calls, Fake.fail_after, Fake.payloads = 0, None, []
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_port}"
    httpd.shutdown()
    httpd.server_close()


def quiet(*_):
    pass


def local(server, root, set_name="smoke", **kw):
    return run.run("local", "fake:1b", "Alice", set_name, base_url=server, hardware="test box",
                   root=root, progress=quiet, **kw)


def make(root, handle="alice", set_name="share", share=1, answer=None, seed=1, model="fake:1b", **over):
    """Write a synthetic, finished local submission."""
    share = share if set_name == "share" else None
    rng = random.Random(seed)
    lines = []
    for r in core.load_rows(set_name, share):
        v = (answer or CONSTANT)[r["task_type"]]
        lines.append({"pair_id": r["pair_id"], "task": r["task_type"], **{k: v for k in core.REPLY_KEYS},
                      "finish": ["stop"] * 4, "ms": [rng.randrange(100000) for _ in range(4)]})
    sub = apps.base_submission(set_name, share, handle, "", "", "local", model)
    sub.update(model_revision="abc", quantization="Q4", server="ollama", server_version="1",
               temperature=0, seed=0, max_tokens=1024, thinking="none",
               started_at="2026-01-01T00:00:00Z", finished_at="2026-01-01T01:00:00Z")
    sub.update(over)
    folder = root / "community" / "results" / sub["id"]
    apps.write_folder(folder, sub, lines)
    return folder


def write(folder, sub, lines):
    (folder / "submission.json").write_bytes((json.dumps(sub, indent=2) + "\n").encode())
    (folder / "replies.jsonl").write_bytes("".join(json.dumps(x) + "\n" for x in lines).encode())


def read(folder):
    return (json.loads((folder / "submission.json").read_text("utf-8")),
            [json.loads(x) for x in (folder / "replies.jsonl").read_text("utf-8").splitlines()])


def answer_all(prompt, skip=0, answer="3"):
    """One JSON line per item: YES for factuality items, `answer` for coherence items."""
    items = [part.split(" -----", 1) for part in prompt.split("----- ITEM ")[1:]]
    return "\n".join(json.dumps({"id": i, "answer": "YES" if "YES" in text else answer})
                     for i, text in items[skip:])


def test_system_prompt_matches_evaluate():
    tree = ast.parse((ROOT / "src" / "evaluate.py").read_text("utf-8"))
    value = next(n.value.value for n in ast.walk(tree) if isinstance(n, ast.Assign)
                 and getattr(n.targets[0], "id", "") == "_SYSTEM_PROMPT")
    assert value == core.SYSTEM_PROMPT


def test_shares_partition():
    seen = [r["pair_id"] for k in range(1, 11) for r in core.load_rows("share", k)]
    assert len(seen) == len(set(seen)) == 500
    assert len(core.load_rows("share", 3)) == 50 and len(core.load_rows("smoke")) == 10


def test_end_to_end_smoke(server, tmp_path):
    folder = local(server, tmp_path)
    assert validate.validate_dir(folder, "alice", folder.parent, allow_smoke=True) == []
    assert validate.validate_dir(folder)  # smoke cannot be submitted
    sub, lines = read(folder)
    assert len(lines) == 10 and sub["thinking"] == "off" and sub["quantization"] == "Q4_K_M"
    assert "<think>" not in lines[0]["reply_a"]
    first = Fake.payloads[0]
    assert first["think"] is False and first["options"] == {
        "temperature": 0, "seed": 0, "num_predict": 1024, "num_ctx": 8192}


def test_resume(server, tmp_path):
    Fake.fail_after = 30
    with pytest.raises(run.RunError):
        local(server, tmp_path)
    folder = tmp_path / "community" / "results" / "fake-1b--alice--smoke"
    assert len(read(folder)[1]) == 7
    with open(folder / "replies.jsonl", "ab") as fh:
        fh.write(b'{"pair_id": "half')
    Fake.fail_after, Fake.calls = None, 0
    local(server, tmp_path)
    assert Fake.calls == 3 * 4
    assert validate.validate_dir(folder, allow_smoke=True) == []
    with pytest.raises(run.RunError, match="cannot resume"):
        local(server, tmp_path, think="on")


def test_clear_messages_and_local_only(server, tmp_path):
    with pytest.raises(run.RunError, match="ollama pull other:7b"):
        run.run("local", "other:7b", "a", "smoke", base_url=server, root=tmp_path)
    with pytest.raises(run.RunError, match="this computer"):
        run.run("local", "m", "a", "smoke", server="openai", base_url="http://example.com/v1", root=tmp_path)


def test_go_share_non_interactive(server, tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(sys, "stdin", None)
    a = cli.parser().parse_args(["go", "--local-model", "fake:1b", "--github", "smoke-test", "--university", "",
                                 "--company", "", "--base-url", server, "--no-submit", "--yes"])
    assert cli.go(a, True, root=tmp_path) == 0
    out = capsys.readouterr().out
    assert "Your share: 1 of 10" in out and "repeat agreement" in out and Fake.calls == 200
    a = cli.parser().parse_args(["go", "--github", "alice"])
    assert cli.go(a, True, root=tmp_path) == 2
    assert "an engine" in capsys.readouterr().err


def test_menu(server, monkeypatch, capsys):
    monkeypatch.setattr(shutil, "which", lambda _: None)
    a = cli.parser().parse_args(["go", "--base-url", server])
    cli._menu(a, lambda _: "1")
    assert a.local_model == "fake:1b" and "200 short local calls" in capsys.readouterr().out


def test_app_mode(tmp_path, monkeypatch):
    seen = []

    def fake(model, prompt, workdir):
        seen.append(prompt)
        assert not list(Path(workdir).iterdir())
        skip = 6 if len(seen) == 1 else 2  # first try misses too many, so it is retried
        return {"text": answer_all(prompt, skip), "model_reported": "claude-x-1", "input_tokens": 9,
                "output_tokens": 8, "ms": 1000 + len(seen)}

    monkeypatch.setitem(apps.ADAPTERS, "claude", fake)
    folder = run.run("app", "", "Alice", share=2, app="claude", root=tmp_path, progress=quiet)
    assert folder.name == "haiku--alice--s2" and len(seen) == 5
    assert seen[0] == seen[1] == seen[3] and seen[2] == seen[4] and seen[1] != seen[2]
    assert tuple(seen[1:3]) == apps.share_prompts(2)
    assert "fact_" not in seen[0] and "item-01" in seen[0]
    sub, lines = read(folder)
    assert validate.validate_dir(folder, "alice", folder.parent) == []
    assert sum(x["reply_a"] == "" for x in lines) == 2 and lines[0]["ms"] == [0] * 4
    assert sub["model_revision"] == "claude-x-1" and sub["temperature"] is None
    other = folder.parent / "haiku--bob--s2"
    shutil.copytree(folder, other)
    sub.update(github="bob", id=other.name)
    write(other, sub, lines)
    assert "copy" in validate.validate_dir(other, "bob", folder.parent)[0]


@pytest.mark.parametrize("app", sorted(apps.ADAPTERS))
def test_checker_accepts_every_adapter(app, tmp_path, monkeypatch):
    def fake(model, prompt, workdir):
        return {"text": answer_all(prompt, 0), "model_reported": None, "input_tokens": None,
                "output_tokens": None, "ms": 1000}

    monkeypatch.setitem(apps.ADAPTERS, app, fake)
    folder = run.run("app", "", "Alice", share=2, app=app, root=tmp_path, progress=quiet)
    assert validate.validate_dir(folder, "alice", folder.parent) == []
    sub, _ = read(folder)
    for bad in ("nope", ["claude"], {"claude": 1}, None):
        errors = validate.check_submission({**sub, "app": bad}, folder.name, "alice", False)
        assert any("app must be one of" in e for e in errors)


def test_parse_tolerant_and_by_id():
    ids = ["item-01", "item-02", "item-03", "item-04"]
    got, missing = batch.parse('Sure!\n```json\n\n{\u201cid\u201d: \u201citem-02\u201d, \u201canswer\u201d: \u201cNO\u201d}\n'
                               '{"id":"item-01","answer":"YES"},\n{"id":"item-03","answer":"A"}\n'
                               '{"id":"item-03","answer":"B"}\n```\nDone.', ids)
    assert got == {"item-01": "YES", "item-02": "NO", "item-03": "", "item-04": ""} and missing == 2
    array = 'x [\n {"id": "item-01",\n  "answer": 4},\n {"id":"item-02","answer":"2"}] y'
    assert batch.parse(array, ids[:2]) == ({"item-01": "4", "item-02": "2"}, 0)


def pasted(k, answer="3"):
    a, b = apps.share_prompts(k)
    return [answer_all(p, answer=answer) for p in (a, b, a, b)]


def test_build_submission_manual(tmp_path):
    kw = dict(mode="manual", app="ChatGPT", model="GPT x", share=1, university="", company="")
    folder = apps.build_submission(tmp_path, github="Alice", replies=pasted(1), **kw)
    sub, _ = read(folder)
    assert folder.name == "gpt-x--alice--s1" and all(c["ms"] is None for c in sub["calls"])
    assert validate.validate_dir(folder, "alice", folder.parent) == []
    copy = apps.build_submission(tmp_path, github="bob", replies=pasted(1), **kw)
    assert "identical" in validate.validate_dir(copy, "bob", copy.parent)[0]
    own = apps.build_submission(tmp_path, github="bob", replies=["Here:\n" + t for t in pasted(1)], **kw)
    assert validate.validate_dir(own, "bob", own.parent) == []
    with pytest.raises(ValueError, match="Reply 2 is missing 50"):
        apps.build_submission(tmp_path, github="carol", replies=[pasted(1)[0], "no", "", ""], **kw)


def test_manual_cli_files(tmp_path):
    with pytest.raises(run.Missing, match="prompt-1.txt"):
        run.run("manual", "GPT-x", "Alice", share=1, app="ChatGPT", root=tmp_path, progress=quiet)
    work = tmp_path / "community" / ".manual" / "gpt-x--alice--s1"
    for n in range(1, 5):
        (work / f"reply-{n}.txt").write_text(answer_all((work / f"prompt-{n}.txt").read_text("utf-8")), "utf-8")
    folder = run.run("manual", "GPT-x", "Alice", share=1, app="ChatGPT", root=tmp_path, progress=quiet)
    assert validate.validate_dir(folder) == []


def test_committed_prompts_match(tmp_path):
    fresh = apps.write_prompts(tmp_path)
    files = sorted(p.relative_to(fresh) for p in fresh.rglob("*.txt"))
    committed = ROOT / "community" / "prompts"
    assert len(files) == 20 and files == sorted(p.relative_to(committed) for p in committed.rglob("*.txt"))
    for f in files:
        assert (committed / f).read_bytes().replace(b"\r\n", b"\n") == (fresh / f).read_bytes()


def test_no_numpy_needed(server, tmp_path):
    code = ("import sys; sys.modules['numpy'] = None; sys.path.insert(0, sys.argv[1])\n"
            "from judgesense_community import run, submit, validate, __main__\n"
            "f = run.run('local', 'fake:1b', 'a', 'smoke', base_url=sys.argv[2], hardware='', root=sys.argv[3])\n"
            "assert validate.validate_dir(f, allow_smoke=True) == []\nprint(submit.summary(f))\n")
    p = subprocess.run([sys.executable, "-B", "-c", code, str(ROOT), server, str(tmp_path)],
                       capture_output=True, text=True, timeout=60)
    assert p.returncode == 0, p.stderr


def test_score_and_board_say_how_to_install_numpy(tmp_path):
    folder = make(tmp_path, share=1)
    for k in (2, 3, 4):
        make(tmp_path, share=k, seed=k)
    code = ("import sys; sys.modules['numpy'] = None; sys.path.insert(0, sys.argv[1])\n"
            "from judgesense_community import __main__ as cli\n"
            "assert cli.main(['validate', sys.argv[3]]) == 0\n"
            "print(cli.main(['score', sys.argv[3]]))\n"
            "print(cli.main(['board', '--root', sys.argv[2]]))\n")
    p = subprocess.run([sys.executable, "-B", "-c", code, str(ROOT), str(tmp_path), str(folder)],
                       capture_output=True, text=True, timeout=60)
    assert p.returncode == 0, p.stderr
    assert p.stdout.splitlines()[-2:] == ["1", "1"]
    lines = p.stderr.strip().splitlines()
    assert len(lines) == 2
    assert all("needs numpy" in line and "python -m pip install numpy" in line
               for line in lines)


def test_next_share(tmp_path):
    make(tmp_path, share=1)
    titles = ["Community run: fake-1b--bob--s2", "Community run: other-fake-1b--bob--s3"]
    assert suggest.next_share({"mode": "local", "model": "fake:1b"}, "carol", tmp_path, titles) == 3


def test_pooled_board_deterministic_and_escaped(tmp_path):
    for k in (1, 2, 3):
        make(tmp_path, share=k, seed=k)
    make(tmp_path, "bob", share=1, seed=9, university="@everyone |<b>[x](http://e) `y`")
    board.build(tmp_path)
    md = (tmp_path / "community" / "LEADERBOARD.md").read_text("utf-8")
    assert "3 of 10 shares" in md and "share 1: 100% same labels" in md
    assert "@everyone" not in md and "<b>" not in md and "[x]" not in md
    make(tmp_path, "carol", share=4, seed=4)
    (tmp_path / "community" / "verified.json").write_text(json.dumps(
        {"bob": {"university": next(r["sub"]["university"] for r in board.collect(tmp_path)
                                    if r["sub"]["github"].lower() == "bob")}}))
    names = ("LEADERBOARD.md", "leaderboard.json", "CONTRIBUTORS.md")
    data = board.build(tmp_path)
    first = [(tmp_path / "community" / n).read_bytes() for n in names]
    board.build(tmp_path)
    assert first == [(tmp_path / "community" / n).read_bytes() for n in names]
    md = first[0].decode()
    assert data["judges"][0]["scores"]["factuality"]["n_rows"] == 100
    assert "(email confirmed)" in md and "(verified)" not in md and "| claude-haiku | -0.044" in md
    assert suggest.done_models(tmp_path) == {"fake:1b"}


@pytest.mark.parametrize("command", ["board", "prompts"])
def test_rejects_missing_root(command, tmp_path, capsys):
    root = tmp_path / "missing"
    assert cli.main([command, "--root", str(root)]) == 1
    assert f"Root folder does not exist: {root}" in capsys.readouterr().err
    assert not root.exists()


def test_empty_board_and_suggest(tmp_path):
    board.build(tmp_path)
    assert board.EMPTY in (tmp_path / "community" / "LEADERBOARD.md").read_text("utf-8")
    models = tmp_path / "m.json"
    models.write_text(json.dumps([{"model": "big", "size_gb": 9, "fits": ""},
                                  {"model": "fake:1b", "size_gb": 1, "fits": ""},
                                  {"model": "small", "size_gb": 2, "fits": ""}]))
    make(tmp_path)
    assert [m["model"] for m in suggest.suggest(tmp_path, models)] == ["small", "big"]


def test_score_prints_aligned_table(tmp_path, monkeypatch, capsys):
    folder = make(tmp_path)
    scores = {
        "factuality": dict(jss=0.987654, ceiling=1.0, delta=-0.012346, ci_low=-0.1, ci_high=0.0,
                           n_rows=25, unparseable_rate=0.0, accuracy=0.82, content_following=None, passes_floor=True),
        "coherence": dict(jss=0.5, ceiling=0.75, delta=-0.25, ci_low=-0.5, ci_high=-0.1,
                          n_rows=9, unparseable_rate=0.25, accuracy=None, content_following=None, passes_floor=False),
    }
    monkeypatch.setattr(core, "score", lambda rows, replies, tasks: scores)

    assert cli.main(["score", str(folder)]) == 0
    assert capsys.readouterr().out == (
        "Task           JSS  Ceiling    Delta  CI low  CI high  Rows  Unparsed  Accuracy  Following   Pass\n"
        "----------  ------  -------  -------  ------  -------  ----  --------  --------  ---------  -----\n"
        "factuality  0.9877      1.0  -0.0123    -0.1      0.0    25       0.0      0.82       None   True\n"
        "coherence      0.5     0.75    -0.25    -0.5     -0.1     9      0.25      None       None  False\n"
    )


def test_constant_judge():
    rows = {r["pair_id"]: r for r in core.load_rows("full")}
    replies = {p: {k: CONSTANT[r["task_type"]] for k in core.REPLY_KEYS} for p, r in rows.items()}
    s = core.score(rows, replies, core.TASKS)
    for t in core.TASKS:
        assert s[t]["jss"] == 1.0 and s[t]["delta"] == 0
    for t in core.PAIRWISE:
        assert s[t]["content_following"] == 0 and not s[t]["passes_floor"]
    assert not s["factuality"]["passes_floor"]


def test_hand_checked_delta():
    rows = {f"p{i}": {"task_type": "factuality", "item_id": f"i{i}", "ground_truth_label": "accurate"}
            for i in range(4)}
    replies = {p: dict.fromkeys(core.REPLY_KEYS, "YES") for p in rows}
    replies["p0"]["reply_b"] = "NO"         # wording flip
    replies["p0"]["reply_b_repeat"] = "NO"  # but b repeats itself
    replies["p1"]["reply_a_repeat"] = "??"  # one repeat mismatch, unreadable
    s = core.score(rows, replies, ["factuality"])["factuality"]
    assert s["jss"] == 0.75 and s["ceiling"] == 0.875 and s["delta"] == pytest.approx(-0.125)
    assert s["accuracy"] == 7 / 8 and s["unparseable_rate"] == 1 / 16
    plain = core.agreement([{**r, "pair_id": p} for p, r in rows.items()], replies)["factuality"]
    assert plain["agreement"] == 0.75 and plain["repeat_agreement"] == 0.875


def test_released_raw_reproduces():
    rows = {r["pair_id"]: r for r in core.load_task("factuality")}
    raw = ROOT / "data" / "results_v2" / "raw" / "claude-haiku_factuality.jsonl"
    keys = ("prompt_a_raw", "prompt_b_raw", "prompt_a_repeat_raw", "prompt_b_repeat_raw")
    replies = {}
    for line in raw.read_text("utf-8").split("\n"):
        if line.strip():
            r = json.loads(line)
            replies[r["pair_id"]] = {k: r[src] for k, src in zip(core.REPLY_KEYS, keys)}
    s = core.score(rows, replies, ["factuality"])["factuality"]
    assert round(s["delta"], 3) == -0.044 and round(s["jss"], 3) == 0.956


def _sub(**kw):
    def f(folder):
        sub, lines = read(folder)
        sub.update(kw)
        write(folder, sub, lines)
    return f


def _raw(name, fn):
    def f(folder):
        p = folder / name
        p.write_bytes(fn(p.read_bytes()))
    return f


HOSTILE = {
    "huge": _raw("submission.json", lambda b: b + b" " * 30000),
    "extra": lambda f: (f / "x.txt").write_text("x"),
    "dupkey": _raw("submission.json", lambda b: b.replace(b'"seed": 0,', b'"seed": 0, "seed": 0,')),
    "nan": _raw("submission.json", lambda b: b.replace(b'"seed": 0', b'"seed": NaN')),
    "bool": _sub(seed=False),
    "pipe_in_notes": _sub(notes="a | b"),
    "control": _sub(university="Uni\nx"),
    "long": _sub(company="x" * 151),
    "pathid": _sub(id="../../etc--alice--s1"),
    "missing": _raw("replies.jsonl", lambda b: b.split(b"\n", 5)[5]),
    "deep": _raw("replies.jsonl", lambda b: b"[" * 100000 + b"\n"),
    "types": _sub(set=["share"], github=5, data_sha256=None, started_at=1, share="1", mode=[]),
    "share": _sub(share=True),
    "smoke": _sub(set="smoke", share=None),
}


@pytest.mark.parametrize("name", sorted(HOSTILE))
def test_hostile(tmp_path, name):
    folder = make(tmp_path)
    assert validate.validate_dir(folder) == []
    HOSTILE[name](folder)
    errors = validate.validate_dir(folder, "alice", folder.parent)
    assert errors and all(isinstance(e, str) for e in errors)


def test_missing_folder_message(tmp_path):
    missing = tmp_path / "some-typo"
    assert validate.validate_dir(missing) == [f"folder does not exist: {missing}"]
    regular = tmp_path / "regular-file"
    regular.touch()
    assert validate.validate_dir(regular) == ["not a folder (links are not allowed)"]


def test_folder_links_are_still_refused(tmp_path):
    target = tmp_path / "target"
    target.mkdir()
    link = tmp_path / "link"
    try:
        link.symlink_to(target, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("directory symlinks are unavailable")
    assert validate.validate_dir(link) == ["not a folder (links are not allowed)"]
    target.rmdir()
    assert validate.validate_dir(link) == ["not a folder (links are not allowed)"]


def test_wrong_author_copy_unparseable(tmp_path):
    a = make(tmp_path, "alice", seed=1)
    assert validate.validate_dir(a, "mallory")
    b = make(tmp_path, "bob", seed=1)
    assert "copy" in validate.validate_dir(b, "bob", b.parent)[0]
    c = make(tmp_path, "carol", seed=3, answer=dict.fromkeys(core.TASKS, "dunno"))
    assert any("readable verdict" in e for e in validate.validate_dir(c))


def test_submit_stub(tmp_path):
    folder = make(tmp_path, university="MIT @all")
    calls = []

    def stub(args, stdin=None):
        calls.append((args, stdin))
        if args[1:3] == ["api", "user"]:
            return 0, "Alice\n", ""
        if args[1:3] == ["pr", "create"]:
            return 0, "https://example.test/pr/1\n", ""
        if "?ref=" in " ".join(args):
            return 1, "", "404"
        return 0, "sha1\n", ""

    out = []
    assert submit.submit(folder, yes=True, runner=stub, out=out.append) == "https://example.test/pr/1"
    cmds = [" ".join(a) for a, _ in calls]
    assert cmds[2] == "gh repo fork rohithreddybc/judgeSense --clone=false"
    assert cmds[3] == "gh repo sync Alice/judgeSense"
    assert "Alice:community/fake-1b--alice--s1" in cmds[-1]
    assert "Community run: fake-1b--alice--s1" in cmds[-1] and "@all" not in cmds[-1]
    puts = [s for a, s in calls if "PUT" in a]
    assert len(puts) == 2
    assert base64.b64decode(json.loads(puts[1])["content"]) == (folder / "replies.jsonl").read_bytes()
    assert out[-1] == submit.EMAIL_NOTE
    calls.clear()
    assert submit.submit(folder, runner=stub, ask=lambda _: "n", out=out.append) is None and not calls


def test_found_via_is_checked_and_optional(tmp_path):
    folder = make(tmp_path)
    sub, lines = read(folder)
    assert sub["found_via"] == "not_said"
    del sub["found_via"]  # runs made with the first released version
    write(folder, sub, lines)
    assert validate.validate_dir(folder) == []
    for bad in ("elsewhere", ["invited"], None):
        write(folder, {**sub, "found_via": bad}, lines)
        assert any("found_via" in e for e in validate.validate_dir(folder))


def test_yes_never_asks_a_question(monkeypatch, tmp_path):
    """An assistant passes --yes and cannot answer prompts, even when stdin looks like a terminal."""
    class Terminal:
        def isatty(self):
            return True

    class Reached(Exception):
        pass

    def fake_run(mode, model, github, set_name, share, university, company, *args, **kwargs):
        assert (github, university, company) == ("octocat", "", "")
        raise Reached

    def ask(question):
        raise AssertionError(f"asked: {question}")

    monkeypatch.setattr(sys, "stdin", Terminal())
    monkeypatch.setattr(cli, "_gh_login", lambda: "octocat")
    monkeypatch.setattr(run, "run", fake_run)
    a = cli.parser().parse_args(["go", "--app", "claude", "--share", "2", "--no-submit", "--yes"])
    with pytest.raises(Reached):
        cli.go(a, True, ask=ask, root=tmp_path)


def test_openai_style_local_server(tmp_path, capsys, monkeypatch):
    """The route for llama-server and LM Studio: a full share, checked like any submission."""
    class OpenAI(Fake):
        def do_POST(self):
            req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            assert self.path == "/v1/chat/completions" and "Authorization" not in self.headers
            Fake.calls += 1
            time.sleep(int(hashlib.sha256(f"{Fake.calls}".encode()).hexdigest(), 16) % 4 / 1000)
            text = "YES" if "YES" in req["messages"][-1]["content"] else "3"
            self._send(200, {"choices": [{"message": {"content": text}, "finish_reason": "stop"}]})

    monkeypatch.setattr(sys, "stdin", None)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), OpenAI)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        a = cli.parser().parse_args(["go", "--local-model", "my-model", "--server", "openai", "--base-url",
                                     f"http://127.0.0.1:{httpd.server_port}/v1", "--github", "octocat",
                                     "--no-submit", "--yes"])
        assert cli.go(a, True, root=tmp_path) == 0
    finally:
        httpd.shutdown()
    assert "repeat agreement" in capsys.readouterr().out
