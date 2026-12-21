"""Wave C2 tests: what src/wavec2.py changes, and that the two waves cannot disturb each other in one
workspace. No live request. Everything else is covered by tests/test_wavec.py on the same code."""
from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(REPO), str(REPO / "src"), str(REPO / "tests")]

import test_wavec as tc  # noqa: E402
from src import waveb, wavec, wavec2  # noqa: E402

c2 = wavec2.w
HAIKU, SONNET, FABLE = ALL = ["claude-haiku-5-5.default", "claude-sonnet-5-5.default", "claude-fable-5-2.default"]
C_RUN = {HAIKU: tc.HAIKU, SONNET: tc.SONNET_T, FABLE: tc.FABLE}
CHUNK, N = tc.CHUNK, tc.N


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    for m in (wavec, c2):
        monkeypatch.delenv(m.KEY_VAR, raising=False)
        monkeypatch.setattr(m, "_user_env", lambda name: None)
        monkeypatch.setattr(m, "CLI_PATH", Path("no-such-cli"))
    monkeypatch.delenv(wavec.CLI_VAR, raising=False)
    c2.planned.cache_clear()
    yield
    c2.planned.cache_clear()
    wavec.planned.cache_clear()


@pytest.fixture()
def srv(monkeypatch):
    """One server, one clock and short designs for both waves."""
    clock = tc.Clock()
    for m in (wavec, c2):
        roster = copy.deepcopy(m.ROSTER)
        for s in roster["runs"].values():
            s["chunk_calls"] = CHUNK
        monkeypatch.setattr(m, "ROSTER", roster)
        monkeypatch.setattr(m, "_now", clock)
        m.planned.cache_clear()
    monkeypatch.setattr(waveb, "iter_calls",
                        lambda d, *a, **k: iter(tc._CALLS[d][:N] if d == "S120" else tc._CALLS[d]))
    return tc.Server(clock)


def run(m, root, s, runs, **kw):
    w = m.Window(tc.T0 - 3600, tc.T0 + 240 * 3600)
    return m.run_batches(list(runs), root=root, transport=s, window=w, sleep=s.clock.sleep, facts={"mock": True}, **kw)


def batches(m, root):
    return {c["batch_id"] for c in m.Ledger(root).chunks().values() if c.get("batch_id")}


def answers(m, root, name):
    return [r for r in m._load(m.row_path(root, name, False)) if r["error"] is None]


# ---- settings ----------------------------------------------------------------------------------- #


def test_the_runs_send_the_documented_defaults():
    want = {HAIKU: ("claude-haiku-5-5", "medium", {"type": "adaptive"}),
            SONNET: ("claude-sonnet-5-5", "high", {"type": "adaptive"}), FABLE: ("claude-fable-5-2", "high", None)}
    assert c2.run_order() == ALL
    for r, (model, effort, thinking) in want.items():
        spec = c2.run_spec(r)
        p = c2.request_params(spec, "x", spec["max_tokens"])
        assert (p["model"], p["output_config"], p.get("thinking"), p["max_tokens"]) == (model, {"effort": effort}, thinking, 8192)
        assert set(p) <= {"model", "max_tokens", "system", "output_config", "messages", "thinking"}
        assert spec["think_label"] == effort and spec["arm"] == "secondary"
    assert c2.ROSTER["prices"] == wavec.ROSTER["prices"] and c2.ROSTER["stop_instant"] == wavec.ROSTER["stop_instant"]


def test_the_calls_are_those_of_wave_c():
    for r, c_run in C_RUN.items():
        for pilot in (True, False):
            a, b = c2.planned(r, pilot), wavec.planned(c_run, pilot)
            same = lambda q: [(x["prompt"], x["item_id"], x["repeat_index"]) for x in q]  # noqa: E731
            assert same(a) == same(b) and len(a) == (48 if pilot else 2960)


def test_constants_differ_and_wave_c_keeps_its_own():
    assert (wavec.WAVE, wavec.PREREG_TAG, wavec.CAP_USD, wavec.SHORT_LIMIT) == ("C", "waveC-prereg", 90.0, 2048)
    assert (c2.WAVE, c2.PREREG_TAG, c2.CAP_USD) == ("C2", "waveC2-prereg", 70.0)
    assert c2.Window(0, 1).cap == 70.0 and wavec.Window(0, 1).cap == 90.0
    with pytest.raises(c2.Refused):
        c2.Window(0, 1, 70.01)
    for k in ("DOCS_DIR", "ROSTER_PATH", "HASHES_PATH", "RESULTS_DIR"):
        assert getattr(c2, k) != getattr(wavec, k) and "2" in str(getattr(c2, k).relative_to(REPO))
    changed = {k for k, v in vars(wavec).items() if isinstance(v, (int, float, str, tuple, Path)) and not k.startswith("__")
               and vars(c2)[k] != v}
    assert changed == {"WAVE", "DOCS_DIR", "ROSTER_PATH", "HASHES_PATH", "RESULTS_DIR", "PREREG_TAG", "CODE_FILES",
                       "CAP_USD", "SHORT_LIMIT", "CLI_PATH"} - ({"CLI_PATH"} if wavec.CLI_PATH == c2.CLI_PATH else set())


def test_pinned_files_of_both_waves():
    wavec.assert_frozen()
    c2.assert_frozen()
    assert set(json.loads(c2.HASHES_PATH.read_text())["code"]) == {"src/wavec.py", "src/wavec2.py"}
    assert c2.code_id() != wavec.code_id()


def test_owner_gate_template_is_complete_and_closed():
    g = json.loads((c2.DOCS_DIR / "OWNER_GATE.template.json").read_text(encoding="utf-8"))
    assert list(g["pilots"]) == list(g["benchmarks"]) == ALL and "results_waveC2/" in g["note"]
    assert not any([*g["pilots"].values(), *g["benchmarks"].values()])


@pytest.mark.parametrize("output", [900, 5000])
def test_the_benchmark_keeps_the_limit_of_the_roster(tmp_path, srv, output):
    srv.edit = lambda res: tc._usage(res, output)
    run(c2, tmp_path, srv, [SONNET], pilot=True)
    assert c2.output_limit(SONNET, tmp_path, True) == c2.output_limit(SONNET, tmp_path, False) == 8192


def test_git_state_ignores_only_the_outputs_of_this_wave(tmp_path, monkeypatch):
    def git(*a):
        subprocess.run(["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@example.invalid", *a],
                       check=True, capture_output=True)
    git("init", "-q")
    git("commit", "-q", "--allow-empty", "-m", "x")
    monkeypatch.setattr(c2, "_REPO", tmp_path)
    assert c2.git_state()["dirty"] is False
    for f, dirty in [("data/results_waveC2/raw/a.jsonl", False), ("docs/wave_c2/REPRODUCTION_COST.md", False),
                     ("docs/wave_c2/roster.json", True), ("data/results_waveC/x", True), ("src/a.py", True)]:
        p = tmp_path / f
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("x")
        assert c2.git_state()["dirty"] is dirty, f
        p.unlink()


# ---- live gates ---------------------------------------------------------------------------------- #


def test_the_live_command_needs_the_tag_of_this_wave(tmp_path, srv, monkeypatch, capsys):
    monkeypatch.setattr(c2, "assert_frozen", lambda: None)
    monkeypatch.setattr(c2, "git_state", lambda: {"commit": tc.COMMIT, "dirty": False})
    monkeypatch.setattr(c2, "DOCS_DIR", tmp_path)
    monkeypatch.setattr(c2.time, "sleep", srv.clock.sleep)
    monkeypatch.setattr(c2, "HttpTransport", lambda org, ws: srv)
    yes = dict.fromkeys(ALL, "approve")
    (tmp_path / "OWNER_GATE.json").write_text(json.dumps(dict(
        c2.GATE_FACTS, pilots=yes, benchmarks=yes, organization_id="org", workspace_id="ws")))
    argv = ["--all", "--yes", "--out-dir", str(tmp_path), "--window-start", c2._iso(tc.T0 - 60),
            "--window-expires", c2._iso(tc.T0 + 86400)]
    monkeypatch.setattr(waveb, "public_tag_commit", lambda tag: tc.COMMIT if tag == "waveC-prereg" else None)
    assert c2.main(argv) == c2.EXIT_CHECKPOINT and srv.created == []
    assert "waveC2-prereg" in c2.state_path(tmp_path).read_text()
    srv.clock.t += c2.HOLD_S + 1
    monkeypatch.setattr(waveb, "public_tag_commit", lambda tag: tc.COMMIT if tag == "waveC2-prereg" else None)
    assert c2.main(argv) == 0
    models = [c2.run_spec(r)["model"] for r in ALL]              # both pilot chunks of every run, then the benchmarks
    assert srv.models == [m for m in models for _ in range(48 // CHUNK)] + [m for m in models for _ in range(N // CHUNK)]
    assert (tmp_path / "REPRODUCTION_COST.md").read_text().startswith("# Cost of reproducing Wave C2\n")
    for r in ALL:
        got = answers(c2, tmp_path, r)
        assert len(got) == N and all((x["wave"], x["run"]) == ("C2", r) for x in got)
    assert {c["max_tokens"] for c in c2.Ledger(tmp_path).chunks().values()} == {8192}


# ---- two waves in one workspace -------------------------------------------------------------------- #


def test_no_request_identifier_is_shared():
    ids = [{m.custom_id(r, c["key"], a) for r in m.run_order() for p in (True, False) for c in m.planned(r, p)
            for a in range(3)} for m in (wavec, c2)]
    assert len(ids[1]) == 3 * 3 * (2960 + 48) and not ids[0] & ids[1]
    assert not set(wavec.ROSTER["runs"]) & set(c2.ROSTER["runs"])


BOTH = [(wavec, tc.FABLE, c2, FABLE), (c2, FABLE, wavec, tc.FABLE)]


@pytest.mark.parametrize("m1,r1,m2,r2", BOTH, ids=["C first", "C2 first"])
def test_a_crash_adopts_the_own_batch_and_never_the_other_waves(tmp_path, srv, m1, r1, m2, r2):
    """Same model, same prompts, same chunk size: wave 1 has finished batches in the list, then wave 2
    dies after the server accepted a batch, then wave 1 does."""
    a, b = tmp_path / "1", tmp_path / "2"
    for m, root, r in ((m1, a, r1), (m2, b, r2)):
        run(m, root, srv, [r], pilot=True)
    for m, root, r in ((m1, a, r1), (m2, b, r2)):
        srv.crash_after_accept = True
        with pytest.raises(tc.Crash):
            run(m, root, srv, [r])
    for m, root, r in ((m2, b, r2), (m1, a, r1)):
        assert run(m, root, srv, [r])["runs"][r]["done"] == N
        ledger = m.Ledger(root).chunks().values()
        assert [c["state"] for c in ledger] == ["collected"] * len(ledger) and sum(c.get("adopted", False) for c in ledger) == 1
        assert {x["custom_id"] for x in answers(m, root, r)} == {m.custom_id(r, c["key"], 0) for c in m.planned(r)}
    assert not batches(m1, a) & batches(m2, b) and len(batches(m1, a) | batches(m2, b)) == len(srv.batches)
    assert len(set(srv.paid_keys)) == len(srv.paid_keys)


@pytest.mark.parametrize("m1,r1,m2,r2", BOTH, ids=["C first", "C2 first"])
def test_a_lost_submission_is_not_taken_from_the_other_wave(tmp_path, srv, m1, r1, m2, r2):
    """Wave 2 has an intent that never reached the server, while a batch of wave 1 of the same size is
    first in progress (wave 2 waits) and then ended (wave 2 voids the intent and submits once)."""
    a, b = tmp_path / "1", tmp_path / "2"
    run(m2, b, srv, [r2], pilot=True)
    run(m1, a, srv, [r1], pilot=True)
    srv.fail_create = m2.ApiFailure(503, "api_error", "unavailable", ambiguous=True)
    with pytest.raises(m2.Checkpoint):
        run(m2, b, srv, [r2])
    srv.fail_create, srv.latency = None, 3600
    with pytest.raises(m1.Checkpoint) as e:                     # wave 1 leaves its batches in flight
        run(m1, a, srv, [r1], max_idle_s=60)
    assert e.value.reason == "in_flight"
    n = len(srv.created)
    srv.clock.t += m2.RECONCILE_WAIT_S + 1
    with pytest.raises(m2.Checkpoint) as e:
        run(m2, b, srv, [r2])
    assert e.value.reason == "reconcile" and len(srv.created) == n      # a wait, not a failure, and nothing paid
    srv.latency, srv.clock.t = 0, srv.clock.t + 3600
    assert run(m2, b, srv, [r2])["runs"][r2]["done"] == N
    assert [c["state"] for c in m2.Ledger(b).chunks().values()].count("void") == 1
    assert not any(c.get("adopted") for c in m2.Ledger(b).chunks().values())
    assert run(m1, a, srv, [r1])["runs"][r1]["done"] == N
    assert not batches(m1, a) & batches(m2, b) and len(set(srv.paid_keys)) == len(srv.paid_keys)


def test_locks_are_separate():
    assert c2.OneRunner(c2.RESULTS_DIR).path != wavec.OneRunner(wavec.RESULTS_DIR).path


# ---- outputs --------------------------------------------------------------------------------------- #


def test_analysis_names_this_wave_and_refuses_rows_of_wave_c(tmp_path):
    s = c2.MockTransport()
    w = c2.Window(c2._now() - 1, c2._now() + 86400)
    for pilot in (True, False):
        c2.run_batches([SONNET], root=tmp_path, transport=s, window=w, pilot=pilot, poll_s=0, facts={"mock": True})
    got = answers(c2, tmp_path, SONNET)
    out = c2.analyse(got, n_boot=50)
    assert out["role"].startswith("Wave C2: exploratory") and set(out["cells"]) == {f"{SONNET}:{t}" for t in waveb.TASKS}
    head = f"Exploratory (Wave C2, {SONNET}, effort high, thinking allowed, provider-default sampling): "
    assert len(out["sentences"]) == 4 and all(x.startswith(head) for x in out["sentences"])
    assert all(c["included"] and c["items_lost"] == 0 for c in out["cells"].values())
    with pytest.raises(ValueError):
        c2.analyse([dict(got[0], wave="C")])
    with pytest.raises(ValueError):
        wavec.analyse(got[:1])
    # a truncated answer is UNCLEAR under the condition of these runs
    assert not c2.condition(c2.run_spec(HAIKU)).startswith("NS__thinkoff")
    row = c2.make_row(HAIKU, c2.planned(HAIKU)[0], attempt=0, pilot=False, max_tokens=8192, raw="YES", finish="max_tokens")
    assert row["truncated"] and row["parsed_label"] == waveb.UNCLEAR
