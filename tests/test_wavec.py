"""Wave C tests: src/wavec.py. No live request: answers come from an in-memory fake provider, the
REST client talks to a server on 127.0.0.1, and git state, the public tag, the key and the clock are
monkeypatched. The real key variable is never read, and the CLI is never started."""
from __future__ import annotations

import copy
import json
import os
import re
import signal
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "src"))

from src import waveb, wavec  # noqa: E402

COMMIT = "c" * 40
T0 = wavec._epoch("2026-12-22T12:00:00-05:00")
HAIKU, SONNET, OPUS, FABLE = "claude-haiku-5-5", "claude-sonnet-5-5", "claude-opus-5-5", "claude-fable-5-2"
SONNET_T, OPUS_M = "claude-sonnet-5-5.thinking", "claude-opus-5-5.medium"
ALL = [HAIKU, SONNET, OPUS, FABLE, SONNET_T, OPUS_M]
_CALLS = {d: list(waveb.iter_calls(d)) for d in ("S120", "DRY")}
wavec.mock_label(_CALLS["S120"][0]["prompt"])       # fill the mock's prompt table before any test shortens the design
N, CHUNK = 72, 24                    # three blocks, one per chunk
LOW_CREDIT = ("Your credit balance is too low to access the Anthropic API. Please go to Plans & Billing to upgrade "
              "or purchase credits.")
FAKE_KEY = "sk-ant-test-not-a-key"
REAL_HTTP = wavec.HttpTransport
LIVE_WINDOW = wavec.Window(T0 - 60, T0 + 86400)          # the dates that the live command line tests pass


class Crash(BaseException):
    """The process dies here."""


class Clock:
    def __init__(self):
        self.t = T0

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.t += s


class Server(wavec.MockTransport):
    """The fake provider. It outlives a runner crash, and records what it was asked to do."""

    def __init__(self, clock, latency=0.0):
        super().__init__()
        self.clock, self.latency = clock, latency
        self.created, self.max_open = [], 0
        self.fail_create = self.accept_then_fail = self.edit = None
        self.crash_after_accept = self.stuck = False
        self.fail_reads = 0

    def create(self, requests):
        if self.fail_create:
            raise self.fail_create
        bid = super().create(requests)
        self.batches[bid]["ended"] = self.clock.t + self.latency
        self.created.append([r["custom_id"] for r in requests])
        self.models = getattr(self, "models", []) + [requests[0]["params"]["model"]]
        self.max_open = max(self.max_open, sum(b["ended"] > self.clock.t for b in self.batches.values()))
        if self.edit:
            self.batches[bid]["results"] = self.edit(self.batches[bid]["results"])
        if self.crash_after_accept:
            self.crash_after_accept = False
            raise Crash()
        if self.accept_then_fail:
            e, self.accept_then_fail = self.accept_then_fail, None
            raise e
        return bid

    def list_since(self, t):
        if self.fail_reads:
            self.fail_reads -= 1
            raise wavec.ApiFailure(None, "connection", "timed out", ambiguous=True)
        return [dict(b, status="in_progress" if self.stuck or b["ended"] > self.clock.t else "ended")
                for b in super().list_since(t)]

    @property
    def paid_keys(self):
        return [re.sub(r"_\d+$", "", i) for b in self.created for i in b]


@pytest.fixture(autouse=True)
def no_real_key(monkeypatch):
    monkeypatch.delenv(wavec.KEY_VAR, raising=False)
    monkeypatch.setattr(wavec, "_user_env", lambda name: None)
    monkeypatch.delenv(wavec.CLI_VAR, raising=False)
    monkeypatch.setattr(wavec, "CLI_PATH", Path("no-such-cli"))


@pytest.fixture()
def clock(monkeypatch):
    c = Clock()
    roster = copy.deepcopy(wavec.ROSTER)
    for s in roster["runs"].values():
        s["chunk_calls"] = CHUNK
    monkeypatch.setattr(wavec, "ROSTER", roster)
    monkeypatch.setattr(wavec, "_now", c)
    monkeypatch.setattr(waveb, "iter_calls", lambda d, *a, **k: iter(_CALLS[d][:N] if d == "S120" else _CALLS[d]))
    wavec.planned.cache_clear()
    yield c
    wavec.planned.cache_clear()


@pytest.fixture()
def srv(clock):
    return Server(clock)


def window(cap=90.0, start=T0 - 3600, hours=240.0):
    return wavec.Window(start, T0 + hours * 3600, cap)


def run(root, s, runs=(OPUS,), w=None, **kw):
    return wavec.run_batches(list(runs), root=root, transport=s, window=w or window(), sleep=s.clock.sleep,
                             facts={"mock": True}, **kw)


def piloted(root, s, runs=(OPUS,), output=None, w=None):
    """Finished pilots; then the counters start again."""
    old, s.edit = s.edit, (lambda res: _usage(res, output)) if output else None
    run(root, s, runs, pilot=True, w=w)
    s.edit, s.created, s.models, s.max_open = old, [], [], 0


def _usage(results, n):
    for r in results:
        r["result"]["message"]["usage"]["output_tokens"] = n
    return results


def rows(root, r=OPUS, pilot=False):
    return wavec._load(wavec.row_path(root, r, pilot))


def spent(root, w=None):
    return wavec.Ledger(root).committed_usd(w or window())


def errored(etype, message, code=None):
    def edit(results):
        err = {"type": etype, "message": message, **({"details": {"error_code": code}} if code else {})}
        return [dict(r, result={"type": "errored", "error": {"type": "error", "error": err}}) for r in results]
    return edit


def chunk_worst(i=0, r=OPUS, limit=2048):
    return sum(wavec.worst_usd(r, c["prompt"], limit) for c in wavec.planned(r)[i * CHUNK:(i + 1) * CHUNK])


# ---- requests, plan, prices, estimate -------------------------------------------------


def test_request_settings_per_run():
    want = {HAIKU: ({"type": "disabled"}, "low", 1024), SONNET: ({"type": "between_tools"}, "low", 1024),
            OPUS: (None, "low", 4096), FABLE: (None, "low", 4096), SONNET_T: ({"type": "adaptive"}, "low", 4096),
            OPUS_M: (None, "medium", 4096)}
    assert wavec.run_order() == ALL == list(want)
    for r, (thinking, effort, limit) in want.items():
        spec = wavec.run_spec(r)
        p = wavec.request_params(spec, "x", spec["max_tokens"])
        assert set(p) - {"thinking"} == {"model", "max_tokens", "system", "output_config", "messages"}
        assert (p.get("thinking"), p["output_config"], p["max_tokens"]) == (thinking, {"effort": effort}, limit)
        assert p["model"] == r.split(".")[0] and p["system"] == waveb.SYSTEM_PROMPTS["wa"]


def test_plan_is_the_wave_b_s120_order_and_custom_ids_are_valid():
    wavec.planned.cache_clear()
    calls = wavec.planned(OPUS)
    assert [c["row_id"] for c in calls] == [c["row_id"] for c in _CALLS["S120"]] and len(calls) == 2960
    ids = {wavec.custom_id(r, c["key"], 0) for r in ALL for c in wavec.planned(r)}
    assert len(ids) == 6 * 2960 and all(re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", i) for i in ids)
    pilot = wavec.planned(OPUS, True)
    assert len(pilot) == wavec.PILOT_CALLS and not {c["item_id"] for c in pilot} & {c["item_id"] for c in calls}
    assert len({wavec.row_path(Path("x"), r, False) for r in ALL}) == 6


def test_wave_b_does_not_recognise_wave_c_conditions():
    for s in wavec.ROSTER["runs"].values():
        assert waveb.classify_cell("S120", wavec.condition(s)) is None


def test_price_table_as_read_on_20_dec():
    p = {m: (v["input"], v["output"]) for m, v in wavec.ROSTER["prices"]["usd_per_million_tokens"].items()}
    assert p == {HAIKU: (0.10, 0.50), SONNET: (2, 10), OPUS: (4, 20), FABLE: (8, 40)}
    assert wavec.ROSTER["prices"]["batch_multiplier"] == 0.5
    u = {"input_tokens": 1_000_000, "output_tokens": 100_000}
    assert wavec.actual_usd(OPUS, u, "x", 1) == pytest.approx(3.0)
    assert wavec.actual_usd(OPUS, dict(u, inference_geo="us"), "x", 1) == pytest.approx(3.3)
    assert wavec.actual_usd(OPUS, None, "abc", 4096) == wavec.worst_usd(OPUS, "abc", 4096)


def test_input_bound_covers_every_measured_count():
    wavec.planned.cache_clear()
    measured = wavec._measured_input()
    pairs = [(measured[k], wavec.input_bound(c["prompt"])) for c in _CALLS["S120"]
             if (k := (c["task"], c["row_id"], c["arm"])) in measured]
    assert len(pairs) > 2000 and all(n <= b for n, b in pairs)


def test_estimate_cli_is_offline(capsys):
    wavec.planned.cache_clear()
    assert wavec.main(["--estimate"]) == 0
    out = capsys.readouterr().out
    assert all(r in out for r in ALL)
    for e in wavec.estimate():
        p = wavec.price(e["run"])
        assert e["input_est"] <= e["input_bound"]
        assert e["worst_batch"] == pytest.approx(
            1.1 * (e["input_bound"] * p["input"] + e["output_max"] * p["output"]) / 2e6)
        assert e["expected_standard"] == pytest.approx(2 * e["expected_batch"]) and e["expected_batch"] < e["worst_batch"]


# ---- a full run, alignment ------------------------------------------------------------


def test_full_run_aligns_by_key_and_never_repeats(tmp_path, srv):
    piloted(tmp_path, srv)                                   # results come back in reverse order
    out = run(tmp_path, srv)
    assert out["runs"][OPUS]["done"] == N and len(srv.created) == 3
    by_key = {c["key"]: c for c in wavec.planned(OPUS)}
    got = rows(tmp_path)
    assert len(got) == N
    for r in got:
        assert r["prompt_hash"] == waveb.prompt_hash(by_key[r["call_key"]]["prompt"])
        assert r["raw_text"] == wavec.mock_label(by_key[r["call_key"]]["prompt"])
        assert r["temperature"] is None and r["wave"] == "C" and (r["run"], r["model_requested"]) == (OPUS, OPUS)
    run(tmp_path, srv)                                       # a second run has nothing to do
    assert len(srv.created) == 3


def test_all_runs_in_order_with_chunks_in_parallel(tmp_path, clock):
    s = Server(clock, latency=1800)
    piloted(tmp_path, s, ALL)
    t = clock.t
    out = run(tmp_path, s, ALL)
    assert all(v["done"] == N for v in out["runs"].values()) and len(s.paid_keys) == len(set(s.paid_keys)) == 6 * N
    assert s.models == [m for r in ALL for m in [r.split(".")[0]] * 3]          # order of submission
    assert s.max_open == 18 and clock.t - t < 2 * 1800                          # one latency, not 18


def test_a_chunk_in_flight_is_not_submitted_twice(tmp_path, clock):
    s = Server(clock, latency=3600)
    piloted(tmp_path, s)
    with pytest.raises(wavec.Checkpoint) as e:
        run(tmp_path, s, max_idle_s=60)
    assert e.value.reason == "in_flight" and len(s.created) == 3
    assert wavec.progress(OPUS, tmp_path)["todo"] == [] and wavec.progress(OPUS, tmp_path)["in_flight"] == N
    assert run(tmp_path, s)["runs"][OPUS]["done"] == N and len(s.created) == 3


def test_foreign_or_missing_ids_record_nothing(tmp_path, srv):
    piloted(tmp_path, srv)
    srv.edit = lambda res: res[:-1]
    with pytest.raises(wavec.Failed, match="custom_ids"):
        run(tmp_path, srv)
    assert rows(tmp_path) == [] and spent(tmp_path)["reserved"] > 0              # still held against the cap


def test_failed_reads_are_repeated_and_then_a_checkpoint(tmp_path, srv):
    piloted(tmp_path, srv)
    srv.fail_reads = wavec.MAX_READ_FAILURES - 1
    assert run(tmp_path, srv)["runs"][OPUS]["done"] == N and len(srv.created) == 3
    piloted(tmp_path / "b", srv)
    srv.fail_reads = wavec.MAX_READ_FAILURES
    with pytest.raises(wavec.Checkpoint) as e:
        run(tmp_path / "b", srv)
    assert e.value.reason == "service" and len(srv.created) == 3


# ---- cap ------------------------------------------------------------------------------


def test_cap_refuses_a_chunk_that_could_exceed_it(tmp_path, srv):
    with pytest.raises(wavec.Checkpoint) as e:
        run(tmp_path, srv, pilot=True, w=window(cap=chunk_worst(limit=4096) * 0.5))
    assert e.value.reason == "spend_cap" and srv.created == [] and wavec.Ledger(tmp_path).chunks() == {}


@pytest.mark.parametrize("room", [1.05, 2.1, 9.0])
def test_reserved_plus_spent_never_exceeds_the_cap(tmp_path, clock, room, monkeypatch):
    s = Server(clock, latency=600)
    piloted(tmp_path, s)
    w = window(cap=spent(tmp_path)["total"] + room * max(chunk_worst(i) for i in range(3)))
    seen, real = [], wavec.Ledger.add

    def add(self, event, cid, **kw):
        real(self, event, cid, **kw)
        seen.append(self.committed_usd(w)["total"])
    monkeypatch.setattr(wavec.Ledger, "add", add)
    assert run(tmp_path, s, w=w)["runs"][OPUS]["done"] == N      # room comes back as batches are collected
    assert max(seen) <= w.cap and s.max_open == min(int(room), 3)
    assert spent(tmp_path)["spent"] == pytest.approx(sum(r["cost_usd"] for p in (False, True)
                                                         for r in rows(tmp_path, pilot=p)))


def test_a_chunk_is_cut_to_the_room_left(tmp_path, clock, monkeypatch):
    s = Server(clock)
    piloted(tmp_path, s)
    monkeypatch.setitem(wavec.ROSTER["runs"][OPUS], "chunk_calls", 48)
    run(tmp_path, s, w=window(cap=spent(tmp_path)["total"] + 1.5 * chunk_worst()))
    assert [len(c) for c in s.created][0] in range(24, 48) and len(s.paid_keys) == N


def test_worst_case_usage_stops_at_the_cap(tmp_path, srv):
    piloted(tmp_path, srv)
    srv.edit = lambda res: _usage(res, 2048)
    cap = spent(tmp_path)["total"] + chunk_worst(0) + chunk_worst(1) * 0.5
    with pytest.raises(wavec.Checkpoint) as e:
        run(tmp_path, srv, w=window(cap=cap))
    assert e.value.reason == "spend_cap" and e.value.earliest == window().expires
    assert spent(tmp_path)["total"] <= cap and len(srv.created) == 1


@pytest.mark.parametrize("cap", [0, -1, wavec.CAP_USD + 0.01])
def test_cap_is_fixed(cap):
    with pytest.raises(wavec.Refused):
        wavec.Window(0, 1, cap)
    assert wavec.Window(0, 1).cap == 90.0
    with pytest.raises(SystemExit):
        wavec.main(["--pilot", "--cap-usd", "10"])


# ---- rules set by the pilot -----------------------------------------------------------


@pytest.mark.parametrize("output,limit", [(1024, 2048), (1025, 4096)])
def test_output_limit_rule(tmp_path, srv, output, limit):
    piloted(tmp_path, srv, output=output)
    assert wavec.output_limit(OPUS, tmp_path, True) == 4096
    assert wavec.output_limit(OPUS, tmp_path, False) == limit
    seen = []
    real = wavec.request_params
    wavec_params = lambda spec, p, m: seen.append(m) or real(spec, p, m)  # noqa: E731
    wavec.request_params, restore = wavec_params, real
    try:
        run(tmp_path, srv)
    finally:
        wavec.request_params = restore
    assert set(seen) == {limit} and {r["num_predict"] for r in rows(tmp_path)} == {limit}


def test_thinking_off_limit_is_fixed(tmp_path, srv):
    piloted(tmp_path, srv, [HAIKU], output=1)
    assert wavec.output_limit(HAIKU, tmp_path, False) == 1024


def test_projection_formula(tmp_path, srv):
    piloted(tmp_path, srv, output=300)
    v = wavec.pilot_verdict(OPUS, tmp_path)
    assert (v["output_mean"], v["output_max"]) == (300, 300)
    prompts = [c["prompt"] for c in wavec.planned(OPUS)]
    tokens = v["input_per_byte"] * sum(map(wavec.input_bound, prompts))
    assert wavec.projected_usd(OPUS, prompts, tmp_path) == pytest.approx(1.25 * (tokens * 4 + 300 * N * 20) / 2e6)


def test_a_run_that_does_not_fit_waits_and_a_cheaper_later_one_starts(tmp_path, clock):
    s = Server(clock)
    piloted(tmp_path, s, ALL, output=1000)
    used = spent(tmp_path)["total"]
    need = {r: wavec.projected_usd(r, [c["prompt"] for c in wavec.planned(r)], tmp_path) for r in (FABLE, SONNET_T)}
    assert need[FABLE] > need[SONNET_T]
    w = window(cap=used + need[FABLE] * 0.99)
    with pytest.raises(wavec.Checkpoint) as e:
        run(tmp_path, s, [FABLE, SONNET_T], w=w)
    assert e.value.reason == "not_started" and FABLE in e.value.detail and "cost" in e.value.detail
    assert set(s.models) == {SONNET}
    clock.t = w.expires + 60
    run(tmp_path, s, [FABLE, SONNET_T], w=wavec.Window(w.expires, clock.t + 9e5))         # the next window
    assert wavec.finished(FABLE, tmp_path)


def test_a_started_run_continues_whatever_its_projection(tmp_path, clock):
    s = Server(clock)
    piloted(tmp_path, s, output=1000)
    led = wavec.Ledger(tmp_path)
    todo = wavec.progress(OPUS, tmp_path)["todo"]
    small = window(cap=spent(tmp_path)["total"] + 0.01)
    assert "cost" in wavec.may_start(OPUS, todo, tmp_path, led, small)
    led.add("intent", "x", run=OPUS, pilot=False, ids={}, worst_usd=0.0, max_tokens=2048)
    assert wavec.may_start(OPUS, todo, tmp_path, led, small) is None


def test_secondary_hour_ends_at_the_stop_instant(tmp_path, clock):
    piloted(tmp_path, Server(clock), [SONNET_T], w=window(hours=24 * 60))
    w, led, todo = window(hours=24 * 60), wavec.Ledger(tmp_path), wavec.progress(SONNET_T, tmp_path)["todo"]
    for before, ok in ((3700, True), (3500, False)):
        clock.t = wavec._epoch(wavec.ROSTER["stop_instant"]) - before
        assert (wavec.may_start(SONNET_T, todo, tmp_path, led, w) is None) == ok


def test_secondary_runs_need_an_hour(tmp_path, clock):
    s = Server(clock)
    piloted(tmp_path, s, [OPUS, SONNET_T])
    led = wavec.Ledger(tmp_path)
    for hours, blocked in ((wavec.MARGIN_H + 0.9, True), (wavec.MARGIN_H + 1.1, False)):
        w = window(hours=hours + (clock.t - T0) / 3600)
        assert wavec.may_start(OPUS, wavec.progress(OPUS, tmp_path)["todo"], tmp_path, led, w) is None
        why = wavec.may_start(SONNET_T, wavec.progress(SONNET_T, tmp_path)["todo"], tmp_path, led, w)
        assert ("time" in (why or "")) is blocked


def test_go_decisions_ignore_labels(tmp_path, srv, monkeypatch):
    piloted(tmp_path, srv)
    before = (wavec.output_limit(OPUS, tmp_path, False), wavec.projected_usd(OPUS, ["abc"], tmp_path))
    real = wavec._load
    monkeypatch.setattr(wavec, "_load", lambda p: [dict(r, parsed_label="other", raw_text="other") for r in real(p)])
    assert before == (wavec.output_limit(OPUS, tmp_path, False), wavec.projected_usd(OPUS, ["abc"], tmp_path))


def test_pilot_verdict(tmp_path, srv):
    assert wavec.pilot_verdict(HAIKU, tmp_path) is None
    piloted(tmp_path, srv, [HAIKU])
    assert wavec.pilot_verdict(HAIKU, tmp_path)["admitted"] is True
    assert all(r["dry_run"] and r["design"] == "DRY" for r in rows(tmp_path, HAIKU, True))

    def leak(results):
        results[0]["result"]["message"]["content"].insert(0, {"type": "thinking", "thinking": ""})
        return results
    srv.edit = leak
    run(tmp_path, srv, [SONNET, OPUS], pilot=True)
    srv.edit, srv.created = None, []
    assert wavec.pilot_verdict(SONNET, tmp_path)["admitted"] is False            # thinking is off in this run
    assert wavec.pilot_verdict(OPUS, tmp_path)["admitted"] is True
    run(tmp_path, srv, [SONNET])
    assert srv.created == [] and rows(tmp_path, SONNET) == []                    # not admitted: no benchmark call


# ---- windows --------------------------------------------------------------------------


@pytest.mark.parametrize("hours,reason", [(wavec.MARGIN_H - 0.01, "window_margin"), (-0.01, "window_expired")])
def test_no_submission_near_or_after_expiry(tmp_path, srv, hours, reason):
    with pytest.raises(wavec.Checkpoint) as e:
        run(tmp_path, srv, pilot=True, w=window(hours=hours, start=T0 - 86400))
    assert e.value.reason == reason and srv.created == []


def test_no_submission_after_the_stop_instant_but_results_are_collected(tmp_path, clock):
    s = Server(clock, latency=3600)
    piloted(tmp_path, s, w=window(hours=24 * 60))
    w = window(hours=24 * 60, cap=spent(tmp_path)["total"] + 1.05 * chunk_worst())
    clock.t = wavec._epoch(wavec.ROSTER["stop_instant"]) - 60
    with pytest.raises(wavec.Checkpoint) as e:
        run(tmp_path, s, w=w)
    assert e.value.reason == "stop_instant" and len(s.created) == 1 and len(rows(tmp_path)) == CHUNK


def test_batch_that_ends_after_expiry_is_collected_and_window_two_resumes(tmp_path, clock):
    s = Server(clock, latency=4 * 3600)
    dates = T0 - 3600, T0 + 7.5 * 3600                       # the pilot takes four hours
    piloted(tmp_path, s, w=wavec.Window(*dates))
    w1 = wavec.Window(*dates, spent(tmp_path)["total"] + 1.05 * chunk_worst())
    with pytest.raises(wavec.Checkpoint) as e:
        run(tmp_path, s, w=w1)
    assert e.value.reason == "window_margin"
    assert clock.t > w1.expires and len(rows(tmp_path)) == CHUNK and len(s.created) == 1
    w2 = wavec.Window(w1.expires, w1.expires + 30 * 86400, 90.0)
    crossing = sum(r["cost_usd"] for r in rows(tmp_path))
    assert spent(tmp_path, w2)["spent"] == pytest.approx(crossing)               # counted in both windows
    assert run(tmp_path, s, w=w2)["runs"][OPUS]["done"] == N
    assert len(s.paid_keys) == len(set(s.paid_keys)) == N


# ---- crash and resume -----------------------------------------------------------------


def test_crash_after_the_server_accepted_adopts_the_batch(tmp_path, srv):
    piloted(tmp_path, srv)
    srv.crash_after_accept = True
    with pytest.raises(Crash):
        run(tmp_path, srv)
    assert "intent" in [c["state"] for c in wavec.Ledger(tmp_path).chunks().values()]
    assert run(tmp_path, srv)["runs"][OPUS]["done"] == N
    assert len(set(srv.paid_keys)) == len(srv.paid_keys) == N                    # nothing was paid twice


def test_lost_reply_to_create_is_reconciled_not_repeated(tmp_path, srv):
    piloted(tmp_path, srv)
    srv.accept_then_fail = wavec.ApiFailure(None, "connection", "timed out", ambiguous=True)
    with pytest.raises(wavec.Checkpoint) as e:
        run(tmp_path, srv)
    assert e.value.reason == "reconcile" and len(srv.created) == 1
    assert run(tmp_path, srv)["runs"][OPUS]["done"] == N and len(set(srv.paid_keys)) == len(srv.paid_keys) == N


def test_create_that_never_arrived_waits_then_is_issued_once(tmp_path, srv):
    piloted(tmp_path, srv)
    srv.fail_create = wavec.ApiFailure(503, "api_error", "unavailable", ambiguous=True)
    with pytest.raises(wavec.Checkpoint):
        run(tmp_path, srv)
    srv.fail_create = None
    with pytest.raises(wavec.Checkpoint) as e:               # too early to conclude that it was lost
        run(tmp_path, srv)
    assert e.value.reason == "reconcile" and srv.created == []
    srv.clock.t += wavec.RECONCILE_WAIT_S + 1
    assert run(tmp_path, srv)["runs"][OPUS]["done"] == N and len(set(srv.paid_keys)) == N == len(srv.paid_keys)


def test_unknown_batch_in_progress_blocks_submission(tmp_path, srv):
    piloted(tmp_path, srv)
    srv.crash_after_accept = True
    with pytest.raises(Crash):
        run(tmp_path, srv)
    srv.stuck, srv.clock.t = True, srv.clock.t + 10 * wavec.RECONCILE_WAIT_S
    with pytest.raises(wavec.Checkpoint) as e:
        run(tmp_path, srv)
    assert e.value.reason == "reconcile" and len(srv.created) == 1


def test_batches_of_other_programs_are_not_adopted(tmp_path, srv):
    piloted(tmp_path, srv)
    srv.create([{"custom_id": f"other{i}", "params": wavec.request_params(wavec.run_spec(OPUS), c["prompt"], 9)}
                for i, c in enumerate(_CALLS["S120"][:CHUNK])])
    srv.created.clear()
    srv.crash_after_accept = True
    with pytest.raises(Crash):
        run(tmp_path, srv)
    assert run(tmp_path, srv)["runs"][OPUS]["done"] == N and len(srv.paid_keys) == N


def test_crash_while_recording_results(tmp_path, srv, monkeypatch):
    piloted(tmp_path, srv)
    real = wavec._append

    def dying(recs, path):
        if "call_key" in recs[0]:
            real(recs[:10], path)
            with open(path, "a", encoding="utf-8") as f:
                f.write('{"call_key": "torn')                # killed in the middle of a write
            raise Crash()
        real(recs, path)
    monkeypatch.setattr(wavec, "_append", dying)
    with pytest.raises(Crash):
        run(tmp_path, srv)
    monkeypatch.setattr(wavec, "_append", real)
    assert run(tmp_path, srv)["runs"][OPUS]["done"] == N and len(srv.paid_keys) == N
    keys = [r["call_key"] for r in rows(tmp_path)]
    assert len(keys) == len(set(keys)) == N


# ---- exhaustion -----------------------------------------------------------------------

CREATE_ERRORS = [
    (wavec.ApiFailure(402, "billing_error", "payment problem"), "billing", None),
    (wavec.ApiFailure(429, "rate_limit_error", "slow down", retry_after=120.0), "rate_limit", 120),
    (wavec.ApiFailure(429, "rate_limit_error", "limits", code="enforced_spend_limit_reached"), "spend_limit_tier",
     "2027-01-01T00:00:00+00:00"),
    (wavec.ApiFailure(400, "invalid_request_error", "You have reached your specified API usage limits"),
     "spend_limit_own", None),
    (wavec.ApiFailure(401, "authentication_error", "invalid x-api-key"), "auth", wavec.HOLD_S),
    (wavec.ApiFailure(403, "permission_error", "no access"), "permission", wavec.HOLD_S),
    (wavec.ApiFailure(403, "billing_error", "payment problem"), "billing", None),
    (wavec.ApiFailure(429, "rate_limit_error", "slow down"), "rate_limit", wavec.HOLD_S),
]


@pytest.mark.parametrize("err,reason,earliest", CREATE_ERRORS)
def test_exhaustion_at_submission_is_one_attempt_and_a_checkpoint(tmp_path, srv, err, reason, earliest):
    piloted(tmp_path, srv)
    before, now, srv.fail_create = spent(tmp_path)["total"], srv.clock.t, err
    with pytest.raises(wavec.Checkpoint) as e:
        run(tmp_path, srv)
    want = now + earliest if isinstance(earliest, int) else earliest and wavec._epoch(earliest)
    assert (e.value.reason, e.value.earliest) == (reason, want)
    states = [c["state"] for c in wavec.Ledger(tmp_path).chunks().values() if not c["pilot"]]
    assert states == ["void"]                                # one try
    assert spent(tmp_path)["total"] == before
    srv.fail_create = None
    assert run(tmp_path, srv)["runs"][OPUS]["done"] == N                         # and it resumes
    assert wavec.pilot_verdict(OPUS, tmp_path)["admitted"]


def test_exhaustion_stops_submission_but_collects_what_is_in_flight(tmp_path, clock):
    s = Server(clock, latency=600)
    piloted(tmp_path, s)
    real = s.create

    def second_fails(requests):
        if s.created:
            raise wavec.ApiFailure(400, "invalid_request_error", LOW_CREDIT)
        return real(requests)
    s.create = second_fails
    w = window()
    with pytest.raises(wavec.Checkpoint) as e:
        run(tmp_path, s, w=w)
    assert (e.value.reason, e.value.earliest) == ("credits_exhausted", w.expires)
    assert len(rows(tmp_path)) == CHUNK and wavec.Ledger(tmp_path).open_chunks() == {}


def test_credit_used_up_in_the_middle_of_a_batch(tmp_path, srv):
    piloted(tmp_path, srv)
    srv.edit = lambda res: errored("invalid_request_error", LOW_CREDIT)(res[:10]) + res[10:]
    w = window()
    with pytest.raises(wavec.Checkpoint) as e:
        run(tmp_path, srv, w=w)
    assert e.value.reason == "credits_exhausted" and e.value.earliest == w.expires
    n = sum(r["error"] is None for r in rows(tmp_path))
    assert n == len(srv.created) * (CHUNK - 10)
    srv.edit = None
    assert run(tmp_path, srv)["runs"][OPUS]["done"] == N
    done = [r["call_key"] for r in rows(tmp_path) if r["error"] is None]
    assert len(done) == len(set(done)) == N


def test_missing_new_grant_is_a_checkpoint_not_a_failure(tmp_path, srv, monkeypatch):
    """Money spent in the old window does not make an empty new window look exhausted for a month."""
    w1 = window(hours=24)
    run(tmp_path, srv, w=w1, pilot=True)
    srv.clock.t = w1.expires + 60
    low = wavec.ApiFailure(400, "invalid_request_error", LOW_CREDIT)
    w2 = wavec.Window(w1.expires, w1.expires + 30 * 86400)
    for where in ("create", "read"):
        srv.fail_create = low if where == "create" else None
        if where == "read":                                  # the same reply on a free request means the same
            wavec.Ledger(tmp_path).add("intent", "b9", run=OPUS, pilot=False, ids={}, worst_usd=0.0, max_tokens=1)
            monkeypatch.setattr(srv, "list_since", lambda t: (_ for _ in ()).throw(low))
        with pytest.raises(wavec.Checkpoint) as e:
            run(tmp_path, srv, w=w2)
        assert e.value.reason == "awaiting_grant" and e.value.earliest == srv.clock.t + wavec.GRANT_HOLD_S


@pytest.mark.parametrize("etype,reason", [("api_error", "service"), ("overloaded_error", "service"),
                                          ("permission_error", "permission"), ("billing_error", "billing")])
def test_provider_errors_pause_the_wave_and_never_exclude_a_judge(tmp_path, srv, etype, reason):
    srv.edit = errored(etype, "x")
    for i in range(5):
        n = len(srv.created)
        with pytest.raises(wavec.Checkpoint) as e:
            run(tmp_path, srv, pilot=True)
        assert e.value.reason == reason and len(srv.created) == n + 2              # one round of the 48 calls, then a pause
        assert e.value.earliest == (None if reason == "billing" else srv.clock.t + wavec.HOLD_S)
        assert wavec.pilot_verdict(OPUS, tmp_path) is None
        srv.clock.t += wavec.HOLD_S
    srv.edit = None
    run(tmp_path, srv, pilot=True)
    assert wavec.pilot_verdict(OPUS, tmp_path)["admitted"]
    srv.edit = lambda res: errored(etype, "x")(res[:5]) + res[5:]                  # the same in the benchmark
    for i in range(5):
        with pytest.raises(wavec.Checkpoint):
            run(tmp_path, srv)
    srv.edit = None
    assert run(tmp_path, srv)["runs"][OPUS] == {"planned": N, "done": N, "in_flight": 0}


def test_expired_requests_are_issued_again_and_a_cancellation_stops(tmp_path, srv):
    piloted(tmp_path, srv)
    half = lambda t: lambda res: [dict(r, result={"type": t}) if i % 2 else r for i, r in enumerate(res)]  # noqa: E731
    srv.edit = half("expired")
    assert run(tmp_path, srv)["runs"][OPUS]["done"] == N and len(srv.paid_keys) > N
    piloted(tmp_path, srv, [HAIKU])
    srv.edit = half("canceled")
    with pytest.raises(wavec.Failed, match="canceled"):
        run(tmp_path, srv, [HAIKU])


def test_a_fast_local_clock_does_not_repeat_a_batch(tmp_path, srv):
    """The server's times are three hours behind the local ones."""
    piloted(tmp_path, srv)
    real = srv.create

    def behind(requests):
        try:
            return real(requests)
        finally:
            for b in srv.batches.values():
                b["created"] = min(b["created"], srv.clock.t - 3 * 3600)
    srv.create = behind
    srv.accept_then_fail = wavec.ApiFailure(None, "connection", "timed out", ambiguous=True)
    with pytest.raises(wavec.Checkpoint):
        run(tmp_path, srv)
    srv.clock.t += 2 * wavec.RECONCILE_WAIT_S
    assert run(tmp_path, srv)["runs"][OPUS]["done"] == N and len(srv.paid_keys) == len(set(srv.paid_keys)) == N


def test_a_known_batch_that_is_not_listed_fails(tmp_path, clock):
    s = Server(clock, latency=7200)
    piloted(tmp_path, s)
    real = s.list_since
    s.list_since = lambda t: [b for b in real(t) if clock.t < T0 + 7300]             # another workspace's list
    clock.t = T0 + 7300
    with pytest.raises(wavec.Failed, match="not in the batch list"):
        run(tmp_path, s)
    assert clock.t >= T0 + 7300 + wavec.RECONCILE_WAIT_S                             # a new batch may be listed late


def test_the_dates_of_a_window_cannot_change(tmp_path, srv):
    piloted(tmp_path, srv)
    w = window()
    for bad in (wavec.Window(srv.clock.t, w.expires), wavec.Window(w.start, w.expires + 3600)):
        with pytest.raises(wavec.Refused, match="the ledger holds a credit window"):
            run(tmp_path, srv, w=bad)
    assert srv.created == [] and wavec.Ledger(tmp_path).windows() == [(w.start, w.expires)]


def test_worst_case_reserves_us_inference():
    call = wavec.planned(OPUS)[0]
    worst = wavec.worst_usd(OPUS, call["prompt"], 100)
    usage = {"input_tokens": wavec.input_bound(call["prompt"]), "output_tokens": 100, "inference_geo": "us"}
    assert wavec.actual_usd(OPUS, usage, call["prompt"], 100) == pytest.approx(worst)
    assert wavec.actual_usd(OPUS, dict(usage, inference_geo="global"), call["prompt"], 100) == pytest.approx(worst / 1.1)


def test_a_rejected_run_is_held_and_the_others_continue(tmp_path, clock, monkeypatch):
    """Rejected in the pilot (Haiku) and in the benchmark (Opus); the wave ends with the other runs done."""
    s = Server(clock)
    real, pilots = s.create, []

    def create(requests):
        m = requests[0]["params"]["model"]
        pilots.append(m)
        s.edit = None
        if m == HAIKU or (m == OPUS and pilots.count(OPUS) == 6):       # one of several Opus benchmark chunks
            s.edit = errored("invalid_request_error", "thinking: not supported")
        return real(requests)
    s.create = create
    monkeypatch.setattr(wavec, "MockTransport", lambda: s)
    argv = ["--all", "--mock", "--out-dir", str(tmp_path)]
    assert wavec.main(argv) == 0
    st = json.loads(wavec.state_path(tmp_path).read_text())
    assert st["status"] == "finished" and st["result"]["rejected"] == [HAIKU, OPUS]
    assert all(wavec.finished(r, tmp_path) for r in (SONNET, FABLE, SONNET_T))
    n = len(s.created)
    assert wavec.main(argv) == 0 and len(s.created) == n                              # held: nothing is issued again
    got = wavec.run_status(tmp_path)
    assert got[HAIKU]["status"] == "not run" and got[HAIKU]["sentence"] == (
        "Exploratory (Wave C, claude-haiku-5-5, effort low, thinking off, provider-default sampling): not run. Reason: "
        "the provider rejected its requests: invalid_request_error: thinking: not supported.")
    assert got[OPUS]["status"] == "incomplete" and f"of {N} calls answered. Reason: the provider" in got[OPUS]["sentence"]
    assert got[FABLE] == {"status": "complete", "answered": N, "planned": N, "notes": []}
    monkeypatch.setattr(wavec, "code_id", lambda: "amended")                          # corrected code may try again
    s.create = real
    s.edit = None
    assert wavec.main(argv) == 0 and all(wavec.finished(r, tmp_path) for r in ALL)


def test_the_reason_of_a_run_that_never_started_is_kept(tmp_path, clock, monkeypatch):
    s = Server(clock)
    piloted(tmp_path, s, ALL, output=1000)
    need = wavec.projected_usd(FABLE, [c["prompt"] for c in wavec.planned(FABLE)], tmp_path)
    w = window(cap=spent(tmp_path)["total"] + need * 0.99)
    with pytest.raises(wavec.Checkpoint):
        run(tmp_path, s, [FABLE], w=w)
    assert [n["kind"] for n in wavec.Ledger(tmp_path).notes(FABLE)] == ["waiting"]
    with pytest.raises(wavec.Checkpoint):
        run(tmp_path, s, [FABLE], w=w)
    assert len(wavec.Ledger(tmp_path).notes(FABLE)) == 1                              # the same reason, once
    monkeypatch.setattr(wavec, "MockTransport", lambda: s)
    clock.t = wavec._epoch(wavec.ROSTER["stop_instant"]) + 1
    assert wavec.main(["--all", "--mock", "--out-dir", str(tmp_path)]) == wavec.EXIT_CHECKPOINT
    got = wavec.run_status(tmp_path)[FABLE]
    assert [n["why"].split(":")[0] for n in got["notes"]] == ["cost", "stop_instant"]
    assert f"not run. Reason: {got['notes'][0]['why']}." in got["sentence"] and "cost: projected" in got["sentence"]
    assert wavec.run_status(tmp_path / "empty")[FABLE]["sentence"].endswith("not run. Reason: no command reached it.")


def test_rows_carry_the_code_that_issued_them(tmp_path, clock):
    """Issued under one commit, collected under another after a crash."""
    s = Server(clock, latency=600)
    s.crash_after_accept = True
    for code in ("old", "new"):
        try:
            wavec.run_batches([OPUS], root=tmp_path, transport=s, window=window(), pilot=True, sleep=clock.sleep,
                              facts={"mock": True, "code_sha": f"sha-{code}", "commit": f"commit-{code}"})
        except Crash:
            assert code == "old"
            clock.t += 600                                   # the batch ends in the meantime
    got = {(r["chunk_id"], r["code_sha256"], r["runner_commit"]) for r in rows(tmp_path, OPUS, True)}
    assert got == {("p00000", "sha-old", "commit-old"), ("p00001", "sha-new", "commit-new")}


def test_a_submission_refused_as_a_whole_stops_everything(tmp_path, srv):
    piloted(tmp_path, srv)
    srv.fail_create = wavec.ApiFailure(400, "invalid_request_error", "requests: malformed")
    with pytest.raises(wavec.Failed):
        run(tmp_path, srv)
    assert not wavec.Ledger(tmp_path).rejected(OPUS)


def test_state_file_survives_a_reader(tmp_path, monkeypatch):
    real, n = wavec.os.replace, [0]

    def busy(a, b):
        n[0] += 1
        if n[0] < 4:
            raise PermissionError("in use")
        real(a, b)
    monkeypatch.setattr(wavec.os, "replace", busy)
    monkeypatch.setattr(wavec.time, "sleep", lambda s: None)
    wavec.write_state(tmp_path, "finished")
    assert json.loads(wavec.state_path(tmp_path).read_text())["status"] == "finished" and n[0] == 4


def test_failed_state_blocks_new_calls(tmp_path, srv):
    piloted(tmp_path, srv)
    wavec.write_state(tmp_path, "failed", detail="x")
    with pytest.raises(wavec.Refused, match="last run failed"):
        run(tmp_path, srv)
    assert srv.created == []


def test_wrong_model_and_cost_above_the_bound_fail(tmp_path, clock):
    def other(results):
        results[0]["result"]["message"]["model"] = "claude-other"
        return results
    s = Server(clock)
    s.edit = other
    with pytest.raises(wavec.Failed, match="answered with model"):
        run(tmp_path / "a", s, pilot=True)
    assert wavec.pilot_verdict(OPUS, tmp_path / "a") is None        # that row is an error, never a judgement
    s = Server(clock)
    s.edit = lambda res: _usage(res, 10 ** 6)
    with pytest.raises(wavec.Failed, match="bound is wrong"):
        run(tmp_path / "b", s, pilot=True)


def test_known_resume_time_blocks_new_calls_until_then(tmp_path, srv):
    piloted(tmp_path, srv)
    wavec.write_state(tmp_path, "checkpoint", reason="rate_limit", earliest_resume=wavec._iso(srv.clock.t + 60))
    with pytest.raises(wavec.Checkpoint, match="still holds"):
        run(tmp_path, srv)
    assert srv.created == []
    srv.clock.t += 61
    assert run(tmp_path, srv)["runs"][OPUS]["done"] == N


def test_refusal_truncation_and_trace_rows(tmp_path, srv):
    def edit(results):
        results[0]["result"]["message"].update(stop_reason="refusal", content=[], stop_details={
            "type": "refusal", "category": "bio"})
        results[1]["result"]["message"].update(stop_reason="max_tokens")
        results[2]["result"]["message"]["content"].insert(0, {"type": "thinking", "thinking": ""})
        return results
    piloted(tmp_path, srv)
    srv.edit = edit
    run(tmp_path, srv)
    got = rows(tmp_path)
    ref, cut = [r for r in got if r["refusal"]], [r for r in got if r["truncated"]]
    assert len(ref) == len(cut) == 3 and sum(r["trace_produced"] for r in got) == 3
    assert all(r["parsed_label"] is None and r["error"] is None for r in ref)
    assert all(r["stop_details"]["category"] == "bio" for r in ref)
    assert all(r["parsed_label"] == waveb.UNCLEAR for r in cut)                  # Wave B rule with thinking on
    assert len(srv.paid_keys) == N                                               # a refusal is not issued again


# ---- command line and live gates ------------------------------------------------------


def test_cli_writes_the_state_file_and_exit_code(tmp_path, srv, monkeypatch):
    srv.fail_create = wavec.ApiFailure(429, "rate_limit_error", f"key {FAKE_KEY} is limited", retry_after=60.0)
    monkeypatch.setattr(wavec, "MockTransport", lambda: srv)
    argv = ["--pilot", "--mock", "--out-dir", str(tmp_path)]
    assert wavec.main(argv) == wavec.EXIT_CHECKPOINT
    st = json.loads(wavec.state_path(tmp_path).read_text())
    assert (st["status"], st["reason"], st["remaining"]) == ("checkpoint", "rate_limit", {r: 48 for r in ALL})
    assert wavec._epoch(st["earliest_resume"]) == T0 + 60 and FAKE_KEY not in (tmp_path / "BATCHES.ndjson").read_text()
    assert FAKE_KEY not in json.dumps(st) 
    beat = json.loads((tmp_path / "HEARTBEAT.json").read_text())
    assert beat["stage"] == "pilot" and wavec._epoch(beat["ts"]) <= wavec._epoch(st["ts"])
    srv.fail_create, srv.clock.t = None, T0 + 61
    assert wavec.main(argv) == 0
    before = wavec.state_path(tmp_path).read_text()
    with wavec.OneRunner(tmp_path):
        assert wavec.main(argv) == wavec.EXIT_REFUSED
    assert wavec.state_path(tmp_path).read_text() == before  # a second runner leaves the first one's state alone
    assert wavec.main(argv) == 0


def test_lock_ends_with_a_killed_process(tmp_path):
    code = (f"import sys,time; sys.path[:0]=[{str(REPO)!r},{str(REPO / 'src')!r}]\n"
            f"import os; from pathlib import Path; from src import wavec\n"
            f"with wavec.OneRunner(Path({str(tmp_path)!r})): print(os.getpid(), flush=True); time.sleep(60)")
    p = subprocess.Popen([sys.executable, "-B", "-c", code], stdout=subprocess.PIPE, text=True)
    try:
        holder = int(p.stdout.readline())                    # the interpreter behind the launcher of a venv
        with pytest.raises(wavec.Refused, match="another run is active"):
            with wavec.OneRunner(tmp_path):
                pass
    finally:
        os.kill(holder, signal.SIGTERM)                      # on Windows this ends the process at once
        p.wait()
        p.stdout.close()
    with wavec.OneRunner(tmp_path):
        pass


def test_all_runs_the_pilots_then_the_benchmarks_and_restarts_anywhere(tmp_path, srv, monkeypatch):
    monkeypatch.setattr(wavec, "MockTransport", lambda: srv)
    argv = ["--all", "--mock", "--out-dir", str(tmp_path)]
    real, n = srv.create, [0]

    def dies(requests):
        n[0] += 1
        if n[0] % 7 == 0:
            srv.crash_after_accept = True
        return real(requests)
    srv.create = dies
    for _ in range(20):
        try:
            assert wavec.main(argv) == 0
            break
        except Crash:
            srv.crash_after_accept = False
    assert n[0] == (48 // CHUNK + N // CHUNK) * len(ALL)     # every chunk once, across the crashes
    assert len(srv.paid_keys) == len(set(srv.paid_keys)) == (48 + N) * len(ALL)
    assert all(wavec.finished(r, tmp_path) for r in ALL)
    assert json.loads(wavec.state_path(tmp_path).read_text())["status"] == "finished"


@pytest.fixture()
def live(tmp_path, srv, monkeypatch):
    """Every gate open for the Haiku pilot; no client may be built unless a test allows it."""
    monkeypatch.setattr(wavec, "assert_frozen", lambda: None)
    monkeypatch.setattr(wavec, "git_state", lambda: {"commit": COMMIT, "dirty": False})
    monkeypatch.setattr(waveb, "public_tag_commit", lambda tag: COMMIT if tag == "waveC-prereg" else None)
    monkeypatch.setattr(wavec, "DOCS_DIR", tmp_path)
    monkeypatch.setattr(wavec.time, "sleep", srv.clock.sleep)

    def closed(*a, **k):
        raise AssertionError("a live client was built")
    monkeypatch.setattr(wavec, "HttpTransport", closed)
    only_haiku = {r: "approve" if r == HAIKU else "decline" for r in ALL}
    gate = {"pilots": only_haiku, "benchmarks": only_haiku, "organization_id": "org", "workspace_id": "ws", "api_credit_claimed": True,
            "auto_reload_off": True, "purchased_balance_usd": 0, "payment_method_on_file": False}
    save = lambda g: (tmp_path / "OWNER_GATE.json").write_text(json.dumps(g))  # noqa: E731
    save(gate)
    argv = ["--pilot", "--out-dir", str(tmp_path), "--window-start", wavec._iso(T0 - 60),
            "--window-expires", wavec._iso(T0 + 86400)]
    return argv, gate, save, monkeypatch


def test_live_run_needs_yes(live, capsys):
    assert wavec.main(live[0]) == wavec.EXIT_REFUSED and "--yes" in capsys.readouterr().err


def test_live_run_passes_when_every_gate_is_open(live, srv, tmp_path):
    argv, _, _, mp = live
    mp.setattr(wavec, "HttpTransport", lambda org, ws: srv)
    assert wavec.main(argv + ["--yes"]) == 0 and len(srv.paid_keys) == wavec.PILOT_CALLS
    c = json.loads((tmp_path / "REPRODUCTION_COST.json").read_text())
    assert [(x["run"], x["part"], x["calls"]) for x in c["lines"]] == [(HAIKU, "pilot", 48)]


def test_live_run_needs_the_public_tag(live, capsys, tmp_path):
    argv, _, _, mp = live
    mp.setattr(waveb, "public_tag_commit", lambda tag: "d" * 40)
    assert wavec.main(argv + ["--yes"]) == wavec.EXIT_REFUSED and "waveC-prereg" in capsys.readouterr().err
    assert json.loads(wavec.state_path(tmp_path).read_text())["status"] == "refused"
    mp.setattr(waveb, "public_tag_commit", lambda tag: None)         # not public, or no connection: no call, try again
    assert wavec.main(argv + ["--yes"]) == wavec.EXIT_CHECKPOINT
    st = json.loads(wavec.state_path(tmp_path).read_text())
    assert st["reason"] == "tag_not_seen" and wavec._epoch(st["earliest_resume"]) == T0 + wavec.HOLD_S


def test_live_all_goes_through_both_stages(live, srv, tmp_path, capsys):
    argv, gate, save, mp = live
    mp.setattr(wavec, "HttpTransport", lambda org, ws: srv)
    argv = ["--all", *argv[1:], "--yes"]
    save({k: v for k, v in gate.items() if k != "benchmarks"})
    assert wavec.main(argv) == wavec.EXIT_REFUSED and srv.created == []              # both decisions first
    save(gate)
    assert wavec.main(argv) == 0 and len(srv.paid_keys) == 48 + N
    assert json.loads((tmp_path / "DECISIONS.json").read_text())["benchmarks"] == gate["benchmarks"]
    assert "numpy" in capsys.readouterr().out
    assert wavec.main(argv) == 0 and len(srv.paid_keys) == 48 + N                    # nothing left


def test_benchmark_decisions_are_stored_before_the_first_pilot_call(live, srv, tmp_path, capsys):
    argv, gate, save, mp = live
    mp.setattr(wavec, "HttpTransport", lambda org, ws: srv)
    save({k: v for k, v in gate.items() if k != "benchmarks"})
    assert wavec.main(argv + ["--yes"]) == wavec.EXIT_REFUSED and srv.created == []
    save(gate)
    real, seen = srv.create, []
    srv.create = lambda requests: seen.append((tmp_path / "DECISIONS.json").exists()) or real(requests)
    assert wavec.main(argv + ["--yes"]) == 0 and seen and all(seen)
    save(dict(gate, benchmarks=dict(gate["benchmarks"], **{SONNET: "approve"})))      # after the pilot answers
    n = len(srv.created)
    for stage in ("--pilot", "--bench", "--all"):
        assert wavec.main([stage, *argv[1:], "--yes"]) == wavec.EXIT_REFUSED and len(srv.created) == n
        assert ("no finished pilot" if stage == "--bench" else "decisions differ") in capsys.readouterr().err


def test_owner_gate_file_encodings(live, srv, tmp_path, capsys):
    argv, gate, _, mp = live
    mp.setattr(wavec, "HttpTransport", lambda org, ws: srv)
    p = tmp_path / "OWNER_GATE.json"
    for bad in (b"{", b"[]", json.dumps(gate).encode("utf-16")):
        p.write_bytes(bad)
        assert wavec.main(argv + ["--yes"]) == wavec.EXIT_REFUSED and "not a JSON object" in capsys.readouterr().err
    p.write_text(json.dumps(gate), encoding="utf-8-sig")
    assert wavec.main(argv + ["--yes"]) == 0


def test_a_failed_state_survives_restarts(live, srv, tmp_path):
    argv, _, _, mp = live
    mp.setattr(wavec, "HttpTransport", lambda org, ws: srv)
    srv.edit = lambda res: [dict(r, result={"type": "canceled"}) for r in res]
    assert wavec.main(argv + ["--yes"]) == wavec.EXIT_FAILED
    n = len(srv.created)
    assert wavec.main(argv + ["--yes"]) in (wavec.EXIT_REFUSED, wavec.EXIT_FAILED) and len(srv.created) == n
    assert json.loads(wavec.state_path(tmp_path).read_text())["status"] == "failed"


def test_owner_gate_template_is_complete_and_closed():
    g = json.loads((REPO / "docs" / "wave_c" / "OWNER_GATE.template.json").read_text(encoding="utf-8"))
    assert set(g["pilots"]) == set(g["benchmarks"]) == set(ALL) and set(wavec.GATE_FACTS) <= set(g)
    assert not any(g[k] for k in ("organization_id", "workspace_id"))


def test_live_run_needs_a_clean_tree(live, capsys):
    argv, _, _, mp = live
    mp.setattr(wavec, "git_state", lambda: {"commit": COMMIT, "dirty": True})
    assert wavec.main(argv + ["--yes"]) == wavec.EXIT_REFUSED and "clean" in capsys.readouterr().err


@pytest.mark.parametrize("change", [{"pilots": None}, {"pilots": {HAIKU: "approve"}},
                                    {"pilots": {r: "decline" for r in ALL}}, {"pilots": {r: "yes" for r in ALL}},
                                    {"auto_reload_off": False}, {"purchased_balance_usd": 5},
                                    {"purchased_balance_usd": False}, {"payment_method_on_file": True},
                                    {"payment_method_on_file": None}, {"api_credit_claimed": "yes"},
                                    {"organization_id": ""}, {"workspace_id": None}])
def test_live_run_needs_the_owner_gate(live, change):
    argv, gate, save, _ = live
    save(dict(gate, **change))
    assert wavec.main(argv + ["--yes"]) == wavec.EXIT_REFUSED


def test_live_run_needs_the_window_and_no_mock_rows(live, srv, tmp_path, capsys):
    argv = live[0]
    assert wavec.main(argv[:3] + ["--yes"]) == wavec.EXIT_REFUSED and "--window-start" in capsys.readouterr().err
    piloted(tmp_path, srv, [HAIKU])
    assert wavec.main(argv + ["--yes"]) == wavec.EXIT_REFUSED and "mock rows" in capsys.readouterr().err


def test_benchmark_needs_all_decisions_and_all_approved_pilots(live, srv, tmp_path, capsys):
    argv, gate, save, mp = live
    mp.setattr(wavec, "HttpTransport", lambda org, ws: srv)
    mp.setattr(wavec, "assert_no_mock_rows", lambda root: None)
    bench = ["--bench", *argv[1:], "--yes"]
    save({k: v for k, v in gate.items() if k != "benchmarks"})
    assert wavec.main(bench) == wavec.EXIT_REFUSED and "six benchmarks" in capsys.readouterr().err
    both = dict(gate, benchmarks={r: "approve" if r in (HAIKU, SONNET) else "decline" for r in ALL})
    save(both)
    piloted(tmp_path, srv, [HAIKU], w=LIVE_WINDOW)
    assert wavec.main(bench) == wavec.EXIT_REFUSED and f"no finished pilot: {SONNET}" in capsys.readouterr().err
    assert srv.created == []
    piloted(tmp_path, srv, [SONNET], w=LIVE_WINDOW)
    assert wavec.main(bench) == 0 and set(srv.models) == {HAIKU, SONNET}


def test_benchmark_decisions_are_fixed_at_the_first_call(live, srv, tmp_path, capsys):
    argv, gate, save, mp = live
    mp.setattr(wavec, "HttpTransport", lambda org, ws: srv)
    mp.setattr(wavec, "assert_no_mock_rows", lambda root: None)
    bench = ["--bench", *argv[1:], "--yes"]
    gate = dict(gate, benchmarks={r: "approve" if r in (HAIKU, SONNET) else "decline" for r in ALL})
    save(gate)
    piloted(tmp_path, srv, [HAIKU, SONNET], w=LIVE_WINDOW)
    srv.fail_create = wavec.ApiFailure(402, "billing_error", "x")
    assert wavec.main(bench) == wavec.EXIT_CHECKPOINT
    srv.fail_create = None
    for r, v in ((SONNET, "decline"), (OPUS, "approve")):
        save(dict(gate, benchmarks=dict(gate["benchmarks"], **{r: v})))
        piloted(tmp_path, srv, [r], w=LIVE_WINDOW)
        assert wavec.main(bench) == wavec.EXIT_REFUSED and "decisions differ" in capsys.readouterr().err
    for bad in ({"reason": "results"}, {"date": ""}, {"run": FABLE}):
        save(dict(gate, later_declines=[dict({"run": SONNET, "date": "2026-12-22", "reason": "cost"}, **bad)]))
        assert wavec.main(bench) == wavec.EXIT_REFUSED and "later decline" in capsys.readouterr().err
    save(dict(gate, later_declines=[{"run": SONNET, "date": "2026-12-22", "reason": "cost"}]))
    assert wavec.main(bench) == 0 and set(srv.models) == {HAIKU}
    assert set(wavec.declined(tmp_path)) == {SONNET, OPUS, FABLE, SONNET_T, OPUS_M}
    assert wavec.decisions(tmp_path)["later_declines"][0]["reason"] == "cost"


# ---- the key and the REST client ------------------------------------------------------


def test_key_comes_only_from_its_own_variable(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-other")
    with pytest.raises(wavec.Refused, match=wavec.KEY_VAR):
        wavec.auth_headers()
    monkeypatch.setattr(wavec, "_user_env", lambda name: "from-user-env" if name == wavec.KEY_VAR else None)
    assert wavec.auth_headers() == {"x-api-key": "from-user-env"}
    monkeypatch.setenv(wavec.KEY_VAR, FAKE_KEY + "\n")
    assert wavec.auth_headers() == {"x-api-key": FAKE_KEY}   # the process environment comes first
    monkeypatch.setenv(wavec.KEY_VAR, "bad\nkey")
    with pytest.raises(wavec.Refused) as e:
        wavec.auth_headers()
    assert "bad" not in str(e.value)
    assert "ANTHROPIC_API_KEY" not in (REPO / "src" / "wavec.py").read_text(encoding="utf-8").replace(wavec.KEY_VAR, "")


@pytest.fixture()
def cli(monkeypatch, tmp_path):
    """The CLI, replaced at the subprocess call. `out` is a list of (exit code, stdout) replies."""
    exe = tmp_path / "ant.exe"
    exe.write_text("")
    monkeypatch.setenv(wavec.CLI_VAR, str(exe))
    st = {"calls": [], "out": []}

    def fake(cmd, **kw):
        st["calls"].append((cmd, kw))
        code, out = st["out"].pop(0) if len(st["out"]) > 1 else st["out"][0]
        if code is None:
            raise subprocess.TimeoutExpired(cmd, 60, output=out)
        return subprocess.CompletedProcess(cmd, code, out, "warning")
    monkeypatch.setattr(wavec.subprocess, "run", fake)
    return st


def test_sign_in_token_is_asked_for_each_time_and_only_as_an_access_token(cli, monkeypatch):
    cli["out"] = [(0, "tok-1\n"), (0, "tok-2\n")]
    assert wavec.auth_headers() == {"Authorization": "Bearer tok-1", "anthropic-beta": "oauth-2025-04-20"}
    assert wavec.auth_headers()["Authorization"] == "Bearer tok-2"
    for cmd, kw in cli["calls"]:
        assert cmd[1:] == ["auth", "print-credentials", "--access-token", "--profile", "wavec"] and kw["capture_output"]
    monkeypatch.setenv(wavec.KEY_VAR, FAKE_KEY)              # the key wins, and the CLI is not started
    assert wavec.auth_headers() == {"x-api-key": FAKE_KEY} and len(cli["calls"]) == 2


@pytest.mark.parametrize("reply", [(1, ""), (0, ""), (1, "tok-secret"), (0, "tok-secret two lines"), (None, "tok-secret")])
def test_absent_sign_in_is_a_checkpoint(cli, live, tmp_path, reply, capsys):
    cli["out"] = [reply]
    argv, _, _, mp = live
    mp.setattr(wavec, "HttpTransport", REAL_HTTP)
    assert wavec.main(argv + ["--yes"]) == wavec.EXIT_CHECKPOINT
    st = json.loads(wavec.state_path(tmp_path).read_text())
    assert st["reason"] == "auth" and "ant auth login" in st["detail"]
    assert wavec._epoch(st["earliest_resume"]) == T0 + wavec.HOLD_S
    out = capsys.readouterr()
    assert "tok-secret" not in out.out + out.err + json.dumps(st)


def test_sign_in_token_reaches_the_server_and_nothing_else(rest, cli, tmp_path, clock, monkeypatch, capsys):
    monkeypatch.delenv(wavec.KEY_VAR)
    cli["out"] = [(0, "sk-ant-oat01-secret")]
    t = wavec.HttpTransport("org", "ws", base=rest["base"])
    root = tmp_path / "out"
    wavec.run_batches([OPUS], root=root, transport=t, window=window(), pilot=True, sleep=clock.sleep)
    assert all(h["Authorization"] == "Bearer sk-ant-oat01-secret" and "x-api-key" not in {k.lower() for k in h}
               for _, _, h, _ in rest["seen"])
    out = capsys.readouterr()
    assert "secret" not in "".join(p.read_text(encoding="utf-8") for p in root.rglob("*") if p.is_file()) + out.out + out.err


def test_redaction():
    s = wavec._redact(f"{FAKE_KEY} Bearer abc wrkspc_01Ab 01234567-89ab-cdef-0123-456789abcdef")
    assert s == "sk-[redacted] Bearer [redacted] [id] [id]"


@pytest.fixture()
def rest(monkeypatch):
    """A local server that follows the documented reply shapes. `script` overrides one reply."""
    monkeypatch.setenv(wavec.KEY_VAR, FAKE_KEY)
    st = {"seen": [], "script": [], "batches": {}, "fake": wavec.MockTransport()}

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def reply(self, code, body, **headers):
            raw = body if isinstance(body, bytes) else json.dumps(body).encode()
            self.send_response(code)
            for k, v in {"anthropic_organization_id": "org", "anthropic_workspace_id": "ws", "content_length": str(len(raw)), **headers}.items():
                self.send_header(k.replace("_", "-"), v)
            self.end_headers()
            self.wfile.write(raw)

        def handle_any(self):
            body = self.rfile.read(int(self.headers.get("content-length") or 0))
            st["seen"].append((self.command, self.path, dict(self.headers), body))
            if st["script"]:
                return st["script"].pop(0)(self)
            if self.command == "POST":
                bid = st["fake"].create(json.loads(body)["requests"])
                return self.reply(200, {"id": bid})
            if self.path.endswith("/results"):
                return self.reply(200, "\n".join(map(json.dumps, st["fake"].results(self.path.split("/")[-2]))).encode())
            ids = sorted(st["fake"].batches, reverse=True)
            after = re.search(r"after_id=(\w+)", self.path)
            ids = ids[ids.index(after.group(1)) + 1:] if after else ids
            page = [{"id": i, "processing_status": "ended", "created_at": wavec._iso(st["fake"].batches[i]["created"]),
                     "ended_at": "2026-12-22T17:00:00.123456Z",
                     "request_counts": {"processing": 0, "succeeded": st["fake"].batches[i]["total"], "errored": 0,
                                        "canceled": 0, "expired": 0}} for i in ids[:1]]
            self.reply(200, {"data": page, "has_more": len(ids) > 1, "last_id": page[-1]["id"] if page else None})
        do_GET = do_POST = handle_any

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    st["base"] = f"http://127.0.0.1:{srv.server_port}"
    yield st
    srv.shutdown()
    srv.server_close()


def test_rest_client_end_to_end(rest, tmp_path, clock):
    t = wavec.HttpTransport("org", "ws", base=rest["base"])
    out = wavec.run_batches([OPUS], root=tmp_path, transport=t, window=window(), pilot=True, sleep=clock.sleep)
    assert out["runs"][OPUS]["done"] == wavec.PILOT_CALLS and wavec.pilot_verdict(OPUS, tmp_path)["admitted"]
    assert len(t.list_since(0)) == 2                          # read over two pages
    method, path, headers, body = next(x for x in rest["seen"] if x[0] == "POST")
    h = {k.lower(): v for k, v in headers.items()}
    assert (path, h["x-api-key"], h["anthropic-version"]) == ("/v1/messages/batches", FAKE_KEY, "2026-10-21")
    req = json.loads(body)["requests"][0]
    assert set(req) == {"custom_id", "params"} and req["params"]["model"] == OPUS
    stored = "".join(p.read_text(encoding="utf-8") for p in tmp_path.rglob("*") if p.is_file())
    assert FAKE_KEY not in stored


def test_rest_client_refuses_another_organization_and_a_missing_header(rest):
    with pytest.raises(wavec.Refused, match="organization"):
        wavec.HttpTransport("other", "ws", base=rest["base"])
    with pytest.raises(wavec.Refused, match="workspace"):
        wavec.HttpTransport("org", "ws2", base=rest["base"])
    t = REAL_HTTP("org", "ws", base=rest["base"])
    rest["script"].append(lambda h: h.reply(200, {"data": []}, anthropic_workspace_id="ws2"))
    with pytest.raises(wavec.Failed, match="changed"):
        t.list_since(0)
    rest["script"].append(lambda h: h.reply(200, {"data": []}, anthropic_organization_id=""))
    with pytest.raises(wavec.Refused, match="organization"):
        wavec.HttpTransport("org", "ws", base=rest["base"])


def _err(etype, msg, **details):
    return {"type": "error", "error": {"type": etype, "message": msg, **({"details": details} if details else {})}}


@pytest.mark.parametrize("reply,reason,ambiguous", [
    (lambda h: h.reply(400, _err("invalid_request_error", LOW_CREDIT)), "credits_exhausted", False),
    (lambda h: h.reply(402, _err("billing_error", "x")), "billing", False),
    (lambda h: h.reply(429, _err("rate_limit_error", "x"), retry_after="7"), "rate_limit", False),
    (lambda h: h.reply(429, _err("rate_limit_error", "x", error_code="enforced_spend_limit_reached")),
     "spend_limit_tier", False),
    (lambda h: h.reply(400, _err("invalid_request_error", "thinking: bad")), None, False),
    (lambda h: h.reply(529, _err("overloaded_error", "x")), "service", True),
    (lambda h: h.reply(500, b"<html>"), "service", True),
    (lambda h: h.reply(200, b"not json"), None, True),
    (lambda h: h.reply(307, b"", location="http://127.0.0.1:9/"), None, True),
    (lambda h: h.connection.close(), None, True),
])
def test_rest_client_error_classes(rest, reply, reason, ambiguous):
    t = wavec.HttpTransport("org", "ws", base=rest["base"])
    n = len(rest["seen"])
    rest["script"].append(reply)
    with pytest.raises(wavec.ApiFailure) as e:
        t.create([])
    f = e.value
    assert (wavec.classify(f.status, f.etype, f.code, f.message), f.ambiguous) == (reason, ambiguous)
    assert len(rest["seen"]) == n + 1                         # one request, no retry and no redirect
    assert FAKE_KEY not in str(f) and (f.retry_after == 7 if reason == "rate_limit" else f.retry_after is None)


# ---- cost record, analysis, pinned files ----------------------------------------------


def test_reproduction_cost(tmp_path, srv):
    piloted(tmp_path, srv, [HAIKU, OPUS], output=100)
    srv.edit = lambda res: [dict(r, result={"type": "expired"}) if r["custom_id"].endswith("_0") and i == 0 else r
                            for i, r in enumerate(_usage(res, 100))]
    run(tmp_path, srv, [HAIKU, OPUS])
    c = wavec.reproduction_cost(tmp_path)
    parts = {(x["run"], x["part"]): x for x in c["lines"]}
    assert parts[(OPUS, "pilot")]["calls"] == 48 and parts[(OPUS, "benchmark")]["calls"] == N
    assert parts[(OPUS, "benchmark")]["calls_without_usage"] == 3 and parts[(OPUS, "benchmark retries")]["calls"] >= 1
    assert (OPUS, "pilot retries") not in parts
    b = parts[(OPUS, "benchmark")]
    assert b["usd_standard"] == pytest.approx((b["input_tokens"] * 4 + b["output_tokens"] * 20) / 1e6, abs=1e-4)
    assert b["usd_batch"] == pytest.approx(b["usd_standard"] / 2, abs=1e-4)
    assert c["total"]["usd_batch"] == pytest.approx(spent(tmp_path)["spent"], abs=1e-3)
    wavec.write_reproduction_cost(tmp_path, tmp_path)
    md = (tmp_path / "REPRODUCTION_COST.md").read_text()
    assert "free monthly API credit" in md and "| Total |" in md and c["prices"]["source"] in md


def test_analysis_on_mock_rows(tmp_path, monkeypatch, capsys):
    wavec.planned.cache_clear()
    s, w = wavec.MockTransport(), wavec.Window(wavec._now() - 1, wavec._now() + 86400, 90)
    for pilot in (True, False):
        wavec.run_batches([SONNET, SONNET_T], root=tmp_path, transport=s, window=w, pilot=pilot, poll_s=0,
                          facts={"mock": True})
    got = rows(tmp_path, SONNET) + rows(tmp_path, SONNET_T)
    out = wavec.analyse(got, n_boot=200)
    assert out["mock"] is True and set(out["cells"]) == {f"{r}:{t}" for r in (SONNET, SONNET_T) for t in waveb.TASKS}
    for c in out["cells"].values():                           # labels depend on the prompt only
        assert c["included"] and c["jss_rep"] == 1.0 and c["ci95"][0] <= c["delta"] <= c["ci95"][1]
        assert c["items_lost"] == c["calls_truncated"] == 0 and c["n_items"] in (120, 130)
    text = json.dumps(out)
    assert "p_holm" not in text and all("D7" in x for x in out["sentences"])
    assert f"{SONNET}, effort low, thinking off, provider" in text and f"{SONNET_T}, effort low, thinking allowed" in text
    with pytest.raises(ValueError):
        wavec.analyse([dict(got[0], wave="B")])

    # losses, by cause: a refused, a missing and a removed call each drop their whole item
    fact = [dict(r) for r in got if r["run"] == SONNET and r["task"] == "factuality"]
    first = {}
    for r in fact:
        first.setdefault(r["item_id"], r)
    a, b, c = list(first.values())[:3]
    a["refusal"], c["trace_produced"] = True, True
    fact.remove(b)
    cell = wavec.analyse(fact, n_boot=50)["cells"][f"{SONNET}:factuality"]
    assert (cell["items_lost"], cell["items_with_refusal"], cell["items_with_missing_call"],
            cell["items_with_removed_call"], cell["n_clusters"]) == (3, 1, 1, 1, 117)
    assert cell["share_with_thinking_block"] == pytest.approx(1 / 479)

    # unstable repeats are flagged and keep their estimate; the support floor withholds one
    noisy = [dict(r, parsed_label=waveb.UNCLEAR) if r["repeat_index"] and i % 2 else r for i, r in enumerate(fact)]
    res = wavec.analyse(noisy, n_boot=50)
    cell = res["cells"][f"{SONNET}:factuality"]
    assert cell["included"] and cell["jss_rep_below_bar"] and cell["jss_rep"] < 0.90 and "below 0.90" in res["sentences"][0]
    keep = set(list(first)[:99])
    res = wavec.analyse([r for r in got if r["run"] == SONNET and r["item_id"] in keep], n_boot=50)
    assert not res["cells"][f"{SONNET}:factuality"]["included"] and "delta" not in res["cells"][f"{SONNET}:factuality"]

    # no analysis on changed code, or while a batch is open, even after the stop instant
    with monkeypatch.context() as m:
        m.setattr(wavec, "frozen_hashes", lambda: {})
        assert wavec.main(["--analyse", "--out-dir", str(tmp_path)]) == wavec.EXIT_REFUSED
        assert "hashes differ" in capsys.readouterr().err
    monkeypatch.setattr(wavec, "_now", lambda: wavec._epoch(wavec.ROSTER["stop_instant"]) + 1)
    wavec.Ledger(tmp_path).add("intent", "x", run=SONNET, pilot=False, ids={}, worst_usd=0.0, max_tokens=1)
    assert wavec.main(["--analyse", "--out-dir", str(tmp_path)]) == wavec.EXIT_REFUSED
    assert "in flight" in capsys.readouterr().err


def test_pilot_items_and_shared_source_records():
    from src import waveb_analysis as wa
    wavec.planned.cache_clear()
    source = {i: s for g in wa.source_groups().values() for i, s in g.items()}
    of = lambda pilot, t: {source[c["item_id"].replace("dryshape_", "")] for c in wavec.planned(HAIKU, pilot)  # noqa: E731
                           if c["task"] == t}
    assert of(True, "factuality") == {"validation[372]", "validation[814]"} <= of(False, "factuality")
    assert of(True, "coherence") == {"test[42]", "test[81]"} <= of(False, "coherence")
    assert of(True, "relevance") == {"query[11]", "query[20]"} <= of(False, "relevance")
    assert of(True, "preference") == {"query[28]", "query[41]"} <= of(False, "relevance")


def test_pinned_files_are_unchanged():
    from src import waver
    waveb.assert_frozen()
    waver.assert_frozen()
    wavec.assert_frozen()
