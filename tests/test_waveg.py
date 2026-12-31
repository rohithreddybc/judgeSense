"""Wave G tests: src/waveg.py, a port of tests/test_wavec.py. No live request: answers come from an
in-memory fake provider, the REST client talks to a server on 127.0.0.1, and git state, the public tag,
the key and the clock are monkeypatched. The real key variable is never read."""
from __future__ import annotations

import copy
import email
import email.policy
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

from src import waveb, waveg  # noqa: E402

COMMIT = "c" * 40
T0 = waveg._epoch("2026-12-29T12:00:00-05:00")
LUNA, TERRA, SOL, ASTRA = "gpt-6-luna", "gpt-6.1-terra", "gpt-6.2-sol", "gpt-6.3-astra"
TERRA_L, SOL_M = "gpt-6.1-terra.low", "gpt-6.2-sol.medium"
ALL = [LUNA, TERRA, SOL, ASTRA, TERRA_L, SOL_M]
_CALLS = {d: list(waveb.iter_calls(d)) for d in ("S120", "DRY")}
waveg.mock_label(_CALLS["S120"][0]["prompt"])       # fill the mock's prompt table before any test shortens the design
N, CHUNK = 72, 24                    # three blocks, one per chunk
LOW_CREDIT = "Your credit balance is exhausted."
FAKE_KEY = "sk-proj-test-not-a-key"


def low_credit():
    return waveg.ApiFailure(429, "insufficient_quota", LOW_CREDIT, code="credit_balance_exhausted")


REAL_HTTP = waveg.HttpTransport
LIVE_WINDOW = waveg.Window(T0 - 60, T0 + 86400)          # the dates that the live command line tests pass


class Crash(BaseException):
    """The process dies here."""


class Clock:
    def __init__(self):
        self.t = T0

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.t += s


def _guarding():
    """Whether the list read is the one-ledger guard's."""
    return sys._getframe(2).f_code.co_name == "assert_one_ledger"


class Server(waveg.MockTransport):
    """The fake provider. It outlives a runner crash, and records what it was asked to do."""

    def __init__(self, clock, latency=0.0):
        super().__init__()
        self.clock, self.latency = clock, latency
        self.created, self.max_open = [], 0
        self.fail_create = self.accept_then_fail = self.edit = None
        self.crash_after_accept = self.stuck = False
        self.fail_reads = 0

    def create(self, requests, chunk_id):
        if self.fail_create:
            raise self.fail_create
        bid = super().create(requests, chunk_id)
        self.batches[bid]["ended"] = self.clock.t + self.latency
        self.created.append([r["custom_id"] for r in requests])
        self.models = getattr(self, "models", []) + [requests[0]["body"]["model"]]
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
        if self.fail_reads and not _guarding():
            self.fail_reads -= 1
            raise waveg.ApiFailure(None, "connection", "timed out", ambiguous=True)
        return [dict(b, status="in_progress" if self.stuck or b["ended"] > self.clock.t else "ended")
                for b in super().list_since(t)]

    @property
    def paid_keys(self):
        return [re.sub(r"_\d+$", "", i) for b in self.created for i in b]


@pytest.fixture(autouse=True)
def no_real_key(monkeypatch):
    monkeypatch.delenv(waveg.KEY_VAR, raising=False)
    monkeypatch.setattr(waveg, "_user_env", lambda name: None)


@pytest.fixture()
def clock(monkeypatch):
    c = Clock()
    roster = copy.deepcopy(waveg.ROSTER)
    for s in roster["runs"].values():
        s["chunk_calls"] = CHUNK
    monkeypatch.setattr(waveg, "ROSTER", roster)
    monkeypatch.setattr(waveg, "_now", c)
    monkeypatch.setattr(waveb, "iter_calls", lambda d, *a, **k: iter(_CALLS[d][:N] if d == "S120" else _CALLS[d]))
    waveg.planned.cache_clear()
    yield c
    waveg.planned.cache_clear()


@pytest.fixture()
def srv(clock):
    return Server(clock)


def window(cap=62.0, start=T0 - 3600, hours=240.0):
    return waveg.Window(start, T0 + hours * 3600, cap)


def run(root, s, runs=(SOL,), w=None, **kw):
    return waveg.run_batches(list(runs), root=root, transport=s, window=w or window(), sleep=s.clock.sleep,
                             facts={"mock": True}, **kw)


def piloted(root, s, runs=(SOL,), output=None, w=None):
    """Finished pilots; then the counters start again."""
    old, s.edit = s.edit, (lambda res: _usage(res, output)) if output else None
    run(root, s, runs, pilot=True, w=w)
    s.edit, s.created, s.models, s.max_open = old, [], [], 0


def _usage(results, n):
    for r in results:
        r["result"]["message"]["usage"]["completion_tokens"] = n
    return results


def rows(root, r=SOL, pilot=False):
    return waveg._load(waveg.row_path(root, r, pilot))


def spent(root, w=None):
    return waveg.Ledger(root).committed_usd(w or window())


def errored(etype, message, code=None, status=None):
    def edit(results):
        err = {"type": etype, "message": message, "code": code}
        return [dict(r, result={"type": "errored", "error": err, "status": status}) for r in results]
    return edit


def chunk_worst(i=0, r=SOL, limit=2048):
    return sum(waveg.worst_usd(r, c["prompt"], limit) for c in waveg.planned(r)[i * CHUNK:(i + 1) * CHUNK])


# ---- requests, plan, prices, estimate -------------------------------------------------


def test_request_settings_per_run():
    want = {LUNA: ("none", 1024, 240), TERRA: ("none", 1024, 240), SOL: ("low", 4096, 96), ASTRA: ("low", 4096, 96),
            TERRA_L: ("low", 4096, 96), SOL_M: ("medium", 4096, 96)}
    assert waveg.run_order() == ALL == list(want)
    for r, (effort, limit, chunk) in want.items():
        spec = waveg.run_spec(r)
        p = waveg.request_params(spec, "x", spec["max_tokens"])
        assert set(p) == {"model", "messages", "max_completion_tokens", "reasoning_effort", "store"}
        assert (p["reasoning_effort"], p["max_completion_tokens"], spec["chunk_calls"]) == (effort, limit, chunk)
        assert p["model"] == r.replace(".low", "").replace(".medium", "") and p["store"] is False
        assert p["messages"] == [{"role": "developer", "content": waveb.SYSTEM_PROMPTS["wa"]},
                                 {"role": "user", "content": "x"}]
    assert waveg.ROSTER["stop_instant"] == "2027-01-07T18:00:00-05:00" and waveg.CAP_USD == 62.0


def test_plan_is_the_wave_b_s120_order_and_custom_ids_are_valid():
    waveg.planned.cache_clear()
    calls = waveg.planned(SOL)
    assert [c["row_id"] for c in calls] == [c["row_id"] for c in _CALLS["S120"]] and len(calls) == 2960
    ids = {waveg.custom_id(r, c["key"], 0) for r in ALL for c in waveg.planned(r)}
    assert len(ids) == 6 * 2960 and all(re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", i) for i in ids)
    pilot = waveg.planned(SOL, True)
    assert len(pilot) == waveg.PILOT_CALLS and not {c["item_id"] for c in pilot} & {c["item_id"] for c in calls}
    assert len({waveg.row_path(Path("x"), r, False) for r in ALL}) == 6


def test_wave_b_does_not_recognise_wave_g_conditions():
    for s in waveg.ROSTER["runs"].values():
        assert waveb.classify_cell("S120", waveg.condition(s)) is None


def test_price_table_as_read_on_28_dec():
    p = {m: (v["input"], v["cached_input"], v["output"])
         for m, v in waveg.ROSTER["prices"]["usd_per_million_tokens"].items()}
    assert p == {LUNA: (0.10, 0.01, 0.50), TERRA: (1, 0.05, 5), SOL: (2, 0.10, 10), ASTRA: (8, 0.40, 40)}
    assert (waveg.ROSTER["prices"]["batch_multiplier"], waveg.ROSTER["prices"]["residency_multiplier"]) == (0.5, 1.1)
    assert waveg.ROSTER["queue_limits"]["queue_limit_tokens"] == {LUNA: 20_000_000, TERRA: 1_350_000,
                                                                  SOL: 1_350_000, ASTRA: 1_350_000}
    u = {"prompt_tokens": 1_000_000, "completion_tokens": 100_000,
         "prompt_tokens_details": {"cached_tokens": 900_000}}                 # no discount for cached tokens
    assert waveg.actual_usd(SOL, u, "x", 1) == pytest.approx(1.5)
    assert waveg.actual_usd(SOL, None, "abc", 4096) == pytest.approx(waveg.worst_usd(SOL, "abc", 4096) / 1.1)


def test_input_bound_covers_every_measured_count():
    waveg.planned.cache_clear()
    measured = waveg._measured_input()
    pairs = [(measured[k], waveg.input_bound(c["prompt"])) for c in _CALLS["S120"]
             if (k := (c["task"], c["row_id"], c["arm"])) in measured]
    assert len(pairs) > 2000 and all(n <= b for n, b in pairs)


def test_estimate_cli_is_offline(capsys):
    waveg.planned.cache_clear()
    assert waveg.main(["--estimate"]) == 0
    out = capsys.readouterr().out
    assert all(r in out for r in ALL)
    for e in waveg.estimate():
        p = waveg.price(e["run"])
        assert e["input_est"] <= e["input_bound"]
        assert e["worst_batch"] == pytest.approx(
            1.1 * (e["input_bound"] * p["input"] + e["output_max"] * p["output"]) / 2e6)
        assert e["expected_standard"] == pytest.approx(2 * e["expected_batch"]) and e["expected_batch"] < e["worst_batch"]


# ---- a full run, alignment ------------------------------------------------------------


def test_full_run_aligns_by_key_and_never_repeats(tmp_path, srv):
    piloted(tmp_path, srv)                                   # results come back in reverse order
    out = run(tmp_path, srv)
    assert out["runs"][SOL]["done"] == N and len(srv.created) == 3
    by_key = {c["key"]: c for c in waveg.planned(SOL)}
    got = rows(tmp_path)
    assert len(got) == N
    for r in got:
        assert r["prompt_hash"] == waveb.prompt_hash(by_key[r["call_key"]]["prompt"])
        assert r["raw_text"] == waveg.mock_label(by_key[r["call_key"]]["prompt"])
        assert r["temperature"] is None and r["wave"] == "G" and (r["run"], r["model_requested"]) == (SOL, SOL)
    run(tmp_path, srv)                                       # a second run has nothing to do
    assert len(srv.created) == 3


def test_all_runs_in_order_with_chunks_in_parallel(tmp_path, clock):
    s = Server(clock, latency=1800)
    piloted(tmp_path, s, ALL)
    t = clock.t
    out = run(tmp_path, s, ALL)
    assert all(v["done"] == N for v in out["runs"].values()) and len(s.paid_keys) == len(set(s.paid_keys)) == 6 * N
    assert s.models == [m for r in ALL for m in [waveg.run_spec(r)["model"]] * 3]          # order of submission
    assert s.max_open == 18 and clock.t - t < 2 * 1800                          # one latency, not 18


def test_a_chunk_in_flight_is_not_submitted_twice(tmp_path, clock):
    s = Server(clock, latency=3600)
    piloted(tmp_path, s)
    with pytest.raises(waveg.Checkpoint) as e:
        run(tmp_path, s, max_idle_s=60)
    assert e.value.reason == "in_flight" and len(s.created) == 3
    assert waveg.progress(SOL, tmp_path)["todo"] == [] and waveg.progress(SOL, tmp_path)["in_flight"] == N
    assert run(tmp_path, s)["runs"][SOL]["done"] == N and len(s.created) == 3


def test_foreign_or_missing_ids_record_nothing(tmp_path, srv):
    piloted(tmp_path, srv)
    srv.edit = lambda res: res[:-1]
    with pytest.raises(waveg.Failed, match="custom_ids"):
        run(tmp_path, srv)
    assert rows(tmp_path) == [] and spent(tmp_path)["reserved"] > 0              # still held against the cap


def test_failed_reads_are_repeated_and_then_a_checkpoint(tmp_path, srv):
    piloted(tmp_path, srv)
    srv.fail_reads = waveg.MAX_READ_FAILURES - 1
    assert run(tmp_path, srv)["runs"][SOL]["done"] == N and len(srv.created) == 3
    srv = Server(srv.clock)                                  # the other ledger has its own provider
    piloted(tmp_path / "b", srv)
    srv.fail_reads = waveg.MAX_READ_FAILURES
    with pytest.raises(waveg.Checkpoint) as e:
        run(tmp_path / "b", srv)
    assert e.value.reason == "service" and len(srv.created) == 3


# ---- cap ------------------------------------------------------------------------------


def test_cap_refuses_a_chunk_that_could_exceed_it(tmp_path, srv):
    with pytest.raises(waveg.Checkpoint) as e:
        run(tmp_path, srv, pilot=True, w=window(cap=chunk_worst(limit=4096) * 0.5))
    assert e.value.reason == "spend_cap" and srv.created == [] and waveg.Ledger(tmp_path).chunks() == {}


@pytest.mark.parametrize("room", [1.05, 2.1, 9.0])
def test_reserved_plus_spent_never_exceeds_the_cap(tmp_path, clock, room, monkeypatch):
    s = Server(clock, latency=600)
    piloted(tmp_path, s)
    w = window(cap=spent(tmp_path)["total"] + room * max(chunk_worst(i) for i in range(3)))
    seen, real = [], waveg.Ledger.add

    def add(self, event, cid, **kw):
        real(self, event, cid, **kw)
        seen.append(self.committed_usd(w)["total"])
    monkeypatch.setattr(waveg.Ledger, "add", add)
    assert run(tmp_path, s, w=w)["runs"][SOL]["done"] == N      # room comes back as batches are collected
    assert max(seen) <= w.cap and s.max_open == min(int(room), 3)
    assert spent(tmp_path)["spent"] == pytest.approx(1.1 * sum(r["cost_usd"] for p in (False, True)
                                                               for r in rows(tmp_path, pilot=p)))


def test_a_chunk_is_cut_to_the_room_left(tmp_path, clock, monkeypatch):
    s = Server(clock)
    piloted(tmp_path, s)
    monkeypatch.setitem(waveg.ROSTER["runs"][SOL], "chunk_calls", 48)
    run(tmp_path, s, w=window(cap=spent(tmp_path)["total"] + 1.5 * chunk_worst()))
    assert [len(c) for c in s.created][0] in range(24, 48) and len(s.paid_keys) == N


def test_worst_case_usage_stops_at_the_cap(tmp_path, srv):
    piloted(tmp_path, srv)
    srv.edit = lambda res: _usage(res, 2048)
    cap = spent(tmp_path)["total"] + chunk_worst(0) + chunk_worst(1) * 0.5
    with pytest.raises(waveg.Checkpoint) as e:
        run(tmp_path, srv, w=window(cap=cap))
    assert e.value.reason == "spend_cap" and e.value.earliest == window().expires
    assert spent(tmp_path)["total"] <= cap and len(srv.created) == 1


@pytest.mark.parametrize("cap", [0, -1, waveg.CAP_USD + 0.01])
def test_cap_is_fixed(cap):
    with pytest.raises(waveg.Refused):
        waveg.Window(0, 1, cap)
    assert waveg.Window(0, 1).cap == 62.0
    with pytest.raises(SystemExit):
        waveg.main(["--pilot", "--cap-usd", "10"])


# ---- rules set by the pilot -----------------------------------------------------------


@pytest.mark.parametrize("output,limit", [(1024, 2048), (1025, 4096)])
def test_output_limit_rule(tmp_path, srv, output, limit):
    piloted(tmp_path, srv, output=output)
    assert waveg.output_limit(SOL, tmp_path, True) == 4096
    assert waveg.output_limit(SOL, tmp_path, False) == limit
    seen = []
    real = waveg.request_params
    waveg_params = lambda spec, p, m: seen.append(m) or real(spec, p, m)  # noqa: E731
    waveg.request_params, restore = waveg_params, real
    try:
        run(tmp_path, srv)
    finally:
        waveg.request_params = restore
    assert set(seen) == {limit} and {r["num_predict"] for r in rows(tmp_path)} == {limit}


def test_thinking_off_limit_is_fixed(tmp_path, srv):
    piloted(tmp_path, srv, [LUNA], output=1)
    assert waveg.output_limit(LUNA, tmp_path, False) == 1024


def test_projection_formula(tmp_path, srv):
    piloted(tmp_path, srv, output=300)
    v = waveg.pilot_verdict(SOL, tmp_path)
    assert (v["output_mean"], v["output_max"]) == (300, 300)
    prompts = [c["prompt"] for c in waveg.planned(SOL)]
    tokens = v["input_per_byte"] * sum(map(waveg.input_bound, prompts))
    assert waveg.projected_usd(SOL, prompts, tmp_path) == pytest.approx(1.25 * (tokens * 2 + 300 * N * 10) / 2e6)


def test_a_run_that_does_not_fit_waits_and_a_cheaper_later_one_starts(tmp_path, clock):
    s = Server(clock)
    piloted(tmp_path, s, ALL, output=1000, w=window(hours=72))
    used = spent(tmp_path)["total"]
    need = {r: waveg.projected_usd(r, [c["prompt"] for c in waveg.planned(r)], tmp_path) for r in (ASTRA, TERRA_L)}
    assert need[ASTRA] > need[TERRA_L]
    w = window(cap=used + need[ASTRA] * 0.99, hours=72)
    with pytest.raises(waveg.Checkpoint) as e:
        run(tmp_path, s, [ASTRA, TERRA_L], w=w)
    assert e.value.reason == "not_started" and ASTRA in e.value.detail and "cost" in e.value.detail
    assert set(s.models) == {TERRA}              # the model of TERRA_L
    run(tmp_path, s, [ASTRA, TERRA_L], w=window(hours=72))       # the same window with the room
    assert waveg.finished(ASTRA, tmp_path)


def test_a_started_run_continues_whatever_its_projection(tmp_path, clock):
    s = Server(clock)
    piloted(tmp_path, s, output=1000)
    led = waveg.Ledger(tmp_path)
    todo = waveg.progress(SOL, tmp_path)["todo"]
    small = window(cap=spent(tmp_path)["total"] + 0.01)
    assert "cost" in waveg.may_start(SOL, todo, tmp_path, led, small)
    led.add("intent", "x", run=SOL, pilot=False, ids={}, worst_usd=0.0, max_tokens=2048)
    assert waveg.may_start(SOL, todo, tmp_path, led, small) is None


def test_secondary_hour_ends_at_the_stop_instant(tmp_path, clock):
    piloted(tmp_path, Server(clock), [TERRA_L], w=window(hours=24 * 60))
    w, led, todo = window(hours=24 * 60), waveg.Ledger(tmp_path), waveg.progress(TERRA_L, tmp_path)["todo"]
    for before, ok in ((3700, True), (3500, False)):
        clock.t = waveg._epoch(waveg.ROSTER["stop_instant"]) - before
        assert (waveg.may_start(TERRA_L, todo, tmp_path, led, w) is None) == ok


def test_secondary_runs_need_an_hour(tmp_path, clock):
    s = Server(clock)
    piloted(tmp_path, s, [SOL, TERRA_L])
    led = waveg.Ledger(tmp_path)
    for hours, blocked in ((waveg.MARGIN_H + 0.9, True), (waveg.MARGIN_H + 1.1, False)):
        w = window(hours=hours + (clock.t - T0) / 3600)
        assert waveg.may_start(SOL, waveg.progress(SOL, tmp_path)["todo"], tmp_path, led, w) is None
        why = waveg.may_start(TERRA_L, waveg.progress(TERRA_L, tmp_path)["todo"], tmp_path, led, w)
        assert ("time" in (why or "")) is blocked


def test_go_decisions_ignore_labels(tmp_path, srv, monkeypatch):
    piloted(tmp_path, srv)
    before = (waveg.output_limit(SOL, tmp_path, False), waveg.projected_usd(SOL, ["abc"], tmp_path))
    real = waveg._load
    monkeypatch.setattr(waveg, "_load", lambda p: [dict(r, parsed_label="other", raw_text="other") for r in real(p)])
    assert before == (waveg.output_limit(SOL, tmp_path, False), waveg.projected_usd(SOL, ["abc"], tmp_path))


def test_pilot_verdict(tmp_path, srv):
    assert waveg.pilot_verdict(LUNA, tmp_path) is None
    piloted(tmp_path, srv, [LUNA])
    assert waveg.pilot_verdict(LUNA, tmp_path)["admitted"] is True
    assert all(r["dry_run"] and r["design"] == "DRY" for r in rows(tmp_path, LUNA, True))

    def leak(results):
        results[0]["result"]["message"]["usage"]["completion_tokens_details"] = {"reasoning_tokens": 7}
        return results
    srv.edit = leak
    run(tmp_path, srv, [TERRA, SOL], pilot=True)
    srv.edit, srv.created = None, []
    assert waveg.pilot_verdict(TERRA, tmp_path)["admitted"] is False            # thinking is off in this run
    assert waveg.pilot_verdict(SOL, tmp_path)["admitted"] is True
    run(tmp_path, srv, [TERRA])
    assert srv.created == [] and rows(tmp_path, TERRA) == []                    # not admitted: no benchmark call


# ---- windows --------------------------------------------------------------------------


@pytest.mark.parametrize("hours,reason", [(waveg.MARGIN_H - 0.01, "window_margin"), (-0.01, "window_expired")])
def test_no_submission_near_or_after_expiry(tmp_path, srv, hours, reason):
    with pytest.raises(waveg.Checkpoint) as e:
        run(tmp_path, srv, pilot=True, w=window(hours=hours, start=T0 - 86400))
    assert e.value.reason == reason and srv.created == []


def test_no_submission_after_the_stop_instant_but_results_are_collected(tmp_path, clock):
    s = Server(clock, latency=3600)
    piloted(tmp_path, s, w=window(hours=24 * 60))
    w = window(hours=24 * 60, cap=spent(tmp_path)["total"] + 1.05 * chunk_worst())
    clock.t = waveg._epoch(waveg.ROSTER["stop_instant"]) - 60
    with pytest.raises(waveg.Checkpoint) as e:
        run(tmp_path, s, w=w)
    assert e.value.reason == "stop_instant" and len(s.created) == 1 and len(rows(tmp_path)) == CHUNK


def test_there_is_one_window_and_everything_in_the_ledger_counts(tmp_path, srv):
    piloted(tmp_path, srv)
    w, before = window(), spent(tmp_path)["total"]
    later = waveg.Window(w.expires, w.expires + 30 * 86400)
    with pytest.raises(waveg.Refused, match="no second window"):
        run(tmp_path, srv, w=later)
    assert srv.created == [] and before > 0 and spent(tmp_path, later)["total"] == before


# ---- crash and resume -----------------------------------------------------------------


def test_crash_after_the_server_accepted_adopts_the_batch(tmp_path, srv):
    piloted(tmp_path, srv)
    srv.crash_after_accept = True
    with pytest.raises(Crash):
        run(tmp_path, srv)
    assert "intent" in [c["state"] for c in waveg.Ledger(tmp_path).chunks().values()]
    assert run(tmp_path, srv)["runs"][SOL]["done"] == N
    assert len(set(srv.paid_keys)) == len(srv.paid_keys) == N                    # nothing was paid twice


def test_lost_reply_to_create_is_reconciled_not_repeated(tmp_path, srv):
    piloted(tmp_path, srv)
    srv.accept_then_fail = waveg.ApiFailure(None, "connection", "timed out", ambiguous=True)
    with pytest.raises(waveg.Checkpoint) as e:
        run(tmp_path, srv)
    assert e.value.reason == "reconcile" and len(srv.created) == 1
    assert run(tmp_path, srv)["runs"][SOL]["done"] == N and len(set(srv.paid_keys)) == len(srv.paid_keys) == N


def test_create_that_never_arrived_waits_then_is_issued_once(tmp_path, srv):
    piloted(tmp_path, srv)
    srv.fail_create = waveg.ApiFailure(503, "api_error", "unavailable", ambiguous=True)
    with pytest.raises(waveg.Checkpoint):
        run(tmp_path, srv)
    srv.fail_create = None
    with pytest.raises(waveg.Checkpoint) as e:               # too early to conclude that it was lost
        run(tmp_path, srv)
    assert e.value.reason == "reconcile" and srv.created == []
    srv.clock.t += waveg.RECONCILE_WAIT_S + 1
    assert run(tmp_path, srv)["runs"][SOL]["done"] == N and len(set(srv.paid_keys)) == N == len(srv.paid_keys)


def test_a_matching_batch_in_progress_is_adopted(tmp_path, srv):
    piloted(tmp_path, srv)
    srv.crash_after_accept = True
    with pytest.raises(Crash):
        run(tmp_path, srv)
    srv.stuck, srv.clock.t = True, srv.clock.t + 10 * waveg.RECONCILE_WAIT_S
    with pytest.raises(waveg.Checkpoint) as e:
        run(tmp_path, srv)
    bench = [c for c in waveg.Ledger(tmp_path).chunks().values() if not c["pilot"]]
    assert e.value.reason == "in_flight" and bench[0]["state"] == "submitted" and bench[0]["adopted"]
    assert len(srv.created) == 3 and len(set(srv.paid_keys)) == len(srv.paid_keys) == N   # not sent twice
    srv.stuck = False
    assert run(tmp_path, srv)["runs"][SOL]["done"] == N and len(srv.created) == 3


def test_batches_of_other_programs_are_not_adopted(tmp_path, srv):
    piloted(tmp_path, srv)
    srv.create([{"custom_id": f"other{i}", "body": waveg.request_params(waveg.run_spec(SOL), c["prompt"], 9)}
                for i, c in enumerate(_CALLS["S120"][:CHUNK])], "b00002")       # the chunk id that is used next
    next(reversed(srv.batches.values()))["metadata"] = {"chunk_id": "b00002"}    # not a batch of this wave
    srv.created.clear()
    srv.crash_after_accept = True
    with pytest.raises(Crash):
        run(tmp_path, srv)
    assert run(tmp_path, srv)["runs"][SOL]["done"] == N and len(srv.paid_keys) == N


def test_crash_while_recording_results(tmp_path, srv, monkeypatch):
    piloted(tmp_path, srv)
    real = waveg._append

    def dying(recs, path):
        if "call_key" in recs[0]:
            real(recs[:10], path)
            with open(path, "a", encoding="utf-8") as f:
                f.write('{"call_key": "torn')                # killed in the middle of a write
            raise Crash()
        real(recs, path)
    monkeypatch.setattr(waveg, "_append", dying)
    with pytest.raises(Crash):
        run(tmp_path, srv)
    monkeypatch.setattr(waveg, "_append", real)
    assert run(tmp_path, srv)["runs"][SOL]["done"] == N and len(srv.paid_keys) == N
    keys = [r["call_key"] for r in rows(tmp_path)]
    assert len(keys) == len(set(keys)) == N


# ---- exhaustion -----------------------------------------------------------------------

CREATE_ERRORS = [
    (waveg.ApiFailure(429, "rate_limit_error", "slow down", retry_after=120.0), "rate_limit", 120),
    (waveg.ApiFailure(401, "invalid_request_error", "Incorrect API key", code="invalid_api_key"), "auth", waveg.HOLD_S),
    (waveg.ApiFailure(403, "invalid_request_error", "no access"), "permission", waveg.HOLD_S),
    (waveg.ApiFailure(429, None, "slow down", code="rate_limit_exceeded"), "rate_limit", waveg.HOLD_S),
    (waveg.ApiFailure(400, "invalid_request_error", "Enqueued token limit reached", code="token_limit_exceeded"),
     "rate_limit", waveg.HOLD_S),
]


@pytest.mark.parametrize("err,reason,earliest", CREATE_ERRORS)
def test_exhaustion_at_submission_is_one_attempt_and_a_checkpoint(tmp_path, srv, err, reason, earliest):
    piloted(tmp_path, srv)
    before, now, srv.fail_create = spent(tmp_path)["total"], srv.clock.t, err
    with pytest.raises(waveg.Checkpoint) as e:
        run(tmp_path, srv)
    want = now + earliest if isinstance(earliest, int) else earliest and waveg._epoch(earliest)
    assert (e.value.reason, e.value.earliest) == (reason, want)
    states = [c["state"] for c in waveg.Ledger(tmp_path).chunks().values() if not c["pilot"]]
    assert states == ["void"]                                # one try
    assert spent(tmp_path)["total"] == before
    srv.fail_create = None
    with pytest.raises(waveg.Checkpoint, match="stored hold"):                   # held, nothing is submitted
        run(tmp_path, srv)
    assert srv.created == []
    srv.clock.t = want
    assert run(tmp_path, srv)["runs"][SOL]["done"] == N                         # and it resumes
    assert waveg.pilot_verdict(SOL, tmp_path)["admitted"]


def test_exhaustion_stops_submission_but_collects_what_is_in_flight(tmp_path, clock):
    s = Server(clock, latency=600)
    piloted(tmp_path, s)
    real = s.create

    def second_fails(requests, chunk_id):
        if s.created:
            raise low_credit()
        return real(requests, chunk_id)
    s.create = second_fails
    w = window()
    with pytest.raises(waveg.Checkpoint) as e:
        run(tmp_path, s, w=w)
    assert (e.value.reason, e.value.earliest) == ("credits_exhausted", w.expires)
    assert len(rows(tmp_path)) == CHUNK and waveg.Ledger(tmp_path).open_chunks() == {}


def test_credit_used_up_in_the_middle_of_a_batch(tmp_path, srv):
    piloted(tmp_path, srv)
    srv.edit = lambda res: errored("insufficient_quota", LOW_CREDIT, "insufficient_quota")(res[:10]) + res[10:]
    w = window()
    with pytest.raises(waveg.Checkpoint) as e:
        run(tmp_path, srv, w=w)
    assert e.value.reason == "credits_exhausted" and e.value.earliest == w.expires
    n = sum(r["error"] is None for r in rows(tmp_path))
    assert n == len(srv.created) * (CHUNK - 10)
    srv.edit, sent = None, len(srv.created)
    srv.clock.t += 7 * 86400
    with pytest.raises(waveg.Checkpoint) as e:                                   # held to the expiry
        run(tmp_path, srv, w=w)
    assert e.value.reason == "credits_exhausted" and len(srv.created) == sent
    with pytest.raises(waveg.Refused, match="before the window expires"):
        waveg.clear_hold(waveg.Ledger(tmp_path), "credits_exhausted")


def test_exhausted_credit_holds_until_the_window_expires_even_before_anything_was_paid(tmp_path, srv):
    srv.fail_create = low_credit()
    with pytest.raises(waveg.Checkpoint) as e:
        run(tmp_path, srv, pilot=True)
    assert (e.value.reason, e.value.earliest) == ("credits_exhausted", window().expires)


@pytest.mark.parametrize("etype,status,reason", [("server_error", None, "service"), ("x", 503, "service"),
                                                 ])
def test_provider_errors_pause_the_wave_and_never_exclude_a_judge(tmp_path, srv, etype, status, reason):
    srv.edit = errored(etype, "x", status=status)
    for i in range(5):
        n = len(srv.created)
        with pytest.raises(waveg.Checkpoint) as e:
            run(tmp_path, srv, pilot=True)
        assert e.value.reason == reason and len(srv.created) == n + 2              # one round of the 48 calls, then a pause
        assert e.value.earliest == srv.clock.t + waveg.HOLD_S
        assert waveg.pilot_verdict(SOL, tmp_path) is None
        srv.clock.t += waveg.HOLD_S
    srv.edit = None
    run(tmp_path, srv, pilot=True)
    assert waveg.pilot_verdict(SOL, tmp_path)["admitted"]
    srv.edit = lambda res: errored(etype, "x", status=status)(res[:5]) + res[5:]                  # the same in the benchmark
    for i in range(5):
        with pytest.raises(waveg.Checkpoint):
            run(tmp_path, srv)
    srv.edit = None
    srv.clock.t += waveg.HOLD_S
    assert run(tmp_path, srv)["runs"][SOL] == {"planned": N, "done": N, "in_flight": 0}


def test_expired_requests_are_issued_again_and_a_cancellation_stops(tmp_path, srv):
    piloted(tmp_path, srv)
    half = lambda t: lambda res: [dict(r, result={"type": t}) if i % 2 else r for i, r in enumerate(res)]  # noqa: E731
    srv.edit = half("expired")
    assert run(tmp_path, srv)["runs"][SOL]["done"] == N and len(srv.paid_keys) > N
    piloted(tmp_path, srv, [LUNA])
    srv.edit = half("canceled")
    with pytest.raises(waveg.Failed, match="canceled"):
        run(tmp_path, srv, [LUNA])


def test_a_fast_local_clock_does_not_repeat_a_batch(tmp_path, srv):
    """The server's times are three hours behind the local ones."""
    piloted(tmp_path, srv)
    real = srv.create

    def behind(requests, chunk_id):
        try:
            return real(requests, chunk_id)
        finally:
            for b in srv.batches.values():
                b["created"] = min(b["created"], srv.clock.t - 3 * 3600)
    srv.create = behind
    srv.accept_then_fail = waveg.ApiFailure(None, "connection", "timed out", ambiguous=True)
    with pytest.raises(waveg.Checkpoint):
        run(tmp_path, srv)
    srv.clock.t += 2 * waveg.RECONCILE_WAIT_S
    assert run(tmp_path, srv)["runs"][SOL]["done"] == N and len(srv.paid_keys) == len(set(srv.paid_keys)) == N


def test_a_known_batch_that_is_not_listed_fails(tmp_path, clock):
    s = Server(clock, latency=7200)
    piloted(tmp_path, s)
    real = s.list_since
    s.list_since = lambda t: [b for b in real(t) if clock.t < T0 + 7300]             # another workspace's list
    clock.t = T0 + 7300
    with pytest.raises(waveg.Failed, match="not in the batch list"):
        run(tmp_path, s)
    assert clock.t >= T0 + 7300 + waveg.RECONCILE_WAIT_S                             # a new batch may be listed late


def test_the_dates_of_a_window_cannot_change(tmp_path, srv):
    piloted(tmp_path, srv)
    w = window()
    for bad in (waveg.Window(srv.clock.t, w.expires), waveg.Window(w.start, w.expires + 3600)):
        with pytest.raises(waveg.Refused, match="the ledger holds a credit window"):
            run(tmp_path, srv, w=bad)
    assert srv.created == [] and waveg.Ledger(tmp_path).windows() == [(w.start, w.expires)]


def test_worst_case_reserves_data_residency():
    call = waveg.planned(SOL)[0]
    worst = waveg.worst_usd(SOL, call["prompt"], 100)
    usage = {"prompt_tokens": waveg.input_bound(call["prompt"]), "completion_tokens": 100}
    assert waveg.actual_usd(SOL, usage, call["prompt"], 100) == pytest.approx(worst / 1.1)


def test_a_rejected_run_is_held_and_the_others_continue(tmp_path, clock, monkeypatch):
    """Rejected in the pilot (Haiku) and in the benchmark (Opus); the wave ends with the other runs done."""
    s = Server(clock)
    real, pilots = s.create, []

    def create(requests, chunk_id):
        m = requests[0]["body"]["model"]
        pilots.append(m)
        s.edit = None
        if m == LUNA or (m == SOL and pilots.count(SOL) == 6):       # one of several Opus benchmark chunks
            s.edit = errored("invalid_request_error", "effort: not supported", status=400)
        return real(requests, chunk_id)
    s.create = create
    monkeypatch.setattr(waveg, "MockTransport", lambda: s)
    argv = ["--all", "--mock", "--out-dir", str(tmp_path)]
    assert waveg.main(argv) == 0
    st = json.loads(waveg.state_path(tmp_path).read_text())
    assert st["status"] == "finished" and st["result"]["rejected"] == [LUNA, SOL]
    assert all(waveg.finished(r, tmp_path) for r in (TERRA, ASTRA, TERRA_L))
    n = len(s.created)
    assert waveg.main(argv) == 0 and len(s.created) == n                              # held: nothing is issued again
    got = waveg.run_status(tmp_path)
    assert got[LUNA]["status"] == "not run" and got[LUNA]["sentence"] == (
        "Exploratory (Wave G, gpt-6-luna, reasoning effort none, provider-default sampling): not run. Reason: "
        "the provider rejected its requests: invalid_request_error: effort: not supported.")
    assert got[SOL]["status"] == "incomplete" and f"of {N} calls answered. Reason: the provider" in got[SOL]["sentence"]
    assert got[ASTRA] == {"status": "complete", "answered": N, "planned": N, "notes": []}
    monkeypatch.setattr(waveg, "code_id", lambda: "amended")                          # corrected code may try again
    s.create = real
    s.edit = None
    assert waveg.main(argv) == 0 and all(waveg.finished(r, tmp_path) for r in ALL)


def test_the_reason_of_a_run_that_never_started_is_kept(tmp_path, clock, monkeypatch):
    s = Server(clock)
    piloted(tmp_path, s, ALL, output=1000)
    need = waveg.projected_usd(ASTRA, [c["prompt"] for c in waveg.planned(ASTRA)], tmp_path)
    w = window(cap=spent(tmp_path)["total"] + need * 0.99)
    with pytest.raises(waveg.Checkpoint):
        run(tmp_path, s, [ASTRA], w=w)
    assert [n["kind"] for n in waveg.Ledger(tmp_path).notes(ASTRA)] == ["waiting"]
    with pytest.raises(waveg.Checkpoint):
        run(tmp_path, s, [ASTRA], w=w)
    assert len(waveg.Ledger(tmp_path).notes(ASTRA)) == 1                              # the same reason, once
    monkeypatch.setattr(waveg, "MockTransport", lambda: s)
    clock.t = waveg._epoch(waveg.ROSTER["stop_instant"]) + 1
    assert waveg.main(["--all", "--mock", "--out-dir", str(tmp_path)]) == waveg.EXIT_CHECKPOINT
    got = waveg.run_status(tmp_path)[ASTRA]
    assert [n["why"].split(":")[0] for n in got["notes"]] == ["cost", "stop_instant"]
    assert f"not run. Reason: {got['notes'][0]['why']}." in got["sentence"] and "cost: projected" in got["sentence"]
    assert waveg.run_status(tmp_path / "empty")[ASTRA]["sentence"].endswith("not run. Reason: no command reached it.")


def test_rows_carry_the_code_that_issued_them(tmp_path, clock):
    """Issued under one commit, collected under another after a crash."""
    s = Server(clock, latency=600)
    s.crash_after_accept = True
    for code in ("old", "new"):
        try:
            waveg.run_batches([SOL], root=tmp_path, transport=s, window=window(), pilot=True, sleep=clock.sleep,
                              facts={"mock": True, "code_sha": f"sha-{code}", "commit": f"commit-{code}"})
        except Crash:
            assert code == "old"
            clock.t += 600                                   # the batch ends in the meantime
    got = {(r["chunk_id"], r["code_sha256"], r["runner_commit"]) for r in rows(tmp_path, SOL, True)}
    assert got == {("p00000", "sha-old", "commit-old"), ("p00001", "sha-new", "commit-new")}


@pytest.mark.parametrize("status,code", [(400, None), (404, "model_not_found"), (422, None)])
def test_a_rejected_post_holds_its_run_and_the_others_continue(tmp_path, srv, status, code):
    piloted(tmp_path, srv, [SOL, ASTRA])
    real = srv.create

    def create(requests, chunk_id):
        if requests[0]["body"]["model"] == SOL:
            raise waveg.ApiFailure(status, "invalid_request_error", "bad", code=code)
        return real(requests, chunk_id)
    srv.create = create
    out = run(tmp_path, srv, [SOL, ASTRA])
    assert out["rejected"] == [SOL] and out["runs"][ASTRA]["done"] == N and spent(tmp_path)["reserved"] == 0
    assert waveg.Ledger(tmp_path).rejected(SOL) and waveg.Ledger(tmp_path).holds() == {}


def test_another_unclassed_refusal_of_a_post_still_fails(tmp_path, srv):
    piloted(tmp_path, srv)
    srv.fail_create = waveg.ApiFailure(413, "invalid_request_error", "too large")
    with pytest.raises(waveg.Failed):
        run(tmp_path, srv)
    assert not waveg.Ledger(tmp_path).rejected(SOL)


def test_state_file_survives_a_reader(tmp_path, monkeypatch):
    real, n = waveg.os.replace, [0]

    def busy(a, b):
        n[0] += 1
        if n[0] < 4:
            raise PermissionError("in use")
        real(a, b)
    monkeypatch.setattr(waveg.os, "replace", busy)
    monkeypatch.setattr(waveg.time, "sleep", lambda s: None)
    waveg.write_state(tmp_path, "finished")
    assert json.loads(waveg.state_path(tmp_path).read_text())["status"] == "finished" and n[0] == 4


def test_failed_state_blocks_new_calls(tmp_path, srv):
    piloted(tmp_path, srv)
    waveg.write_state(tmp_path, "failed", detail="x")
    with pytest.raises(waveg.Refused, match="last run failed"):
        run(tmp_path, srv)
    assert srv.created == []


def test_wrong_model_and_cost_above_the_bound_fail(tmp_path, clock):
    def other(results):
        results[0]["result"]["message"]["model"] = "gpt-5.4"
        return results
    s = Server(clock)
    s.edit = other
    with pytest.raises(waveg.Failed, match="answered with model"):
        run(tmp_path / "a", s, pilot=True)
    assert waveg.pilot_verdict(SOL, tmp_path / "a") is None        # that row is an error, never a judgement
    s = Server(clock)
    s.edit = lambda res: _usage(res, 10 ** 6)
    with pytest.raises(waveg.Failed, match="bound is wrong"):
        run(tmp_path / "b", s, pilot=True)


def test_known_resume_time_blocks_new_calls_until_then(tmp_path, srv):
    piloted(tmp_path, srv)
    waveg.Ledger(tmp_path).hold("rate_limit", srv.clock.t + 60)
    waveg.write_state(tmp_path, "checkpoint", reason="tag_not_seen")             # a later state erases nothing
    with pytest.raises(waveg.Checkpoint, match="stored hold"):
        run(tmp_path, srv)
    assert srv.created == []
    srv.clock.t += 61
    assert run(tmp_path, srv)["runs"][SOL]["done"] == N


def test_refusal_truncation_and_trace_rows(tmp_path, srv):
    def edit(results):
        results[0]["result"]["message"]["choices"][0]["message"].update(content=None, refusal="I cannot help.")
        results[1]["result"]["message"]["choices"][0].update(finish_reason="length")
        results[2]["result"]["message"]["usage"]["completion_tokens_details"] = {"reasoning_tokens": 3}
        return results
    piloted(tmp_path, srv)
    srv.edit = edit
    run(tmp_path, srv)
    got = rows(tmp_path)
    ref, cut = [r for r in got if r["refusal"]], [r for r in got if r["truncated"]]
    assert len(ref) == len(cut) == 3 and sum(r["trace_produced"] for r in got) == 3
    assert all(r["parsed_label"] is None and r["error"] is None for r in ref)
    assert all((r["refusal_text"], r["provider_finish_reason"]) == ("I cannot help.", "stop") for r in ref)
    assert all(r["parsed_label"] == waveb.UNCLEAR for r in cut)                  # Wave B rule with thinking on
    assert len(srv.paid_keys) == N                                               # a refusal is not issued again


# ---- command line and live gates ------------------------------------------------------


def test_cli_writes_the_state_file_and_exit_code(tmp_path, srv, monkeypatch):
    srv.fail_create = waveg.ApiFailure(429, "rate_limit_error", f"key {FAKE_KEY} is limited", retry_after=60.0)
    monkeypatch.setattr(waveg, "MockTransport", lambda: srv)
    argv = ["--pilot", "--mock", "--out-dir", str(tmp_path)]
    assert waveg.main(argv) == waveg.EXIT_CHECKPOINT
    st = json.loads(waveg.state_path(tmp_path).read_text())
    assert (st["status"], st["reason"], st["remaining"]) == ("checkpoint", "rate_limit", {r: 48 for r in ALL})
    assert waveg._epoch(st["earliest_resume"]) == T0 + 60 and FAKE_KEY not in (tmp_path / "BATCHES.ndjson").read_text()
    assert FAKE_KEY not in json.dumps(st) 
    beat = json.loads((tmp_path / "HEARTBEAT.json").read_text())
    assert beat["stage"] == "pilot" and waveg._epoch(beat["ts"]) <= waveg._epoch(st["ts"])
    srv.fail_create, srv.clock.t = None, T0 + 61
    assert waveg.main(argv) == 0
    before = waveg.state_path(tmp_path).read_text()
    with waveg.OneRunner(tmp_path):
        assert waveg.main(argv) == waveg.EXIT_REFUSED
    assert waveg.state_path(tmp_path).read_text() == before  # a second runner leaves the first one's state alone
    assert waveg.main(argv) == 0


def test_lock_ends_with_a_killed_process(tmp_path):
    code = (f"import sys,time; sys.path[:0]=[{str(REPO)!r},{str(REPO / 'src')!r}]\n"
            f"import os; from pathlib import Path; from src import waveg\n"
            f"with waveg.OneRunner(Path({str(tmp_path)!r})): print(os.getpid(), flush=True); time.sleep(60)")
    p = subprocess.Popen([sys.executable, "-B", "-c", code], stdout=subprocess.PIPE, text=True)
    try:
        holder = int(p.stdout.readline())                    # the interpreter behind the launcher of a venv
        with pytest.raises(waveg.Refused, match="another run is active"):
            with waveg.OneRunner(tmp_path):
                pass
    finally:
        os.kill(holder, signal.SIGTERM)                      # on Windows this ends the process at once
        p.wait()
        p.stdout.close()
    with waveg.OneRunner(tmp_path):
        pass


def test_all_runs_the_pilots_then_the_benchmarks_and_restarts_anywhere(tmp_path, srv, monkeypatch):
    monkeypatch.setattr(waveg, "MockTransport", lambda: srv)
    argv = ["--all", "--mock", "--out-dir", str(tmp_path)]
    real, n = srv.create, [0]

    def dies(requests, chunk_id):
        n[0] += 1
        if n[0] % 7 == 0:
            srv.crash_after_accept = True
        return real(requests, chunk_id)
    srv.create = dies
    for _ in range(20):
        try:
            assert waveg.main(argv) == 0
            break
        except Crash:
            srv.crash_after_accept = False
    assert n[0] == (48 // CHUNK + N // CHUNK) * len(ALL)     # every chunk once, across the crashes
    assert len(srv.paid_keys) == len(set(srv.paid_keys)) == (48 + N) * len(ALL)
    assert all(waveg.finished(r, tmp_path) for r in ALL)
    assert json.loads(waveg.state_path(tmp_path).read_text())["status"] == "finished"


@pytest.fixture()
def live(tmp_path, srv, monkeypatch):
    """Every gate open for the Haiku pilot; no client may be built unless a test allows it."""
    monkeypatch.setattr(waveg, "assert_frozen", lambda: None)
    monkeypatch.setattr(waveg, "git_state", lambda: {"commit": COMMIT, "dirty": False})
    monkeypatch.setattr(waveb, "public_tag_commit", lambda tag: COMMIT if tag == "waveG-prereg-A1" else None)
    monkeypatch.setattr(waveg, "DOCS_DIR", tmp_path)
    monkeypatch.setattr(waveg, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(waveg.time, "sleep", srv.clock.sleep)

    def closed(*a, **k):
        raise AssertionError("a live client was built")
    monkeypatch.setattr(waveg, "HttpTransport", closed)
    only_haiku = {r: "approve" if r == LUNA else "decline" for r in ALL}
    gate = {"pilots": only_haiku, "benchmarks": only_haiku, "organization_id": "org", "project_id": "proj", "api_credit_claimed": True,
            "auto_reload_off": True, "purchased_balance_usd": 0, "payment_method_on_file": False, "data_sharing_off": True,
            "waveg_key_only_active_key": True, "credit_remaining_usd": 65.68,
            "pilot_cost_check": {"result": "passed", "openai_usd": 0, "runner_usd": 0, "date": "2027-01-01T00:00:00Z"}}
    save = lambda g: (tmp_path / "OWNER_GATE.json").write_text(json.dumps(g))  # noqa: E731
    save(gate)
    waveg.ROSTER.update(window_start=waveg._iso(T0 - 60), window_expires=waveg._iso(T0 + 86400))
    argv = ["--pilot", "--out-dir", str(tmp_path), "--window-start", waveg._iso(T0 - 60),
            "--window-expires", waveg._iso(T0 + 86400)]
    return argv, gate, save, monkeypatch


def test_live_run_needs_yes(live, capsys):
    assert waveg.main(live[0]) == waveg.EXIT_REFUSED and "--yes" in capsys.readouterr().err


def test_live_run_passes_when_every_gate_is_open(live, srv, tmp_path):
    argv, _, _, mp = live
    mp.setattr(waveg, "HttpTransport", lambda org, project: srv)
    assert waveg.main(argv + ["--yes"]) == 0 and len(srv.paid_keys) == waveg.PILOT_CALLS
    c = json.loads((tmp_path / "REPRODUCTION_COST.json").read_text())
    assert [(x["run"], x["part"], x["calls"]) for x in c["lines"]] == [(LUNA, "pilot", 48)]


def test_live_run_needs_the_public_tag(live, capsys, tmp_path):
    argv, _, _, mp = live
    mp.setattr(waveb, "public_tag_commit", lambda tag: "d" * 40)
    assert waveg.main(argv + ["--yes"]) == waveg.EXIT_REFUSED and "waveG-prereg" in capsys.readouterr().err
    assert json.loads(waveg.state_path(tmp_path).read_text())["status"] == "refused"
    mp.setattr(waveb, "public_tag_commit", lambda tag: None)         # not public, or no connection: no call, try again
    assert waveg.main(argv + ["--yes"]) == waveg.EXIT_CHECKPOINT
    st = json.loads(waveg.state_path(tmp_path).read_text())
    assert st["reason"] == "tag_not_seen" and waveg._epoch(st["earliest_resume"]) == T0 + waveg.HOLD_S


def test_live_all_goes_through_both_stages(live, srv, tmp_path, capsys):
    argv, gate, save, mp = live
    mp.setattr(waveg, "HttpTransport", lambda org, project: srv)
    argv = ["--all", *argv[1:], "--yes"]
    save({k: v for k, v in gate.items() if k != "benchmarks"})
    assert waveg.main(argv) == waveg.EXIT_REFUSED and srv.created == []              # both decisions first
    mp.setattr(waveg, "assert_pilot_cost_check", lambda *a: None)                    # tested on its own
    save(gate)
    assert waveg.main(argv) == 0 and len(srv.paid_keys) == 48 + N
    assert json.loads((tmp_path / "DECISIONS.json").read_text())["benchmarks"] == gate["benchmarks"]
    assert "numpy" in capsys.readouterr().out
    assert waveg.main(argv) == 0 and len(srv.paid_keys) == 48 + N                    # nothing left


def test_benchmark_decisions_are_stored_before_the_first_pilot_call(live, srv, tmp_path, capsys):
    argv, gate, save, mp = live
    mp.setattr(waveg, "HttpTransport", lambda org, project: srv)
    save({k: v for k, v in gate.items() if k != "benchmarks"})
    assert waveg.main(argv + ["--yes"]) == waveg.EXIT_REFUSED and srv.created == []
    save(gate)
    real, seen = srv.create, []
    srv.create = lambda *a: seen.append((tmp_path / "DECISIONS.json").exists()) or real(*a)
    assert waveg.main(argv + ["--yes"]) == 0 and seen and all(seen)
    save(dict(gate, pilots=dict(gate["pilots"], **{TERRA: "approve"}),              # after the pilot answers
              benchmarks=dict(gate["benchmarks"], **{TERRA: "approve"})))
    n = len(srv.created)
    for stage in ("--pilot", "--bench", "--all"):
        assert waveg.main([stage, *argv[1:], "--yes"]) == waveg.EXIT_REFUSED and len(srv.created) == n
        assert ("no finished pilot" if stage == "--bench" else "decisions differ") in capsys.readouterr().err


def test_owner_gate_file_encodings(live, srv, tmp_path, capsys):
    argv, gate, _, mp = live
    mp.setattr(waveg, "HttpTransport", lambda org, project: srv)
    p = tmp_path / "OWNER_GATE.json"
    for bad in (b"{", b"[]", json.dumps(gate).encode("utf-16")):
        p.write_bytes(bad)
        assert waveg.main(argv + ["--yes"]) == waveg.EXIT_REFUSED and "not a JSON object" in capsys.readouterr().err
    p.write_text(json.dumps(gate), encoding="utf-8-sig")
    assert waveg.main(argv + ["--yes"]) == 0


def test_a_failed_state_survives_restarts(live, srv, tmp_path):
    argv, _, _, mp = live
    mp.setattr(waveg, "HttpTransport", lambda org, project: srv)
    srv.edit = lambda res: [dict(r, result={"type": "canceled"}) for r in res]
    assert waveg.main(argv + ["--yes"]) == waveg.EXIT_FAILED
    n = len(srv.created)
    assert waveg.main(argv + ["--yes"]) in (waveg.EXIT_REFUSED, waveg.EXIT_FAILED) and len(srv.created) == n
    assert json.loads(waveg.state_path(tmp_path).read_text())["status"] == "failed"


def test_owner_gate_template_is_complete_and_closed():
    g = json.loads((REPO / "docs" / "wave_g" / "OWNER_GATE.template.json").read_text(encoding="utf-8"))
    assert set(g["pilots"]) == set(g["benchmarks"]) == set(ALL) and set(waveg.GATE_FACTS) <= set(g)
    assert not any(g[k] for k in ("organization_id", "project_id"))
    assert g["credit_remaining_usd"] is None and g["waveg_key_only_active_key"] is None


def test_live_run_needs_a_clean_tree(live, capsys):
    argv, _, _, mp = live
    mp.setattr(waveg, "git_state", lambda: {"commit": COMMIT, "dirty": True})
    assert waveg.main(argv + ["--yes"]) == waveg.EXIT_REFUSED and "clean" in capsys.readouterr().err


@pytest.mark.parametrize("change", [{"pilots": None}, {"pilots": {LUNA: "approve"}},
                                    {"pilots": {r: "decline" for r in ALL}}, {"pilots": {r: "yes" for r in ALL}},
                                    {"auto_reload_off": False}, {"purchased_balance_usd": 5},
                                    {"purchased_balance_usd": False}, {"payment_method_on_file": True},
                                    {"payment_method_on_file": None}, {"api_credit_claimed": "yes"},
                                    {"organization_id": ""}, {"project_id": None},
                                    {"data_sharing_off": False}, {"data_sharing_off": None},
                                    {"data_sharing_off": 1}, {"data_sharing_off": "true"},
                                    {"waveg_key_only_active_key": False}, {"waveg_key_only_active_key": None},
                                    {"waveg_key_only_active_key": "false"},
                                    {"waveg_key_only_active_key": False, "other_active_keys": []},
                                    {"waveg_key_only_active_key": False, "other_active_keys": [{"name": "p"}]},
                                    {"waveg_key_only_active_key": False,
                                     "other_active_keys": [{"name": "p", "hard_limit_usd_per_month": 0}]},
                                    {"waveg_key_only_active_key": False,
                                     "other_active_keys": [{"name": "p", "hard_limit_usd_per_month": True}]},
                                    {"waveg_key_only_active_key": False,
                                     "other_active_keys": [{"name": "", "hard_limit_usd_per_month": 5}]},
                                    {"waveg_key_only_active_key": False,
                                     "other_active_keys": [{"name": "p", "hard_limit_usd_per_month": 5},
                                                           {"name": "p", "hard_limit_usd_per_month": 5}]},
                                    {"waveg_key_only_active_key": False, "other_active_keys": {"p": 5}},
                                    {"waveg_key_only_active_key": False, "other_active_keys": ["p"]},
                                    {"waveg_key_only_active_key": False,
                                     "other_active_keys": [{"name": "p", "hard_limit_usd_per_month": float("nan")}]},
                                    {"waveg_key_only_active_key": False,
                                     "other_active_keys": [{"name": "p", "hard_limit_usd_per_month": float("inf")}]},
                                    {"waveg_key_only_active_key": False,
                                     "other_active_keys": [{"name": "p", "hard_limit_usd_per_month": -5}]},
                                    {"waveg_key_only_active_key": False,
                                     "other_active_keys": [{"name": "p", "hard_limit_usd_per_month": "5"}]},
                                    {"waveg_key_only_active_key": False,
                                     "other_active_keys": [{"name": 7, "hard_limit_usd_per_month": 5}]},
                                    {"waveg_key_only_active_key": True,
                                     "other_active_keys": [{"name": "p", "hard_limit_usd_per_month": 5}]},
                                    {"credit_remaining_usd": None}, {"credit_remaining_usd": "65"},
                                    {"credit_remaining_usd": True}, {"credit_remaining_usd": 3.68}])
def test_live_run_needs_the_owner_gate(live, change):
    argv, gate, save, _ = live
    save(dict(gate, **change))
    assert waveg.main(argv + ["--yes"]) == waveg.EXIT_REFUSED


def test_live_run_needs_the_window_and_no_mock_rows(live, srv, tmp_path, capsys):
    argv = live[0]
    for i, flag in ((4, "--window-start"), (6, "--window-expires")):
        other = list(argv)
        other[i] = waveg._iso(T0 + 7)
        assert waveg.main(other + ["--yes"]) == waveg.EXIT_REFUSED and flag in capsys.readouterr().err
    piloted(tmp_path, srv, [LUNA])
    assert waveg.main(argv + ["--yes"]) == waveg.EXIT_REFUSED and "mock rows" in capsys.readouterr().err


def test_benchmark_needs_all_decisions_and_all_approved_pilots(live, srv, tmp_path, capsys):
    argv, gate, save, mp = live
    mp.setattr(waveg, "HttpTransport", lambda org, project: srv)
    mp.setattr(waveg, "assert_no_mock_rows", lambda root: None)
    mp.setattr(waveg, "assert_pilot_cost_check", lambda *a: None)   # tested on its own
    bench = ["--bench", *argv[1:], "--yes"]
    save({k: v for k, v in gate.items() if k != "benchmarks"})
    assert waveg.main(bench) == waveg.EXIT_REFUSED and "six benchmarks" in capsys.readouterr().err
    both = {r: "approve" if r in (LUNA, TERRA) else "decline" for r in ALL}
    both = dict(gate, pilots=both, benchmarks=both)
    save(both)
    piloted(tmp_path, srv, [LUNA], w=LIVE_WINDOW)
    assert waveg.main(bench) == waveg.EXIT_REFUSED and f"no finished pilot: {TERRA}" in capsys.readouterr().err
    assert srv.created == []
    piloted(tmp_path, srv, [TERRA], w=LIVE_WINDOW)
    assert waveg.main(bench) == 0 and set(srv.models) == {LUNA, TERRA}


def test_benchmark_decisions_are_fixed_at_the_first_call(live, srv, tmp_path, capsys):
    argv, gate, save, mp = live
    mp.setattr(waveg, "HttpTransport", lambda org, project: srv)
    mp.setattr(waveg, "assert_no_mock_rows", lambda root: None)
    mp.setattr(waveg, "assert_pilot_cost_check", lambda *a: None)   # tested on its own
    bench = ["--bench", *argv[1:], "--yes"]
    gate = dict(gate, pilots={r: "approve" for r in ALL},
                benchmarks={r: "approve" if r in (LUNA, TERRA) else "decline" for r in ALL})
    save(gate)
    piloted(tmp_path, srv, [LUNA, TERRA], w=LIVE_WINDOW)
    srv.fail_create = waveg.ApiFailure(429, "rate_limit_error", "x")
    assert waveg.main(bench) == waveg.EXIT_CHECKPOINT
    srv.fail_create = None
    srv.clock.t += waveg.HOLD_S
    for r, v in ((TERRA, "decline"), (SOL, "approve")):
        save(dict(gate, benchmarks=dict(gate["benchmarks"], **{r: v})))
        piloted(tmp_path, srv, [r], w=LIVE_WINDOW)
        assert waveg.main(bench) == waveg.EXIT_REFUSED and "decisions differ" in capsys.readouterr().err
    for bad in ({"reason": "results"}, {"date": ""}, {"run": ASTRA}):
        save(dict(gate, later_declines=[dict({"run": TERRA, "date": "2026-12-22", "reason": "cost"}, **bad)]))
        assert waveg.main(bench) == waveg.EXIT_REFUSED and "later decline" in capsys.readouterr().err
    save(dict(gate, later_declines=[{"run": TERRA, "date": "2026-12-22", "reason": "cost"}]))
    assert waveg.main(bench) == 0 and set(srv.models) == {LUNA}
    assert set(waveg.declined(tmp_path)) == {TERRA, SOL, ASTRA, TERRA_L, SOL_M}
    assert waveg.decisions(tmp_path)["later_declines"][0]["reason"] == "cost"


# ---- the key and the REST client ------------------------------------------------------


def test_key_comes_only_from_its_own_variable(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-other")
    with pytest.raises(waveg.Refused, match=waveg.KEY_VAR):
        waveg.auth_headers()
    monkeypatch.setattr(waveg, "_user_env", lambda name: "from-user-env" if name == waveg.KEY_VAR else None)
    assert waveg.auth_headers() == {"Authorization": "Bearer from-user-env"}
    monkeypatch.setenv(waveg.KEY_VAR, FAKE_KEY + "\n")
    assert waveg.auth_headers() == {"Authorization": f"Bearer {FAKE_KEY}"}    # the process environment comes first
    monkeypatch.setenv(waveg.KEY_VAR, "bad\nkey")
    with pytest.raises(waveg.Refused) as e:
        waveg.auth_headers()
    assert "bad" not in str(e.value)
    assert "OPENAI_API_KEY" not in (REPO / "src" / "waveg.py").read_text(encoding="utf-8").replace(waveg.KEY_VAR, "")


def test_redaction():
    s = waveg._redact(f"{FAKE_KEY} sk-proj-ab****cdEF Bearer abc org-AbC123xyz proj_AbC123xyz "
                      "01234567-89ab-cdef-0123-456789abcdef")
    assert s == "sk-[redacted] sk-[redacted] Bearer [redacted] [id] [id] [id]"
    assert waveg._redact("project_spend_limit_exceeded") == "project_spend_limit_exceeded"


def _multipart(headers, body):
    msg = email.message_from_bytes(b"Content-Type: " + headers["content-type"].encode() + b"\r\n\r\n" + body,
                                   policy=email.policy.HTTP)
    return {p.get_param("name", header="content-disposition"): p for p in msg.iter_parts()}


@pytest.fixture()
def rest(monkeypatch):
    """A local server that follows the documented reply shapes of files and batches. `script` overrides one
    reply; `edit` changes the output lines; `batch` changes a new batch."""
    monkeypatch.setenv(waveg.KEY_VAR, FAKE_KEY)
    st = {"seen": [], "script": [], "batches": {}, "files": {}, "uploads": [], "batch": None,
          "fake": waveg.MockTransport()}

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def reply(self, code, body, **headers):
            raw = body if isinstance(body, bytes) else json.dumps(body).encode()
            self.send_response(code)
            for k, v in {"openai_organization": "org", "openai_project": "proj", "content_length": str(len(raw)),
                         **headers}.items():
                if v is not None:
                    self.send_header(k.replace("_", "-"), v)
            self.end_headers()
            self.wfile.write(raw)

        def handle_any(self):
            body = self.rfile.read(int(self.headers.get("content-length") or 0))
            headers = {k.lower(): v for k, v in self.headers.items()}
            st["seen"].append((self.command, self.path, headers, body))
            if st["script"]:
                return st["script"].pop(0)(self)
            if (self.command, self.path) == ("POST", "/v1/files"):
                parts = _multipart(headers, body)
                fid = f"file-{len(st['files'])}"
                st["files"][fid] = parts["file"].get_payload(decode=True)
                st["uploads"].append((parts["purpose"].get_content().strip(), parts["file"].get_filename(),
                                      parts["file"].get_content_type()))
                return self.reply(200, {"id": fid, "object": "file"})
            if (self.command, self.path) == ("POST", "/v1/batches"):
                req = json.loads(body)
                lines = [json.loads(x) for x in st["files"][req["input_file_id"]].decode().split("\n") if x]
                out = []
                for x in lines:
                    a = st["fake"].answer(x)
                    out.append({"custom_id": x["custom_id"], "error": None,
                                "response": {"status_code": 200, "body": a["result"]["message"]}})
                bid = f"batch_{len(st['batches']):03d}"
                st["files"][f"out-{bid}"] = "\n".join(map(json.dumps, out)).encode()
                b = {"id": bid, "object": "batch", "status": "completed", "created_at": int(waveg._now()),
                     "completed_at": int(waveg._now()), "metadata": req["metadata"], "errors": None,
                     "output_file_id": f"out-{bid}", "error_file_id": None, "request": req,
                     "request_counts": {"total": len(lines), "completed": len(lines), "failed": 0}}
                st["batches"][bid] = st["batch"](b) if st["batch"] else b
                return self.reply(200, st["batches"][bid])
            m = re.fullmatch(r"/v1/files/([\w-]+)/content", self.path)
            if m:
                return self.reply(200, st["files"][m.group(1)])
            m = re.fullmatch(r"/v1/batches/(\w+)", self.path)
            if m:
                return self.reply(200, st["batches"][m.group(1)])
            ids = sorted(st["batches"], reverse=True)
            after = re.search(r"after=(\w+)", self.path)
            ids = ids[ids.index(after.group(1)) + 1:] if after else ids
            page = [st["batches"][i] for i in ids[:1]]
            self.reply(200, {"data": page, "has_more": len(ids) > 1, "last_id": page[-1]["id"] if page else None})
        do_GET = do_POST = handle_any

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    st["base"] = f"http://127.0.0.1:{srv.server_port}"
    yield st
    srv.shutdown()
    srv.server_close()


def client(rest, org="org", project="proj"):
    return REAL_HTTP(org, project, base=rest["base"])


def test_rest_client_end_to_end(rest, tmp_path, clock):
    t = client(rest)
    out = waveg.run_batches([SOL], root=tmp_path, transport=t, window=window(), pilot=True, sleep=clock.sleep)
    assert out["runs"][SOL]["done"] == waveg.PILOT_CALLS and waveg.pilot_verdict(SOL, tmp_path)["admitted"]
    assert len(t.list_since(0)) == 2                          # read over two pages
    assert rest["uploads"] == [("batch", "p00000.jsonl", "application/jsonl"),
                               ("batch", "p00001.jsonl", "application/jsonl")]
    made = rest["batches"]["batch_000"]["request"]
    assert made == {"input_file_id": "file-0", "endpoint": "/v1/chat/completions", "completion_window": "24h",
                    "metadata": {"chunk_id": "p00000", "wave": "G", "ledger": waveg.Ledger(tmp_path).nonce()}}
    line = json.loads(rest["files"]["file-0"].decode().split("\n")[0])
    assert set(line) == {"custom_id", "method", "url", "body"} and line["custom_id"].startswith("wg_")
    assert (line["method"], line["url"], line["body"]["model"]) == ("POST", "/v1/chat/completions", SOL)
    assert all(h["authorization"] == f"Bearer {FAKE_KEY}" for _, _, h, _ in rest["seen"])
    stored = "".join(p.read_text(encoding="utf-8") for p in tmp_path.rglob("*") if p.is_file())
    assert FAKE_KEY not in stored


def test_all_against_the_local_server_and_mock_rows_refused(rest, live, tmp_path, monkeypatch):
    argv, _, _, mp = live
    mp.setattr(waveg, "HttpTransport", lambda org, project: client(rest, org, project))
    mp.setattr(waveg, "assert_pilot_cost_check", lambda *a: None)     # tested on its own
    assert waveg.main(["--all", *argv[1:], "--yes"]) == 0
    assert waveg.finished(LUNA, tmp_path) and waveg.finished(LUNA, tmp_path, True)
    assert len(rows(tmp_path, LUNA)) == N and {r["mock"] for r in rows(tmp_path, LUNA)} == {False}
    other = tmp_path / "mocked"
    assert waveg.main(["--pilot", "--mock", "--out-dir", str(other)]) == 0
    with pytest.raises(waveg.Refused, match="mock rows"):
        waveg.assert_no_mock_rows(other)


def test_header_check_at_start_and_later(rest):
    for org, project, name in (("other", "proj", "openai-organization"), ("org", "p2", "openai-project"),
                               ("", "proj", "openai-organization")):
        with pytest.raises(waveg.Refused, match=name):
            client(rest, org, project)
    for bad in ({"openai_organization": None}, {"openai_project": None}, {"openai_project": "p2"}):
        rest["script"].append(lambda h, bad=bad: h.reply(200, {"data": []}, **bad))
        with pytest.raises(waveg.Refused, match="openai-"):
            client(rest)
        t = client(rest)
        rest["script"].append(lambda h, bad=bad: h.reply(200, {"data": []}, **bad))
        with pytest.raises(waveg.Failed, match="changed"):
            t.list_since(0)


def _err(etype, msg, code=None):
    return {"error": {"type": etype, "message": msg, "code": code, "param": None}}


@pytest.mark.parametrize("reply,reason,ambiguous", [
    (lambda h: h.reply(429, _err("insufficient_quota", "x", "insufficient_quota")), "credits_exhausted", False),
    (lambda h: h.reply(402, _err(None, "x")), "billing", False),
    (lambda h: h.reply(429, _err("requests", "x", "rate_limit_exceeded"), retry_after="7"), "rate_limit", False),
    (lambda h: h.reply(401, _err("invalid_request_error", f"Incorrect API key provided: {FAKE_KEY}",
                                 "invalid_api_key")), "auth", False),
    (lambda h: h.reply(404, _err("invalid_request_error", "x", "model_not_found")), None, False),
    (lambda h: h.reply(503, _err("server_error", "x")), "service", True),
    (lambda h: h.reply(500, b"<html>"), "service", True),
    (lambda h: h.reply(200, b"not json"), None, True),
    (lambda h: h.reply(200, {}), None, True),
    (lambda h: h.reply(307, b"", location="http://127.0.0.1:9/"), None, True),
    (lambda h: h.connection.close(), None, True),
])
def test_rest_client_error_classes(rest, reply, reason, ambiguous):
    t = client(rest)
    n = len(rest["seen"])
    rest["script"].append(reply)
    with pytest.raises(waveg.ApiFailure) as e:
        t.create([], "b00000")
    f = e.value
    assert (waveg.classify(f.status, f.etype, f.code, f.message), f.ambiguous) == (reason, ambiguous)
    assert len(rest["seen"]) == n + 1                         # one request, no retry and no redirect
    assert FAKE_KEY not in str(f) and FAKE_KEY not in f.message
    assert f.retry_after == (7 if reason == "rate_limit" else None)


def test_a_key_in_a_server_reply_is_never_stored_or_logged(rest, live, tmp_path, capsys):
    argv, _, _, mp = live

    def transport(org, project):
        t = client(rest, org, project)
        rest["script"].append(lambda h: h.reply(401, _err("invalid_request_error", f"bad key {FAKE_KEY}",
                                                          "invalid_api_key")))
        return t
    mp.setattr(waveg, "HttpTransport", transport)
    assert waveg.main(argv + ["--yes"]) == waveg.EXIT_CHECKPOINT
    out = capsys.readouterr()
    stored = "".join(p.read_text(encoding="utf-8") for p in tmp_path.rglob("*") if p.is_file()
                     and p.name != "waveg.lock")
    assert "sk-[redacted]" in stored and FAKE_KEY not in stored + out.out + out.err


# ---- cost record, analysis, pinned files ----------------------------------------------


def test_reproduction_cost(tmp_path, srv):
    piloted(tmp_path, srv, [LUNA, SOL], output=100)
    srv.edit = lambda res: [dict(r, result={"type": "expired"}) if r["custom_id"].endswith("_0") and i == 0 else r
                            for i, r in enumerate(_usage(res, 100))]
    run(tmp_path, srv, [LUNA, SOL])
    c = waveg.reproduction_cost(tmp_path)
    parts = {(x["run"], x["part"]): x for x in c["lines"]}
    assert parts[(SOL, "pilot")]["calls"] == 48 and parts[(SOL, "benchmark")]["calls"] == N
    assert parts[(SOL, "benchmark")]["calls_without_usage"] == 3 and parts[(SOL, "benchmark retries")]["calls"] >= 1
    assert (SOL, "pilot retries") not in parts
    b = parts[(SOL, "benchmark")]
    assert b["usd_standard"] == pytest.approx((b["input_tokens"] * 2 + b["output_tokens"] * 10) / 1e6, abs=1e-4)
    assert b["usd_batch"] == pytest.approx(b["usd_standard"] / 2, abs=1e-4)
    assert c["total"]["usd_batch"] == pytest.approx(spent(tmp_path)["spent"] / 1.1, abs=1e-3)
    waveg.write_reproduction_cost(tmp_path, tmp_path)
    md = (tmp_path / "REPRODUCTION_COST.md").read_text()
    assert "prepaid API credit" in md and "| Total |" in md and c["prices"]["source"] in md


def test_analysis_on_mock_rows(tmp_path, monkeypatch, capsys):
    waveg.planned.cache_clear()
    s, w = waveg.MockTransport(), waveg.Window(waveg._now() - 1, waveg._now() + 86400)
    for pilot in (True, False):
        waveg.run_batches([TERRA, TERRA_L], root=tmp_path, transport=s, window=w, pilot=pilot, poll_s=0,
                          facts={"mock": True})
    got = rows(tmp_path, TERRA) + rows(tmp_path, TERRA_L)
    out = waveg.analyse(got, n_boot=200)
    assert out["mock"] is True and set(out["cells"]) == {f"{r}:{t}" for r in (TERRA, TERRA_L) for t in waveb.TASKS}
    for c in out["cells"].values():                           # labels depend on the prompt only
        assert c["included"] and c["jss_rep"] == 1.0 and c["ci95"][0] <= c["delta"] <= c["ci95"][1]
        assert c["items_lost"] == c["calls_truncated"] == 0 and c["n_items"] in (120, 130)
    text = json.dumps(out)
    assert "p_holm" not in text and all("D7" in x for x in out["sentences"])
    assert f"{TERRA}, reasoning effort none, provider" in text and f"{TERRA_L}, reasoning effort low, provider" in text
    with pytest.raises(ValueError):
        waveg.analyse([dict(got[0], wave="B")])

    # losses, by cause: a refused, a missing and a removed call each drop their whole item
    fact = [dict(r) for r in got if r["run"] == TERRA and r["task"] == "factuality"]
    first = {}
    for r in fact:
        first.setdefault(r["item_id"], r)
    a, b, c = list(first.values())[:3]
    a["refusal"], c["trace_produced"] = True, True
    fact.remove(b)
    cell = waveg.analyse(fact, n_boot=50)["cells"][f"{TERRA}:factuality"]
    assert (cell["items_lost"], cell["items_with_refusal"], cell["items_with_missing_call"],
            cell["items_with_removed_call"], cell["n_clusters"]) == (3, 1, 1, 1, 117)
    assert cell["share_with_thinking_block"] == pytest.approx(1 / 479)

    # unstable repeats are flagged and keep their estimate; the support floor withholds one
    noisy = [dict(r, parsed_label=waveb.UNCLEAR) if r["repeat_index"] and i % 2 else r for i, r in enumerate(fact)]
    res = waveg.analyse(noisy, n_boot=50)
    cell = res["cells"][f"{TERRA}:factuality"]
    assert cell["included"] and cell["jss_rep_below_bar"] and cell["jss_rep"] < 0.90 and "below 0.90" in res["sentences"][0]
    keep = set(list(first)[:99])
    res = waveg.analyse([r for r in got if r["run"] == TERRA and r["item_id"] in keep], n_boot=50)
    assert not res["cells"][f"{TERRA}:factuality"]["included"] and "delta" not in res["cells"][f"{TERRA}:factuality"]

    # no analysis on changed code, or while a batch is open, even after the stop instant
    with monkeypatch.context() as m:
        m.setattr(waveg, "frozen_hashes", lambda: {})
        assert waveg.main(["--analyse", "--out-dir", str(tmp_path)]) == waveg.EXIT_REFUSED
        assert "hashes differ" in capsys.readouterr().err
    monkeypatch.setattr(waveg, "_now", lambda: waveg._epoch(waveg.ROSTER["stop_instant"]) + 1)
    waveg.Ledger(tmp_path).add("intent", "x", run=TERRA, pilot=False, ids={}, worst_usd=0.0, max_tokens=1)
    assert waveg.main(["--analyse", "--out-dir", str(tmp_path)]) == waveg.EXIT_REFUSED
    assert "in flight" in capsys.readouterr().err


def test_pilot_items_and_shared_source_records():
    from src import waveb_analysis as wa
    waveg.planned.cache_clear()
    source = {i: s for g in wa.source_groups().values() for i, s in g.items()}
    of = lambda pilot, t: {source[c["item_id"].replace("dryshape_", "")] for c in waveg.planned(LUNA, pilot)  # noqa: E731
                           if c["task"] == t}
    assert of(True, "factuality") == {"validation[372]", "validation[814]"} <= of(False, "factuality")
    assert of(True, "coherence") == {"test[42]", "test[81]"} <= of(False, "coherence")
    assert of(True, "relevance") == {"query[11]", "query[20]"} <= of(False, "relevance")
    assert of(True, "preference") == {"query[28]", "query[41]"} <= of(False, "relevance")


def test_pinned_files_are_unchanged():
    from src import wavec, waver
    wavec.assert_frozen()
    waveb.assert_frozen()
    waver.assert_frozen()
    waveg.assert_frozen()



# ---- Wave G: classes, result lines, model names, failed and expired batches, queue -----


@pytest.mark.parametrize("status,etype,code,message,reason", [
    (429, None, "credit_balance_exhausted", "", "credits_exhausted"),
    (429, "insufficient_quota", "insufficient_quota", "", "credits_exhausted"),
    (400, None, "organization_spend_limit_exceeded", "", "spend_limit_own"),
    (400, None, "project_spend_limit_exceeded", "", "spend_limit_own"),
    (429, None, "api_key_spend_limit_exceeded", "", "spend_limit_own"),
    (429, None, "organization_usage_limit_exceeded", "", "spend_limit_own"),
    (402, None, None, "", "billing"), (400, "billing_error", None, "", "billing"),
    (400, None, "billing_hard_limit_reached", "", "billing"),
    (429, None, None, "", "rate_limit"), (None, None, "rate_limit_exceeded", "", "rate_limit"),
    (None, None, "slow_down", "", "rate_limit"), (None, None, "token_limit_exceeded", "", "rate_limit"),
    (400, None, None, "Enqueued token limit reached for gpt-6.2-sol", "rate_limit"),
    (401, None, None, "", "auth"), (None, None, "invalid_api_key", "", "auth"),
    (403, None, None, "", "permission"), (500, None, None, "", "service"),
    (None, "server_error", None, "", "service"),
    (404, "invalid_request_error", "model_not_found", "", None),
    (400, "invalid_request_error", None, "bad parameter", None),
])
def test_classify_table(status, etype, code, message, reason):
    assert waveg.classify(status, etype, code, message) == reason


def _line(cid="c", status=200, body=None, error=None):
    return {"custom_id": cid, "error": error,
            "response": None if status is None else {"status_code": status, "body": body or {}}}


def test_result_lines_are_normalised():
    ok = {"model": SOL}
    assert waveg.normalise(_line(body=ok))["result"] == {"type": "succeeded", "message": ok}
    err = {"code": "model_not_found", "message": "x"}
    assert waveg.normalise(_line(status=404, body={"error": err}))["result"] == {
        "type": "errored", "error": err, "status": 404}
    for code, kind in (("batch_expired", "expired"), ("batch_cancelled", "canceled")):
        assert waveg.normalise(_line(status=None, error={"code": code}))["result"] == {"type": kind}
    other = waveg.normalise(_line(status=None, error={"code": "request_timeout", "message": "x"}))["result"]
    assert other["type"] == "errored" and other["error"]["code"] == "request_timeout"


def _files(rest, b, output, error):
    rest["files"]["o"] = "\n".join(map(json.dumps, output)).encode()
    rest["files"]["e"] = "\n".join(map(json.dumps, error)).encode()
    b.update(output_file_id="o" if output else None, error_file_id="e" if error else None)


@pytest.mark.parametrize("output,error,types", [
    ([_line("a")], [], ["succeeded"]),
    ([], [_line("b", 400, {"error": {"code": "x"}})], ["errored"]),
    ([_line("a")], [_line("b", None, error={"code": "batch_expired"})], ["succeeded", "expired"]),
])
def test_output_file_and_error_file(rest, output, error, types):
    b = {"id": "batch_x", "status": "completed", "created_at": 1}
    _files(rest, b, output, error)
    rest["batches"]["batch_x"] = b
    assert [r["result"]["type"] for r in client(rest).results("batch_x")] == types


def test_content_filter_is_a_refusal_and_usage_is_stored(tmp_path, srv):
    def edit(results):
        results[0]["result"]["message"]["choices"][0].update(finish_reason="content_filter")
        results[0]["result"]["message"]["usage"].update(prompt_tokens_details={"cached_tokens": 11})
        return results
    srv.edit = edit
    run(tmp_path, srv, pilot=True)
    ref = [r for r in rows(tmp_path, pilot=True) if r["refusal"]]
    assert len(ref) == 2 and all(r["parsed_label"] is None and r["provider_finish_reason"] == "content_filter"
                                 for r in ref)
    r = ref[0]
    assert (r["usage"]["cached_tokens"], r["usage"]["reasoning_tokens"], r["provider"]) == (11, 0, "OpenAI")
    assert r["usage"]["input_tokens"] == r["usage"]["prompt_tokens"] == r["input_tokens"]
    assert r["system_fingerprint"] == "fp_mock" and r["response_id"].startswith("chatcmpl-wg_")
    assert r["reasoning_effort"] == "low" and "thinking_param" not in r


@pytest.mark.parametrize("echoed,ok", [("gpt-6-luna", True), ("gpt-6-luna-2026-11-02", True),
                                       ("gpt-6-luna-mini", False), ("gpt-5.4", False), (None, False),
                                       ("gpt-6-luna-2026-11-02-mini", False)])
def test_snapshot_rule(tmp_path, srv, echoed, ok):
    def edit(results):
        for r in results:
            r["result"]["message"]["model"] = echoed
        return results
    srv.edit = edit
    if ok:
        run(tmp_path, srv, [LUNA], pilot=True)
        assert {r["model_echoed"] for r in rows(tmp_path, LUNA, True)} == {echoed}
        assert waveg.pilot_verdict(LUNA, tmp_path)["admitted"]
    else:
        with pytest.raises(waveg.Failed, match="answered with model"):
            run(tmp_path, srv, [LUNA], pilot=True)


def _failed(*codes):
    def change(b):
        b.update(status="failed", failed_at=b.pop("completed_at"), output_file_id=None,
                 errors={"data": [{"code": c, "message": "m"} for c in codes]},
                 request_counts={"total": 0, "completed": 0, "failed": 0})
        return b
    return change


def _sol_fails(rest, *codes):
    change = _failed(*codes)
    rest["batch"] = lambda b: change(b) if json.loads(
        rest["files"][b["request"]["input_file_id"]].decode().split("\n")[0])["body"]["model"] == SOL else b


@pytest.mark.parametrize("codes", [("invalid_json_line",), ("model_not_found",),
                                   ("token_limit_exceeded", "invalid_request")])
def test_a_refused_batch_holds_its_run_and_the_others_continue(rest, tmp_path, clock, codes):
    t = client(rest)
    _sol_fails(rest, *codes)
    args = dict(root=tmp_path, transport=t, window=window(), pilot=True, sleep=clock.sleep)
    if "token_limit_exceeded" in codes:                       # the classed code still holds the wave
        with pytest.raises(waveg.Checkpoint):
            waveg.run_batches([SOL, ASTRA], **args)
        clock.t += waveg.HOLD_S
    out = waveg.run_batches([SOL, ASTRA], **args)
    led = waveg.Ledger(tmp_path)
    assert out["rejected"] == [SOL] and out["runs"][ASTRA]["done"] == waveg.PILOT_CALLS and led.rejected(SOL)
    events = [e["event"] for e in waveg._load(led.path) if e["event"] in ("note", "void")]
    assert events[0] == "note" and "void" in events and rows(tmp_path, pilot=True) == []


@pytest.mark.parametrize("codes,reason", [(("insufficient_quota",), "credits_exhausted"),
                                          (("token_limit_exceeded",), "rate_limit"), ((), None)])
def test_a_batch_that_fails_validation_for_a_classed_reason(rest, tmp_path, clock, codes, reason):
    rest["batch"] = _failed(*codes)
    with pytest.raises(waveg.Checkpoint if reason else waveg.Failed) as e:
        waveg.run_batches([SOL], root=tmp_path, transport=client(rest), window=window(), pilot=True, sleep=clock.sleep)
    assert e.value.reason == reason if reason else "refused the whole submission" in str(e.value)
    led = waveg.Ledger(tmp_path)
    assert not led.rejected(SOL) and "collected" not in [c["state"] for c in led.chunks().values()]


def test_a_lost_reply_of_a_batch_that_failed_validation_is_adopted_by_metadata(tmp_path, srv):
    piloted(tmp_path, srv)
    srv.crash_after_accept = True
    with pytest.raises(Crash):
        run(tmp_path, srv)
    b = list(srv.batches.values())[-1]
    b.update(state="failed", total=0, results=[], errors=[{"code": "token_limit_exceeded", "message": "m"}])
    with pytest.raises(waveg.Checkpoint) as e:
        run(tmp_path, srv)
    assert e.value.reason == "rate_limit" and waveg.Ledger(tmp_path).open_chunks() == {}


@pytest.mark.parametrize("listed", [True, False])
def test_an_expired_batch_keeps_its_completed_lines(rest, tmp_path, clock, listed):
    def expire(b):
        lines = rest["files"][b["output_file_id"]].decode().split("\n")
        rest["files"][b["output_file_id"]] = "\n".join(lines[:10]).encode()
        rest["files"]["e"] = "\n".join(json.dumps(_line(json.loads(x)["custom_id"], None, error={
            "code": "batch_expired", "message": "m"})) for x in lines[10:]).encode()
        b.update(status="expired", expired_at=b.pop("completed_at"), error_file_id="e" if listed else None)
        b["request_counts"].update(completed=10, failed=0)
        rest["batch"] = None
        return b
    t = client(rest)
    rest["batch"] = expire
    out = waveg.run_batches([SOL], root=tmp_path, transport=t, window=window(), pilot=True, sleep=clock.sleep)
    got = rows(tmp_path, pilot=True)
    assert out["runs"][SOL]["done"] == 48
    lost = [r for r in got if r["error"] is not None]
    assert len(lost) == CHUNK - 10 and {r["error_reason"] for r in lost} == {"expired"}
    assert {r["cost_usd"] for r in lost} == {0.0} and len(got) == 48 + len(lost)
    assert spent(tmp_path)["spent"] == pytest.approx(1.1 * sum(r["cost_usd"] for r in got))


def test_worst_case_covers_every_mock_response(tmp_path, srv):
    for r in ALL:
        for c in waveg.planned(r, True):
            usage = srv.answer({"custom_id": "x", "body": waveg.request_params(
                waveg.run_spec(r), c["prompt"], 1024)})["result"]["message"]["usage"]
            assert waveg.actual_usd(r, usage, c["prompt"], 1024) <= waveg.worst_usd(r, c["prompt"], 1024)
    full = {"prompt_tokens": waveg.input_bound("abc"), "completion_tokens": 100}
    assert waveg.actual_usd(SOL, full, "abc", 100) * 1.1 == pytest.approx(waveg.worst_usd(SOL, "abc", 100))


def _block_tokens(r, i):
    return waveg.estimated_tokens(list(waveg.planned(r)[i * CHUNK:(i + 1) * CHUNK]))


def test_chunks_in_flight_stay_within_the_queue_limit_of_the_model(tmp_path, clock, monkeypatch):
    s = Server(clock, latency=600)
    piloted(tmp_path, s, [SOL, ASTRA])
    one = max(_block_tokens(SOL, i) for i in range(3))
    for m in (SOL, ASTRA):
        monkeypatch.setitem(waveg.ROSTER["queue_limits"]["queue_limit_tokens"], m, int(one / 0.8) + 2)
    seen, real = [], waveg.Ledger.add

    def add(self, event, cid, **kw):
        real(self, event, cid, **kw)
        seen.append(sum(c["est_tokens"] for c in self.open_chunks().values()))
    monkeypatch.setattr(waveg.Ledger, "add", add)
    t = clock.t
    out = run(tmp_path, s, [SOL])
    assert out["runs"][SOL]["done"] == N and s.max_open < 3 and clock.t - t >= 2 * 600      # no checkpoint, it waits
    assert 0 < max(seen) <= one + 1
    est = [c["est_tokens"] for c in waveg.Ledger(tmp_path).chunks().values() if not c["pilot"]]
    assert est == [_block_tokens(SOL, i) for i in range(3)]


def test_queue_limit_is_per_model_and_cuts_a_chunk(tmp_path, clock, monkeypatch):
    s = Server(clock, latency=600)
    piloted(tmp_path, s, [SOL, ASTRA])
    s.max_open = 0
    led = waveg.Ledger(tmp_path)
    calls = list(waveg.planned(SOL)[:48])
    cap = waveg.estimated_tokens(calls[:30])
    monkeypatch.setitem(waveg.ROSTER["queue_limits"]["queue_limit_tokens"], SOL, int(cap / 0.8) + 2)
    assert len(waveg.queue_room(SOL, calls, led)) == 30
    led.add("intent", "x", run=SOL_M, pilot=False, ids={}, worst_usd=0.0, max_tokens=1,
            est_tokens=cap - waveg.estimated_tokens(calls[:23]))             # 23 calls fit: less than a block
    assert waveg.queue_room(SOL, calls, led) == []
    assert len(waveg.queue_room(ASTRA, list(waveg.planned(ASTRA)[:48]), led)) == 48


# ---- overtaking and the residency multiplier in committed spend -------------------------


def _queue(monkeypatch, model, tokens):
    monkeypatch.setitem(waveg.ROSTER["queue_limits"]["queue_limit_tokens"], model, int(tokens / 0.8) + 2)


def _bench(root):
    return [(c["run"], c["state"]) for c in waveg.Ledger(root).chunks().values() if not c["pilot"]]


def _fill(root, s, runs):
    waveg.Ledger(root).register(window())
    waveg.fill(runs, False, root, waveg.Ledger(root), s, window(), {"mock": True})
    return [r for r, _ in _bench(root)]


def test_a_queue_blocked_main_run_lets_another_model_proceed_but_no_secondary(tmp_path, clock, monkeypatch):
    s = Server(clock, latency=600)
    piloted(tmp_path, s, ALL)
    _queue(monkeypatch, SOL, max(_block_tokens(SOL, i) for i in range(3)))
    got = _fill(tmp_path, s, [SOL, ASTRA, TERRA_L, SOL_M])
    assert got == [SOL] + [ASTRA] * 3                      # ASTRA overtakes; the secondaries do not
    notes = waveg.Ledger(tmp_path).notes(ASTRA)
    assert [(n["kind"], n["why"]) for n in notes] == [
        ("overtake", f"chunk {cid} submits ahead of {SOL}, whose batch queue is full")
        for cid, c in waveg.Ledger(tmp_path).chunks().items() if c["run"] == ASTRA and not c["pilot"]]
    assert len(notes) == 3
    out = run(tmp_path, s, [SOL, ASTRA, TERRA_L, SOL_M])
    assert all(v["done"] == N for v in out["runs"].values())
    order = [r for r, _ in _bench(tmp_path)]
    last_main = max(i for i, r in enumerate(order) if r in (SOL, ASTRA))
    assert last_main < order.index(TERRA_L) and order.index(TERRA_L) < order.index(SOL_M)
    assert len(s.paid_keys) == len(set(s.paid_keys))


def test_a_run_of_the_same_model_never_overtakes(tmp_path, clock, monkeypatch):
    s = Server(clock, latency=600)
    piloted(tmp_path, s, [SOL, ASTRA])
    _queue(monkeypatch, SOL, max(_block_tokens(SOL, i) for i in range(3)))
    monkeypatch.setitem(waveg.ROSTER["runs"][ASTRA], "model", SOL)     # a second main run of the same model
    monkeypatch.setitem(waveg.ROSTER["runs"][ASTRA], "think_label", "medium")
    monkeypatch.setattr(waveg, "pilot_verdict", lambda r, root: {"admitted": True, "output_max": 5,
                                                                  "output_mean": 5, "input_per_byte": 0.3})
    assert _fill(tmp_path, s, [SOL, ASTRA]) == [SOL]


def test_a_main_run_that_can_still_start_holds_back_the_secondaries(tmp_path, clock, monkeypatch):
    s = Server(clock, latency=600)
    piloted(tmp_path, s, [SOL, ASTRA, TERRA_L], output=1000)
    real = waveg.may_start
    monkeypatch.setattr(waveg, "may_start", lambda run, *a: "cost: no" if run == ASTRA else real(run, *a))
    assert set(_fill(tmp_path, s, [SOL, ASTRA, TERRA_L])) == {SOL}      # SOL in flight: ASTRA may still fit
    clock.t += 600
    run(tmp_path, s, [SOL])
    assert TERRA_L in _fill(tmp_path, s, [SOL, ASTRA, TERRA_L])         # nothing in flight: ASTRA never fits


def test_committed_spend_counts_collected_chunks_with_the_residency_multiplier(tmp_path, srv):
    piloted(tmp_path, srv)
    got = rows(tmp_path, pilot=True)
    usd = sum(r["cost_usd"] for r in got)
    assert usd == pytest.approx(sum(waveg._usd(SOL, r["input_tokens"], r["output_tokens"]) for r in got))
    assert spent(tmp_path)["spent"] == spent(tmp_path)["total"] == pytest.approx(1.1 * usd)
    assert waveg.reproduction_cost(tmp_path)["total"]["usd_batch"] == pytest.approx(usd, abs=1e-4)


def test_an_overtaking_run_leaves_the_budget_that_the_blocked_run_still_needs(tmp_path, clock, monkeypatch):
    s = Server(clock, latency=600)
    piloted(tmp_path, s, [SOL, ASTRA])
    _queue(monkeypatch, SOL, max(_block_tokens(SOL, i) for i in range(3)))
    led = waveg.Ledger(tmp_path)
    rest = [c["prompt"] for c in waveg.planned(SOL)[CHUNK:]]          # not submitted while the queue is full
    need = 1.1 * waveg.projected_usd(SOL, rest, tmp_path)
    block = chunk_worst(0, ASTRA)
    w = window(cap=spent(tmp_path)["total"] + chunk_worst(0, SOL) + block + 0.5 * need)
    led.register(w)
    waveg.fill([SOL, ASTRA], False, tmp_path, led, s, w, {"mock": True})
    assert [r for r, _ in _bench(tmp_path)] == [SOL]
    todo = waveg.progress(ASTRA, tmp_path)["todo"]
    assert len(waveg.room(ASTRA, todo[:CHUNK], 2048, led, w)) == CHUNK           # it fits without the reserve
    assert waveg.room(ASTRA, todo[:CHUNK], 2048, led, w, need) == []
    assert waveg.reserved_for([SOL], [SOL], tmp_path, led) == pytest.approx(need)
    roomy = window(cap=spent(tmp_path)["total"] + block + 1.5 * need)
    waveg.fill([SOL, ASTRA], False, tmp_path, led, s, roomy, {"mock": True})
    assert ASTRA in [r for r, _ in _bench(tmp_path)]                             # with room for both it overtakes


# ---- headroom, line errors, holds, lost batches, model names -----------------------------


@pytest.mark.parametrize("left,cap", [(65.68, 62.0), (200, 62.0), (40.0, 36.32), (3.69, 0.01)])
def test_the_effective_cap_is_fixed_at_the_first_live_command(live, srv, tmp_path, left, cap):
    argv, gate, save, mp = live
    seen = []
    mp.setattr(waveg, "HttpTransport", lambda org, project: srv)
    mp.setattr(waveg, "run_batches", lambda runs, *, window, **kw: seen.append(window.cap) or {})
    mp.setattr(waveg, "pilot_verdict", lambda r, root: None)
    save(dict(gate, credit_remaining_usd=left))
    assert waveg.main(argv + ["--yes"]) == 0
    for later in (500, 1):                                    # never raised, and not changed
        save(dict(gate, credit_remaining_usd=later))
        assert waveg.main(argv + ["--yes"]) == 0
    assert seen == [pytest.approx(cap)] * 3 and waveg.Ledger(tmp_path).cap() == pytest.approx(cap)


def test_no_cap_is_stored_when_the_credit_leaves_none(live, srv, tmp_path, capsys):
    argv, gate, save, mp = live
    mp.setattr(waveg, "HttpTransport", lambda org, project: srv)
    save(dict(gate, credit_remaining_usd=3.0))
    assert waveg.main(argv + ["--yes"]) == waveg.EXIT_REFUSED and "no cap" in capsys.readouterr().err
    assert waveg.Ledger(tmp_path).cap() is None and srv.created == []


@pytest.mark.parametrize("status,code,outcome", [
    (None, "request_timeout", "service"), (None, None, "service"), (None, "rate_limit_exceeded", "rate_limit"),
    (None, "model_not_found", "service"), (409, None, "service"),
    (400, "bad_param", "rejected"), (404, "model_not_found", "rejected"), (422, None, "rejected")])
def test_only_a_bad_request_reply_holds_the_run(tmp_path, srv, status, code, outcome):
    piloted(tmp_path, srv)

    def edit(results):
        err = waveg.normalise(_line(status=status, body={"error": {"code": code, "message": "m"}},
                                    error=None if status else {"code": code, "message": "m"}))["result"]
        return [dict(results[0], result=err)] + results[1:]
    srv.edit = edit
    if outcome == "rejected":
        run(tmp_path, srv)
        assert waveg.Ledger(tmp_path).rejected(SOL)
    else:
        with pytest.raises(waveg.Checkpoint) as e:
            run(tmp_path, srv)
        assert e.value.reason == outcome and not waveg.Ledger(tmp_path).rejected(SOL)
        srv.edit = None
        srv.clock.t += waveg.HOLD_S
        assert run(tmp_path, srv)["runs"][SOL]["done"] == N


def test_a_flagged_prompt_is_a_refusal_of_that_call(tmp_path, srv):
    piloted(tmp_path, srv)

    def edit(results):
        err = waveg.normalise(_line(status=400, body={"error": {"type": "invalid_request_error",
                                                                "code": "invalid_prompt", "message": "flagged"}}))
        return [dict(results[0], result=err["result"])] + results[1:]
    srv.edit = edit
    out = run(tmp_path, srv)
    ref = [r for r in rows(tmp_path) if r["refusal"]]
    assert out["runs"][SOL]["done"] == N and not waveg.Ledger(tmp_path).rejected(SOL)
    assert len(ref) == len(srv.created) == 3 and len(srv.paid_keys) == N          # never issued again
    assert all((r["refusal_code"], r["parsed_label"], r["error"], r["cost_usd"]) == ("invalid_prompt", None, None, 0)
               for r in ref)


def test_the_most_severe_stop_of_a_pass_is_kept_and_stored(tmp_path, clock):
    order = [("insufficient_quota", "insufficient_quota"), ("server_error", None), ("x", "rate_limit_exceeded")]
    s = Server(clock, latency=600)
    piloted(tmp_path, s)
    s.edit = lambda res: errored(*[order[len(s.created) - 1][0], "m", order[len(s.created) - 1][1]])(res)
    with pytest.raises(waveg.Checkpoint) as e:
        run(tmp_path, s)
    assert e.value.reason == "credits_exhausted"
    assert set(waveg.Ledger(tmp_path).holds()) == {"credits_exhausted", "service", "rate_limit"}   # all stored


def test_worse_ranks_the_stops():
    order = [waveg.Checkpoint(r) for r in ("spend_cap", "service", "rate_limit", "auth", "credits_exhausted")]
    order.append(waveg.Failed("x"))
    for a, b in zip(order, order[1:]):
        assert waveg.worse(a, b) is b and waveg.worse(b, a) is b
    assert waveg.worse(None, order[0]) is order[0] and waveg.worse(order[0], None) is order[0]


@pytest.mark.parametrize("err", [
    waveg.ApiFailure(402, None, "payment problem"), waveg.ApiFailure(403, "billing_not_active", "x"),
    waveg.ApiFailure(400, None, "limit", code="project_spend_limit_exceeded"),
    waveg.ApiFailure(429, None, "limit", code="organization_usage_limit_exceeded")])
def test_billing_and_own_limits_need_a_person(tmp_path, srv, err, monkeypatch):
    piloted(tmp_path, srv)
    srv.fail_create = err
    with pytest.raises(waveg.Failed, match="needs the owner") as e:
        run(tmp_path, srv)
    reason = e.value.reason
    srv.fail_create, srv.clock.t = None, srv.clock.t + 5 * 86400
    with pytest.raises(waveg.Refused, match="owner clears it"):
        run(tmp_path, srv)
    argv = ["--clear-hold", reason, "--out-dir", str(tmp_path)]
    assert waveg.main(argv) == waveg.EXIT_REFUSED and waveg.main(argv + ["--yes"]) == 0
    assert waveg.main(argv + ["--yes"]) == waveg.EXIT_REFUSED                    # nothing left to clear
    assert run(tmp_path, srv)["runs"][SOL]["done"] == N


def test_a_billing_error_on_a_line_fails_after_recording(tmp_path, srv):
    piloted(tmp_path, srv)
    srv.edit = lambda res: errored("billing_error", "x")(res[:5]) + res[5:]
    with pytest.raises(waveg.Failed, match="billing"):
        run(tmp_path, srv)
    assert len(rows(tmp_path)) == CHUNK and waveg.Ledger(tmp_path).holds() == {"billing": None}


def test_a_later_checkpoint_erases_no_hold_and_no_failure(live, srv, tmp_path):
    argv, _, _, mp = live
    mp.setattr(waveg, "HttpTransport", lambda org, project: srv)
    waveg.write_state(tmp_path, "failed", detail="x")
    waveg.Ledger(tmp_path).hold("auth", srv.clock.t + 900)
    mp.setattr(waveb, "public_tag_commit", lambda tag: None)
    assert waveg.main(argv + ["--yes"]) == waveg.EXIT_CHECKPOINT
    assert json.loads(waveg.state_path(tmp_path).read_text())["status"] == "failed"
    assert set(waveg.Ledger(tmp_path).holds()) == {"auth"}


def test_a_cancelled_batch_fails_even_when_every_line_succeeded(tmp_path, clock):
    s = Server(clock, latency=600)
    piloted(tmp_path, s)
    s.edit = lambda res: [s.batches[list(s.batches)[-1]].update(state="cancelled") or r for r in res]
    with pytest.raises(waveg.Failed, match="canceled"):
        run(tmp_path, s)
    done = [r for r in rows(tmp_path) if r["error"] is None]
    assert len(done) == CHUNK and spent(tmp_path)["spent"] > 0                    # the billed lines are recorded


def _lose(tmp_path, srv):
    """The create request is accepted but its batch is not listed until later."""
    real, hidden = srv.list_since, {}
    srv.accept_then_fail = waveg.ApiFailure(None, "connection", "timed out", ambiguous=True)
    with pytest.raises(waveg.Checkpoint):
        run(tmp_path, srv)
    bid = list(srv.batches)[-1]
    hidden[bid] = srv.batches.pop(bid)
    hidden[bid]["id"] = "late"
    srv.clock.t += waveg.RECONCILE_WAIT_S + 1
    return hidden[bid]


def test_a_voided_intent_keeps_its_reserve_and_is_collected_if_it_appears(tmp_path, srv):
    assert waveg.RECONCILE_WAIT_S == 3600
    piloted(tmp_path, srv)
    before = spent(tmp_path)["total"]
    late = _lose(tmp_path, srv)
    run(tmp_path, srv)                                       # voided, and the calls are offered again
    led = waveg.Ledger(tmp_path)
    (cid, c), = led.lost().items()
    assert waveg.finished(SOL, tmp_path) and spent(tmp_path)["reserved"] == pytest.approx(c["worst_usd"])
    usd = spent(tmp_path)["spent"]
    srv.batches["late"] = late
    run(tmp_path, srv)
    assert led.lost() == {} and led.chunks()[cid]["state"] == "collected" and spent(tmp_path)["reserved"] == 0
    assert spent(tmp_path)["spent"] == pytest.approx(usd + 1.1 * led.chunks()[cid]["actual_usd"]) and usd > before
    assert len(rows(tmp_path)) == N + CHUNK
    assert spent(tmp_path)["spent"] == pytest.approx(1.1 * sum(r["cost_usd"] for p in (False, True)
                                                               for r in rows(tmp_path, pilot=p)))


def test_the_reserve_of_a_lost_batch_keeps_spend_under_the_cap(tmp_path, srv):
    piloted(tmp_path, srv)
    w = window(cap=spent(tmp_path)["total"] + 1.2 * chunk_worst())
    _lose(tmp_path, srv)
    with pytest.raises(waveg.Checkpoint) as e:
        run(tmp_path, srv, w=w)
    assert e.value.reason == "spend_cap" and srv.created and len(srv.created) == 1
    assert spent(tmp_path)["total"] <= w.cap


def test_a_failed_upload_keeps_no_reserve(rest, tmp_path, clock):
    t = client(rest)
    before = len(rest["seen"])
    rest["script"].append(lambda h: h.reply(503, _err("server_error", "x")))
    with pytest.raises(waveg.Checkpoint) as e:
        waveg.run_batches([SOL], root=tmp_path, transport=t, window=window(), pilot=True, sleep=clock.sleep)
    led = waveg.Ledger(tmp_path)
    assert e.value.reason == "service" and led.lost() == {} and spent(tmp_path)["total"] == 0
    assert len(rest["seen"]) == before + 1 and set(led.holds()) == {"service"}


def test_not_admitted_sentence_speaks_of_reasoning_tokens(tmp_path, srv):
    def leak(results):
        results[0]["result"]["message"]["usage"]["completion_tokens_details"] = {"reasoning_tokens": 7}
        return results
    srv.edit = leak
    run(tmp_path, srv, [TERRA], pilot=True)
    text = waveg.run_status(tmp_path)[TERRA]["sentence"]
    assert "reasoning tokens" in text and "thinking" not in text


@pytest.mark.parametrize("model,echoed,ok", [
    (LUNA, "gpt-6-luna-20261102", True), (LUNA, "gpt-6-luna-2026-11-02", True),
    (TERRA, "gpt-6.1-terra-healthcare", False), (TERRA, "gpt-6x1-terra", False)])
def test_snapshot_names(tmp_path, srv, model, echoed, ok):
    def edit(results):
        for r in results:
            r["result"]["message"]["model"] = echoed
        return results
    srv.edit = edit
    if ok:
        run(tmp_path, srv, [model], pilot=True)
        assert waveg.pilot_verdict(model, tmp_path)["admitted"]
    else:
        with pytest.raises(waveg.Failed, match="answered with model"):
            run(tmp_path, srv, [model], pilot=True)


def test_the_window_is_pinned_in_the_roster():
    r = json.loads(waveg.ROSTER_PATH.read_text(encoding="utf-8"))
    assert (r["window_start"], r["window_expires"]) == ("2026-12-28T23:00:00-05:00", "2027-01-20T00:00:00-05:00")


# ---- review round 2 ----------------------------------------------------------------------


def test_a_403_on_a_line_holds_the_run_and_on_a_read_the_wave(tmp_path, srv):
    piloted(tmp_path, srv)
    srv.edit = lambda res: errored("invalid_request_error", "no access", status=403)(res[:1]) + res[1:]
    run(tmp_path, srv)
    assert waveg.Ledger(tmp_path).rejected(SOL) and waveg.Ledger(tmp_path).holds() == {}
    srv = Server(srv.clock)                                  # the other ledger has its own provider
    piloted(tmp_path / "b", srv)
    srv.results = lambda bid: (_ for _ in ()).throw(waveg.ApiFailure(403, None, "no access"))
    with pytest.raises(waveg.Checkpoint) as e:
        run(tmp_path / "b", srv)
    assert e.value.reason == "permission" and not waveg.Ledger(tmp_path / "b").rejected(SOL)


def test_live_commands_write_to_the_results_directory_only(live, tmp_path, capsys):
    argv = list(live[0])
    argv[argv.index("--out-dir") + 1] = str(tmp_path / "elsewhere")
    assert waveg.main(argv + ["--yes"]) == waveg.EXIT_REFUSED and "writes to" in capsys.readouterr().err
    assert not (tmp_path / "elsewhere").exists()


@pytest.mark.parametrize("state", ["expired", "cancelled"])
def test_lines_missing_below_the_counts_are_read_again(tmp_path, clock, state):
    s = Server(clock, latency=600)
    piloted(tmp_path, s)
    real, reads = s.results, []
    s.edit = lambda res: s.batches[list(s.batches)[-1]].update(state=state, completed=CHUNK - 4, failed=0) or res

    def results(bid):
        reads.append(bid)
        full = real(bid)
        return full[:CHUNK - 9] if reads.count(bid) < 3 else full[:CHUNK - 4]    # the file catches up
    s.results = results
    if state == "cancelled":
        with pytest.raises(waveg.Failed, match="canceled"):
            run(tmp_path, s)
    else:                                        # the four that did not run are issued again
        assert run(tmp_path, s)["runs"][SOL]["done"] == N
    assert waveg.Ledger(tmp_path).holds() == {}
    first = [r for r in rows(tmp_path) if r["chunk_id"] == rows(tmp_path)[0]["chunk_id"]]
    assert reads.count(reads[0]) == 3 and sum(r["error"] is None for r in first) == CHUNK - 4
    assert [r["error_reason"] for r in first if r["error"]] == [state.replace("cancelled", "canceled")] * 4


def test_the_cost_check_applies_the_residency_multiplier(tmp_path, clock):
    s = Server(clock)

    real = s.answer

    def answer(req):                         # list price just below the worst case, above it with 1.1
        r = real(req)
        bound = waveg.input_bound(req["body"]["messages"][-1]["content"])
        r["result"]["message"]["usage"].update(prompt_tokens=bound, completion_tokens=4096 + 50)
        return r
    s.answer = answer
    with pytest.raises(waveg.Failed, match="bound is wrong"):
        run(tmp_path, s, pilot=True)
    c = next(c for c in waveg.Ledger(tmp_path).chunks().values() if c["state"] == "collected")
    assert c["actual_usd"] < c["worst_usd"] < 1.1 * c["actual_usd"]


def test_a_missing_usage_does_not_break_the_cost_check(tmp_path, srv):
    srv.edit = lambda res: [r["result"]["message"].pop("usage") and r for r in res]
    run(tmp_path, srv, pilot=True)
    c = list(waveg.Ledger(tmp_path).chunks().values())[0]
    assert 1.1 * c["actual_usd"] == pytest.approx(c["worst_usd"])


def _check(tmp_path, clock, **kw):
    usd, ended, _ = waveg.pilot_costs(waveg.Ledger(tmp_path))
    clock.t = max(clock.t, ended + waveg.CHECK_AFTER_S)     # the comparison is made a day later
    return dict({"result": "passed", "openai_usd": usd, "runner_usd": usd,
                 "date": waveg._iso(ended + waveg.CHECK_AFTER_S)}, **kw), usd, ended


@pytest.mark.parametrize("stage", ["--all", "--bench"])
def test_the_benchmark_waits_for_the_pilot_cost_check(live, srv, tmp_path, stage, clock):
    argv, gate, save, mp = live
    mp.setattr(waveg, "HttpTransport", lambda org, project: srv)
    waveg.ROSTER["window_expires"] = waveg._iso(T0 + 10 * 86400)
    argv = argv[:-2]
    save(dict(gate, pilot_cost_check=None))
    assert waveg.main(["--all", *argv[1:], "--yes"]) == 0 and len(srv.paid_keys) == waveg.PILOT_CALLS
    ok, usd, ended = _check(tmp_path, clock)
    assert usd > 0
    bad = [None, "passed", dict(ok, result="failed"), dict(ok, date=waveg._iso(ended + 86399)),
           dict(ok, date="2027-01-01"), dict(ok, date=None), dict(ok, runner_usd=usd + 0.02),
           dict(ok, openai_usd=1.06 * usd), dict(ok, openai_usd=None), dict(ok, runner_usd=True)]
    for value in bad:
        save(dict(gate, pilot_cost_check=value))
        assert waveg.main([stage, *argv[1:], "--yes"]) == 0 and len(srv.paid_keys) == waveg.PILOT_CALLS, value
        state = json.loads(waveg.state_path(tmp_path).read_text())
        assert state["status"] == "awaiting_owner" and f"{usd:.4f}" in state["detail"]
    save(dict(gate, pilot_cost_check=dict(ok, openai_usd=1.05 * usd, runner_usd=usd + 0.009)))
    assert waveg.main([stage, *argv[1:], "--yes"]) == 0 and len(srv.paid_keys) == waveg.PILOT_CALLS + N
    assert json.loads(waveg.state_path(tmp_path).read_text())["status"] == "finished"
    events = [e for e in waveg._load(waveg.Ledger(tmp_path).path) if e["event"] == "pilot_cost_check"]
    assert len(events) == 1 and events[0]["result"] == "passed"
    assert waveg.main([stage, *argv[1:], "--yes"]) == 0
    assert len([e for e in waveg._load(waveg.Ledger(tmp_path).path) if e["event"] == "pilot_cost_check"]) == 1


def _duplicate(root, r, pilot, label):
    """A second answer for every call, with another label, as a batch that appeared late would give."""
    path = waveg.row_path(root, r, pilot)
    waveg._append([dict(x, parsed_label=label, parsed_label_answerline=label, batch_id="late",
                        chunk_id="late") for x in waveg._load(path)], path)


def test_duplicate_answers_are_costed_apart_and_the_first_one_counts(tmp_path, srv):
    piloted(tmp_path, srv, [TERRA])
    run(tmp_path, srv, [TERRA])
    before = waveg.pilot_verdict(TERRA, tmp_path)
    first = rows(tmp_path, TERRA)
    want = waveg.analyse(first, n_boot=20)
    for pilot in (True, False):
        _duplicate(tmp_path, TERRA, pilot, waveb.UNCLEAR)
    after = waveg.pilot_verdict(TERRA, tmp_path)
    assert after == before and after["usable"] == waveg.PILOT_CALLS
    assert waveg.analyse(rows(tmp_path, TERRA), n_boot=20)["cells"] == want["cells"]
    parts = {x["part"]: x["calls"] for x in waveg.reproduction_cost(tmp_path)["lines"]}
    assert parts == {"pilot": waveg.PILOT_CALLS, "benchmark": N, "duplicate answers": waveg.PILOT_CALLS + N}


# ---- review round 3 ----------------------------------------------------------------------


def test_a_benchmark_without_a_pilot_is_refused(live, capsys):
    argv, gate, save, _ = live
    save(dict(gate, benchmarks=dict(gate["benchmarks"], **{TERRA: "approve"})))
    assert waveg.main(argv + ["--yes"]) == waveg.EXIT_REFUSED and "whose pilot it declines" in capsys.readouterr().err


@pytest.mark.parametrize("err,reason,wait", [
    (waveg.ApiFailure(503, None, "x", ambiguous=True), "service", waveg.HOLD_S),
    (waveg.ApiFailure(429, "rate_limit_error", "x", retry_after=2000.0), "rate_limit", 2000)])
def test_a_failed_read_holds_submissions_until_it_passes(tmp_path, clock, err, reason, wait, monkeypatch):
    s = Server(clock, latency=600)
    piloted(tmp_path, s)
    monkeypatch.setitem(waveg.ROSTER["queue_limits"]["queue_limit_tokens"], SOL,
                        int(max(_block_tokens(SOL, i) for i in range(3)) / 0.8) + 2)
    real, failed, sent = s.list_since, [], []

    def list_since(t):
        if not failed and not _guarding():
            failed.append(clock.t)
            raise err
        return real(t)
    create = s.create
    s.create = lambda *a: sent.append(clock.t) or create(*a)
    s.list_since = list_since
    s.latency = 5000                                    # batches are in flight while the hold lasts
    assert run(tmp_path, s)["runs"][SOL]["done"] == N
    held = [e for e in waveg._load(waveg.Ledger(tmp_path).path) if e["event"] == "hold"]
    assert [e["reason"] for e in held] == [reason] and held[0]["until"] == failed[0] + wait
    assert all(t <= failed[0] or t >= held[0]["until"] for t in sent) and len(s.paid_keys) == N


def test_a_read_hold_with_nothing_in_flight_is_a_checkpoint(tmp_path, srv):
    piloted(tmp_path, srv)
    srv.fail_reads = 1
    srv.edit = errored("server_error", "x")
    with pytest.raises(waveg.Checkpoint):
        run(tmp_path, srv)
    assert waveg.Ledger(tmp_path).holds()["service"] > srv.clock.t


def test_an_error_reply_of_another_organization_fails(rest):
    t = client(rest)
    for bad in ({"openai_organization": "other"}, {"openai_project": "p2"}):
        rest["script"].append(lambda h, bad=bad: h.reply(429, _err("requests", "x"), **bad))
        with pytest.raises(waveg.Failed, match="changed"):
            t.list_since(0)
        rest["script"].append(lambda h, bad=bad: h.reply(401, _err("x", "x"), **bad))
        with pytest.raises(waveg.Failed, match="changed"):
            client(rest)
    rest["script"].append(lambda h: h.reply(429, _err("requests", "x"), openai_organization=None,
                                            openai_project=None))
    with pytest.raises(waveg.ApiFailure):
        t.list_since(0)


def test_a_lost_chunk_counts_in_the_queue_and_blocks_analysis(tmp_path, srv, monkeypatch, capsys):
    piloted(tmp_path, srv)
    _queue(monkeypatch, SOL, max(_block_tokens(SOL, i) for i in range(3)))
    _lose(tmp_path, srv)
    with pytest.raises(waveg.Checkpoint) as e:                     # voided; the queue may still be full
        run(tmp_path, srv)
    assert e.value.reason == "lost_in_queue" and len(srv.created) == 1
    led = waveg.Ledger(tmp_path)
    assert waveg.queue_room(SOL, list(waveg.planned(SOL)[CHUNK:2 * CHUNK]), led) == []
    monkeypatch.setattr(waveg, "assert_frozen", lambda: None)
    srv.clock.t = waveg._epoch(waveg.ROSTER["stop_instant"]) + 30 * 3600 - 1
    assert waveg.main(["--analyse", "--out-dir", str(tmp_path)]) == waveg.EXIT_REFUSED
    assert "in flight" in capsys.readouterr().err
    srv.clock.t += 1
    assert led.pending_lost() == {} and led.lost()
    assert waveg.main(["--analyse", "--out-dir", str(tmp_path)]) == 0


def test_the_reserve_binds_every_later_main_run_once_one_is_held_by_cost(tmp_path, clock, monkeypatch):
    s = Server(clock, latency=600)
    piloted(tmp_path, s, [SOL, ASTRA])
    led = waveg.Ledger(tmp_path)
    real = waveg.may_start
    monkeypatch.setattr(waveg, "may_start", lambda run, *a: "cost: no" if run == SOL else real(run, *a))
    need = waveg.reserved_for([SOL], [], tmp_path, led)
    block = chunk_worst(0, ASTRA)
    w = window(cap=spent(tmp_path)["total"] + block + 0.5 * need)
    led.register(w)
    led.add("intent", "x", run=ASTRA, pilot=False, ids={}, worst_usd=0.0, max_tokens=2048, est_tokens=0)
    led.add("collected", "x", actual_usd=0.0, ended=clock.t)          # ASTRA has started: no overtaking
    held = waveg.fill([SOL, ASTRA], False, tmp_path, led, s, w, {"mock": True})
    assert s.created == [] and "kept for earlier main runs" in held[ASTRA]
    w = window(cap=spent(tmp_path)["total"] + block + 1.5 * need)
    waveg.fill([SOL, ASTRA], False, tmp_path, led, s, w, {"mock": True})
    assert s.created and set(s.models) == {ASTRA}


@pytest.mark.parametrize("status", [None, 403, 500])
def test_a_flagged_prompt_is_a_refusal_whatever_the_status(tmp_path, srv, status):
    piloted(tmp_path, srv)
    err = {"code": "invalid_prompt", "message": "flagged"}
    line = _line(status=status, body={"error": err}, error=None if status else err)
    srv.edit = lambda res: [dict(res[0], result=waveg.normalise(line)["result"])] + res[1:]
    assert run(tmp_path, srv)["runs"][SOL]["done"] == N
    assert sum(r["refusal"] for r in rows(tmp_path)) == 3 and waveg.Ledger(tmp_path).holds() == {}


# ---- review round 4 ----------------------------------------------------------------------


def _dearer(monkeypatch, run, factor):
    prices = copy.deepcopy(waveg.ROSTER["prices"])
    p = prices["usd_per_million_tokens"][waveg.run_spec(run)["model"]]
    for k in p:
        p[k] *= factor
    monkeypatch.setitem(waveg.ROSTER, "prices", prices)


def test_an_amended_price_table_counts_in_the_check_and_in_the_spend(live, srv, tmp_path, clock, monkeypatch):
    argv, gate, save, mp = live
    mp.setattr(waveg, "HttpTransport", lambda org, project: srv)
    waveg.ROSTER["window_expires"] = waveg._iso(T0 + 10 * 86400)
    argv = ["--all", *argv[1:-2], "--yes"]
    save(dict(gate, pilot_cost_check=None))
    assert waveg.main(argv) == 0
    led = waveg.Ledger(tmp_path)
    ok, usd, ended = _check(tmp_path, clock)
    before = led.committed_usd(LIVE_WINDOW)["spent"]
    dear = dict(ok, openai_usd=2 * usd)
    save(dict(gate, pilot_cost_check=dear))
    assert waveg.main(argv) == 0 and len(srv.paid_keys) == waveg.PILOT_CALLS     # the check fails
    _dearer(monkeypatch, LUNA, 2)
    monkeypatch.setattr(waveg, "code_id", lambda: "amended")
    assert waveg.pilot_costs(led)[0] == pytest.approx(2 * usd)
    assert led.committed_usd(LIVE_WINDOW)["spent"] == pytest.approx(2 * before)
    save(dict(gate, pilot_cost_check=dict(dear, runner_usd=2 * usd)))
    assert waveg.main(argv) == 0 and len(srv.paid_keys) == waveg.PILOT_CALLS + N  # and passes after the amendment


def test_an_acceptance_is_tied_to_the_code_and_to_the_pilot_chunks(tmp_path, srv, clock, monkeypatch):
    piloted(tmp_path, srv)
    led = waveg.Ledger(tmp_path)
    ok, _, ended = _check(tmp_path, clock)
    gate = {"pilot_cost_check": ok}
    assert waveg.assert_pilot_cost_check(led, gate) is None and waveg.assert_pilot_cost_check(led, gate) is None
    later = {"pilot_cost_check": dict(ok, date=waveg._iso(waveg._epoch(ok["date"]) + 60))}
    with monkeypatch.context() as m:
        m.setattr(waveg, "code_id", lambda: "amended")
        assert "later date" in waveg.assert_pilot_cost_check(led, gate)
        assert waveg.assert_pilot_cost_check(led, later) is None
    led.add("intent", "p9", run=SOL, pilot=True, ids={}, worst_usd=0.0, max_tokens=1, est_tokens=0)
    led.add("collected", "p9", actual_usd=0.0, ended=ended - 5)              # collected afterwards
    assert "out of date" in waveg.assert_pilot_cost_check(led, gate)


def test_a_check_that_goes_out_of_date_stops_a_running_benchmark(tmp_path, srv):
    piloted(tmp_path, srv)
    with pytest.raises(waveg.Checkpoint) as e:
        run(tmp_path, srv, check=lambda: "a new comparison is needed")
    assert e.value.reason == "awaiting_owner" and srv.created == []


@pytest.mark.parametrize("err,reason,until", [
    (low_credit(), "credits_exhausted", "expiry"),
    (waveg.ApiFailure(503, None, "x", ambiguous=True), "service", "soon")])
def test_every_holding_reason_on_a_free_read_is_stored_at_once(tmp_path, clock, err, reason, until):
    s = Server(clock, latency=600)
    piloted(tmp_path, s)
    real, seen = s.list_since, []

    def list_since(t):
        if _guarding():
            return real(t)
        seen.append(waveg.Ledger(tmp_path).holds())
        if len(seen) == 1:
            raise err
        return real(t)
    s.list_since = list_since
    try:
        run(tmp_path, s)
    except waveg.Checkpoint:
        pass
    assert seen[1] == {reason: window().expires if until == "expiry" else seen[1][reason]}


def test_the_holds_of_a_failed_batch_are_stored_before_its_chunk_is_closed(rest, tmp_path, clock, monkeypatch):
    rest["batch"] = _failed("insufficient_quota")
    real = waveg.Ledger.add

    def add(self, event, cid, **kw):
        if event == "void":
            raise Crash()
        real(self, event, cid, **kw)
    monkeypatch.setattr(waveg.Ledger, "add", add)
    with pytest.raises(Crash):
        waveg.run_batches([SOL], root=tmp_path, transport=client(rest), window=window(), pilot=True, sleep=clock.sleep)
    assert set(waveg.Ledger(tmp_path).holds()) == {"credits_exhausted"}


def test_a_batch_refused_for_invalid_prompt_alone_holds_its_run(rest, tmp_path, clock):
    rest["batch"] = _failed("invalid_prompt")
    out = waveg.run_batches([SOL], root=tmp_path, transport=client(rest), window=window(), pilot=True,
                            sleep=clock.sleep)
    assert out["rejected"] == [SOL] and waveg.Ledger(tmp_path).holds() == {}


def test_files_that_stay_short_for_six_hours_leave_a_permanent_reserve(tmp_path, clock):
    s = Server(clock, latency=600)
    piloted(tmp_path, s)
    real = s.results
    short: list = []

    def edit(res):                                  # the first benchmark batch expires and counts 20 lines
        if not short:
            short.append(list(s.batches)[-1])
            s.batches[short[0]].update(state="expired", completed=20, failed=0)
        return res
    s.edit = edit
    s.results = lambda bid: real(bid)[:10] if bid in short else real(bid)
    led, t0 = waveg.Ledger(tmp_path), clock.t
    with pytest.raises(waveg.Checkpoint) as e:       # the other chunks are collected, this one waits, unheld
        run(tmp_path, s, max_idle_s=3600)
    assert e.value.reason == "in_flight" and led.kept_usd() == 0 and led.holds() == {}
    assert [c["batch_id"] for c in led.open_chunks().values()] == short and len(rows(tmp_path)) == N - CHUNK
    assert run(tmp_path, s)["runs"][SOL]["done"] == N and clock.t - t0 >= waveg.SHORT_FILES_S
    assert led.holds() == {} and [x["event"] for x in waveg._load(led.path)].count("short") == 1
    c = next(c for c in led.chunks().values() if c.get("batch_id") == short[0])
    assert c["state"] == "collected" and c["held_out"] == (CHUNK - 10) * 2048
    assert spent(tmp_path)["reserved"] == pytest.approx(c["held_usd"]) == pytest.approx(led.kept_usd())
    assert c["held_usd"] > 0 and len(set(s.paid_keys)) == N < len(s.paid_keys)   # offered again


# ---- review round 5 ----------------------------------------------------------------------


def test_short_files_do_not_stop_other_submissions(tmp_path, clock, monkeypatch):
    s = Server(clock, latency=600)
    piloted(tmp_path, s)
    monkeypatch.setitem(waveg.ROSTER["queue_limits"]["queue_limit_tokens"], SOL,
                        int((_block_tokens(SOL, 0) + _block_tokens(SOL, 1)) / 0.8) + 2)
    real = s.results
    s.edit = lambda res: (len(s.created) == 1 and s.batches[list(s.batches)[-1]].update(
        state="expired", completed=20, failed=0)) or res
    s.results = lambda bid: real(bid)[:10] if s.batches[bid]["state"] == "expired" else real(bid)
    with pytest.raises(waveg.Checkpoint):
        run(tmp_path, s, max_idle_s=3600)
    assert len(s.created) == 3 and clock.t - T0 < waveg.SHORT_FILES_S      # all sent while the first one waits


def _live_piloted(live, srv):
    argv, gate, save, mp = live
    mp.setattr(waveg, "HttpTransport", lambda org, project: srv)
    assert waveg.main(argv + ["--yes"]) == 0
    return argv + ["--yes"], gate, save, mp


@pytest.mark.parametrize("meta", [{"wave": "G"}, {"wave": "G", "ledger": "0" * 16, "chunk_id": "p00000"},
                                  "unknown chunk"])
def test_a_batch_of_another_ledger_refuses_every_live_command(live, srv, tmp_path, capsys, meta):
    argv, _, _, _ = _live_piloted(live, srv)
    nonce = waveg.Ledger(tmp_path).nonce()
    assert re.fullmatch(r"[0-9a-f]{16}", nonce)
    assert [b["metadata"]["ledger"] for b in srv.batches.values()] == [nonce] * 2
    assert waveg.main(argv) == 0                                  # its own batches are accepted
    if meta == "unknown chunk":
        meta = {"wave": "G", "ledger": nonce, "chunk_id": "p99999"}
    srv.batches["foreign"] = dict(next(iter(srv.batches.values())), id="foreign", metadata=meta)
    sent = len(srv.created)
    assert waveg.main(argv) == waveg.EXIT_REFUSED and "another ledger has spent" in capsys.readouterr().err
    assert len(srv.created) == sent


def test_a_reset_ledger_is_refused_and_batches_of_other_programs_are_not(live, srv, tmp_path):
    argv, _, _, _ = _live_piloted(live, srv)
    srv.batches["other"] = dict(next(iter(srv.batches.values())), id="other", metadata={})
    assert waveg.main(argv) == 0
    old = waveg.Ledger(tmp_path).nonce()
    for p in tmp_path.rglob("*"):
        if p.is_file() and p.name != "OWNER_GATE.json":
            p.unlink()
    sent = len(srv.created)
    assert waveg.main(argv) == waveg.EXIT_REFUSED and len(srv.created) == sent
    assert waveg.Ledger(tmp_path).nonce() != old


def test_adoption_needs_the_nonce(tmp_path, srv):
    piloted(tmp_path, srv)
    late = _lose(tmp_path, srv)
    run(tmp_path, srv)
    srv.batches["late"] = dict(late, metadata=dict(late["metadata"], ledger="other"))
    run(tmp_path, srv)
    assert waveg.Ledger(tmp_path).lost()
    srv.batches["late"] = late
    run(tmp_path, srv)
    assert waveg.Ledger(tmp_path).lost() == {}


def test_user_organization_ids_are_redacted():
    text = waveg._redact("Enqueued token limit reached for gpt-6.2-sol in organization user-AbC123xyz456 on "
                         "enqueued_tokens. Limit: 1,350,000.")
    assert "user-AbC123" not in text and "in organization [id] on enqueued_tokens" in text
    assert waveg.classify(429, None, None, text) == "rate_limit"


def test_what_has_ended_is_collected_while_the_operator_check_is_pending(live, srv, tmp_path):
    argv, gate, save, _ = _live_piloted(live, srv)
    led = waveg.Ledger(tmp_path)
    calls = list(waveg.planned(LUNA)[:CHUNK])
    waveg.submit(LUNA, False, [dict(c, attempt=0) for c in calls], 1024, led, srv, LIVE_WINDOW, {})
    save(dict(gate, pilot_cost_check=None))
    sent = len(srv.created)
    assert waveg.main(["--bench", *argv[1:]]) == 0 and len(srv.created) == sent
    assert json.loads(waveg.state_path(tmp_path).read_text())["status"] == "awaiting_owner"
    assert led.open_chunks() == {} and len(rows(tmp_path, LUNA)) == CHUNK


def test_a_lost_chunk_counts_as_started(tmp_path, srv):
    piloted(tmp_path, srv)
    _lose(tmp_path, srv)
    led = waveg.Ledger(tmp_path)
    led.add("intent", "v", run=ASTRA, pilot=False, ids={}, worst_usd=0.0, max_tokens=1, est_tokens=0)
    led.add("void", "v", why="x", keep=True)
    assert waveg.started(ASTRA, led)
    led.add("intent", "w", run=TERRA, pilot=False, ids={}, worst_usd=0.0, max_tokens=1, est_tokens=0)
    led.add("void", "w", why="x", keep=False)
    assert not waveg.started(TERRA, led)


# ---- review round 6 ----------------------------------------------------------------------


def test_a_pilot_cost_check_dated_in_the_future_is_refused(tmp_path, srv, clock):
    piloted(tmp_path, srv)
    led = waveg.Ledger(tmp_path)
    ok, usd, ended = _check(tmp_path, clock)
    ahead = dict(ok, date=waveg._iso(clock.t + waveg.CHECK_SKEW_S + 60))
    assert "in the future" in waveg.assert_pilot_cost_check(led, {"pilot_cost_check": ahead})
    near = dict(ok, date=waveg._iso(clock.t + waveg.CHECK_SKEW_S - 60))
    assert waveg.assert_pilot_cost_check(led, {"pilot_cost_check": near}) is None


@pytest.mark.parametrize("state", ["submitted", "intent"])
def test_two_batches_of_one_chunk_refuse(tmp_path, srv, state):
    piloted(tmp_path, srv)
    led = waveg.Ledger(tmp_path)
    led.register(window())
    first = dict(next(iter(srv.batches.values())))
    if state == "intent":
        led.add("intent", "b00009", run=SOL, pilot=False, ids={}, worst_usd=0.0, max_tokens=1, est_tokens=0)
        first = dict(first, id="one", metadata=dict(first["metadata"], chunk_id="b00009"))
        srv.batches["one"] = first
    waveg.assert_one_ledger(led, srv, window())              # one batch to a chunk
    srv.batches["two"] = dict(first, id="two")
    with pytest.raises(waveg.Refused, match="has two batches"):
        waveg.assert_one_ledger(led, srv, window())


def test_the_guard_runs_before_every_submit(tmp_path, srv):
    piloted(tmp_path, srv)
    real = srv.create

    def create(requests, cid):                               # another ledger appears after the first submission
        bid = real(requests, cid)
        srv.batches["foreign"] = dict(srv.batches[bid], id="foreign", metadata={"wave": "G"})
        return bid

    srv.create = create
    with pytest.raises(waveg.Refused, match="another ledger has spent"):
        run(tmp_path, srv)
    assert len(srv.created) == 1


@pytest.mark.parametrize("latency", [0, 5000])
def test_a_failed_guard_read_holds_and_submits_nothing(tmp_path, clock, monkeypatch, latency):
    s = Server(clock, latency=latency)
    piloted(tmp_path, s)
    real, failed, sent = s.list_since, [], []

    def list_since(t):
        if _guarding() and len(sent) == 1 and not failed:     # the read before the second create
            failed.append(clock.t)
            raise waveg.ApiFailure(None, "connection", "timed out", ambiguous=True)
        return real(t)

    create = s.create
    s.create = lambda *a: sent.append(clock.t) or create(*a)
    s.list_since = list_since
    if latency:
        assert run(tmp_path, s)["runs"][SOL]["done"] == N
        assert failed and sent[1] >= failed[0] + waveg.HOLD_S
    else:                                                    # nothing in flight: a checkpoint
        with pytest.raises(waveg.Checkpoint) as e:
            run(tmp_path, s)
        assert e.value.reason == "service" and len(sent) == 1
    assert [e["reason"] for e in waveg._load(waveg.Ledger(tmp_path).path) if e["event"] == "hold"] == ["service"]


# ---- review round 7 ----------------------------------------------------------------------


def test_a_batch_for_a_chunk_believed_not_created_refuses(tmp_path, srv):
    piloted(tmp_path, srv)
    led = waveg.Ledger(tmp_path)
    led.register(window())
    led.add("intent", "b00009", run=SOL, pilot=False, ids={}, worst_usd=0.0, max_tokens=1, est_tokens=0)
    led.add("void", "b00009", why="x", keep=False)
    waveg.assert_one_ledger(led, srv, window())
    first = next(iter(srv.batches.values()))
    srv.batches["late"] = dict(first, id="late", metadata=dict(first["metadata"], chunk_id="b00009"))
    with pytest.raises(waveg.Refused, match="believed not created; the owner must inspect"):
        waveg.assert_one_ledger(led, srv, window())


def test_finished_does_not_replace_failed(tmp_path, monkeypatch):
    real = waveg.run_batches

    def failing(*a, **kw):
        out = real(*a, **kw)
        waveg.write_state(tmp_path, "failed", detail="x")
        return out

    monkeypatch.setattr(waveg, "run_batches", failing)
    assert waveg.main(["--pilot", "--mock", "--out-dir", str(tmp_path)]) == 0
    assert json.loads(waveg.state_path(tmp_path).read_text())["status"] == "failed"


@pytest.mark.parametrize("page", [{}, {"data": [{"id": "x"}]}, {"data": None},
                                  {"data": [], "has_more": True}])
def test_a_malformed_batch_list_is_a_failed_read(tmp_path, clock, page):
    t = waveg.HttpTransport.__new__(waveg.HttpTransport)
    t._json = lambda *a: page
    with pytest.raises(waveg.ApiFailure) as e:
        t.list_since(0)
    stop = waveg.stop_for(e.value, window(), waveg.Ledger(tmp_path))
    assert stop.reason == "service"


# ---- amendment A1: other active keys with a hard monthly limit --------------------------


def test_key_months_of_the_registered_roster():
    assert waveg.key_months() == 2                    # December 2026 and January 2027


def test_other_keys_lower_the_cap_and_the_reserve_is_never_lowered(live, srv, tmp_path):
    argv, gate, save, mp = live
    seen = []
    mp.setattr(waveg, "HttpTransport", lambda org, project: srv)
    mp.setattr(waveg, "run_batches", lambda runs, *, window, **kw: seen.append(window.cap) or {})
    mp.setattr(waveg, "pilot_verdict", lambda r, root: None)
    assert waveg.main(argv + ["--yes"]) == 0                                       # only key: 62
    five = dict(gate, waveg_key_only_active_key=False,
                other_active_keys=[{"name": "paper21", "hard_limit_usd_per_month": 5}])
    save(five)
    assert waveg.main(argv + ["--yes"]) == 0
    m = waveg.key_months()
    save(gate)                                                                     # revoked later: reserve kept
    assert waveg.main(argv + ["--yes"]) == 0
    save(dict(five, other_active_keys=[{"name": "a", "hard_limit_usd_per_month": 5},
                                       {"name": "b", "hard_limit_usd_per_month": 2.5}]))
    assert waveg.main(argv + ["--yes"]) == 0
    want = [62.0, 62.0 - 5 * m, 62.0 - 5 * m, 62.0 - 7.5 * m]
    assert seen == [pytest.approx(x) for x in want]
    assert waveg.Ledger(tmp_path).cap() == pytest.approx(62.0)
    assert waveg.Ledger(tmp_path).reserve() == pytest.approx(7.5 * m)


def test_the_reserve_counts_from_the_stored_credit(live, srv, tmp_path):
    argv, gate, save, mp = live
    seen = []
    mp.setattr(waveg, "HttpTransport", lambda org, project: srv)
    mp.setattr(waveg, "run_batches", lambda runs, *, window, **kw: seen.append(window.cap) or {})
    mp.setattr(waveg, "pilot_verdict", lambda r, root: None)
    save(dict(gate, credit_remaining_usd=200))
    assert waveg.main(argv + ["--yes"]) == 0
    save(dict(gate, credit_remaining_usd=500, waveg_key_only_active_key=False,
              other_active_keys=[{"name": "p", "hard_limit_usd_per_month": 80}]))
    assert waveg.main(argv + ["--yes"]) == 0
    m = waveg.key_months()
    assert seen == [pytest.approx(62.0), pytest.approx(min(62.0, 200 - 3.68 - 80 * m))]


def test_a_reserve_that_leaves_no_cap_refuses(live, srv, tmp_path, capsys):
    argv, gate, save, mp = live
    mp.setattr(waveg, "HttpTransport", lambda org, project: srv)
    save(dict(gate, waveg_key_only_active_key=False,
              other_active_keys=[{"name": "p", "hard_limit_usd_per_month": 62}]))
    assert waveg.main(argv + ["--yes"]) == waveg.EXIT_REFUSED and "leaves no cap" in capsys.readouterr().err
    assert srv.created == []


def test_the_registered_case_after_the_pilots(live, srv, tmp_path):
    """A cap stored at the first live command (62 from 65.68), then the A1 gate with one key of 5 USD a month:
    the registered roster gives 2 months and a cap of 52, whatever credit the gate now gives."""
    argv, gate, save, mp = live
    seen = []
    mp.setattr(waveg, "HttpTransport", lambda org, project: srv)
    mp.setattr(waveg, "run_batches", lambda runs, *, window, **kw: seen.append(window.cap) or {})
    mp.setattr(waveg, "pilot_verdict", lambda r, root: None)
    mp.setattr(waveg, "key_months", lambda: 2)
    assert waveg.main(argv + ["--yes"]) == 0
    save(dict(gate, credit_remaining_usd=60.0, waveg_key_only_active_key=False,
              other_active_keys=[{"name": "paper21", "hard_limit_usd_per_month": 5}]))
    assert waveg.main(argv + ["--yes"]) == 0
    assert seen == [pytest.approx(62.0), pytest.approx(52.0)]
    assert [e["event"] for e in waveg._load(waveg.Ledger(tmp_path).path)].count("key_reserve") == 1
