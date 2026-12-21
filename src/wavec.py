"""
JudgeSense Wave C: exploratory runs of current Claude judges on the Wave B items.

Rules: docs/WAVE_C_PREREGISTRATION.md. Runs and prices: docs/wave_c/roster.json. Hashes:
docs/wave_c/hashes.json. Output: data/results_waveC/ (raw/, pilot/, BATCHES.ndjson, STATE.json,
HEARTBEAT.json).

Items, templates, issue order, call keys, parsers and log row come from the frozen
src/waveb.py, which is imported and never edited. All calls go through the Message Batches
API and are paid only from the monthly API credit of the plan.

Money rules, all enforced here:
  * A chunk is submitted only if the actual cost of everything collected in the
    credit window, plus the worst case of everything in flight, plus the worst case
    of the chunk, stays within CAP_USD. The dates of the window are run parameters,
    and the ledger refuses to change them once they are used.
  * No chunk is submitted within MARGIN_H of the window's expiry or after the stop instant.
  * The intent to submit is on disk before the request, and the batch id before the
    first poll. An intent without a batch id is reconciled against the server's own
    batch list before anything is submitted again.
  * An exhausted credit, a missing new grant, a billing error or a 429 on a submission stops
    all submissions; what is in flight is collected, and the process ends with
    EXIT_CHECKPOINT and a state file. A paid request is never retried in a loop.

Unattended use: `--all` runs the pilots and then the benchmarks. It can be started again at any
time; an operating-system lock, which ends with its process, lets one runner work at a time.

Exit codes: 0 finished, 75 checkpoint (run again later), 3 refused by a gate, 4 failed.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import math
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO))
sys.path.insert(0, str(_REPO / "src"))

from src import waveb  # noqa: E402  (frozen: pinned by docs/wave_b/hashes.json)

WAVE = "C"
DOCS_DIR = _REPO / "docs" / "wave_c"
ROSTER_PATH = DOCS_DIR / "roster.json"
HASHES_PATH = DOCS_DIR / "hashes.json"
RESULTS_DIR = _REPO / "data" / "results_waveC"
PREREG_TAG = "waveC-prereg"
CODE_FILES = ("src/wavec.py",)

BENCH_DESIGN = "S120"
PILOT_DESIGN = "DRY"
PILOT_CALLS = 48                 # the first two blocks of the Wave B DRY design
PILOT_MIN_USABLE = 46            # usable: no error, no refusal, not truncated, a label under the primary parser

CAP_USD = 90.0                   # all runs together, pilots included, per credit window (the grant is 100 USD)
MARGIN_H = 3.0                   # no submission this close to the expiry of the window
SECONDARY_MIN_H = 1.0            # a secondary run starts only with this much submission time left
PROJECTION_MARGIN = 1.25         # on the cost projected from a pilot
SHORT_LIMIT = 2048               # benchmark output limit of a thinking run whose pilot stayed at or below half of it
MIN_CHUNK = 24                   # one block; a chunk is cut to what the cap allows, but not below this
RECONCILE_WAIT_S = 900           # an unanswered create may still appear in the batch list for this long
MAX_READ_FAILURES = 20           # in a row, of free read requests (list, results)
HOLD_S = 900                     # pause after a service, sign-in or rate-limit error that names no time
GRANT_HOLD_S = 3600              # pause while a new grant has not arrived
CLOCK_SLACK_S = 86400            # the batch list is read from this long before a chunk, in case the local clock is fast
INPUT_OVERHEAD = 64              # message framing tokens, on top of the byte bound
ESTIMATE_MARGIN = 1.10           # on token counts measured with claude-opus-4-7
ESTIMATE_TOKENS_PER_BYTE = 0.59  # largest ratio measured in Wave A on these prompts (0.588), used where no count exists
ESTIMATE_BASE = 40
ASSUMED_OUTPUT = {"off": 10, "low": 300, "medium": 600}   # tokens per call, an assumption and not a measurement

API_BASE = "https://api.anthropic.com"
API_VERSION = "2026-10-21"
KEY_VAR = "WAVEC_ANTHROPIC_API_KEY"
CLI_VAR = "WAVEC_ANT_EXE"        # path of Anthropic's command line program, if it is not CLI_PATH
CLI_PATH = _REPO.parent / "ml_revision" / "work" / "ant_cli" / "v2.22.0" / "ant.exe"
CLI_PROFILE = "wavec"
OAUTH_BETA = "oauth-2025-04-20"  # accepted on every route with a sign-in token, needed on some

EXIT_OK, EXIT_REFUSED, EXIT_FAILED, EXIT_CHECKPOINT = 0, 3, 4, 75
EXHAUSTION = ("credits_exhausted", "awaiting_grant", "billing", "spend_limit_tier", "spend_limit_own", "rate_limit")
# Checkpoints that hold until their resume time. The others (cap, window, in flight, reconcile)
# are worked out again on every run.
HOLDING = EXHAUSTION + ("service", "auth", "permission")


class Refused(RuntimeError):
    """A gate is closed; no call was issued."""


class Failed(RuntimeError):
    """Something is wrong that waiting does not fix."""


class Checkpoint(RuntimeError):
    """A clean stop: run the same command again at or after `earliest` (epoch seconds, None if unknown)."""

    def __init__(self, reason: str, detail: str = "", earliest: Optional[float] = None):
        super().__init__(f"{reason}: {detail}")
        self.reason, self.detail, self.earliest = reason, detail, earliest


class ApiFailure(RuntimeError):
    """A failed request, reduced to its fields. `ambiguous` means the server may have accepted it."""

    def __init__(self, status: Optional[int], etype: Optional[str], message: str, code: Optional[str] = None,
                 retry_after: Optional[float] = None, ambiguous: bool = False):
        super().__init__(f"{status} {etype} {code}: {message}")
        self.status, self.etype, self.message, self.code = status, etype, message, code
        self.retry_after, self.ambiguous = retry_after, ambiguous


def _now() -> float:
    return time.time()


def _iso(t: Optional[float]) -> Optional[str]:
    return None if t is None else datetime.fromtimestamp(t, timezone.utc).isoformat()


def _epoch(s: str) -> float:
    d = datetime.fromisoformat(s.replace("Z", "+00:00"))
    if d.tzinfo is None:
        raise Refused(f"{s!r} has no UTC offset")
    return d.timestamp()


def _redact(s: str) -> str:
    s = re.sub(r"sk-[A-Za-z0-9_-]+", "sk-[redacted]", str(s))
    s = re.sub(r"Bearer \S+", "Bearer [redacted]", s)
    return re.sub(r"wrkspc_\w+|[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}", "[id]", s)[:400]


def _log(msg: str) -> None:
    print(f"{datetime.now().astimezone().isoformat(timespec='seconds')} {msg}", flush=True)


# --------------------------------------------------------------------------- #
# Roster, conditions, planned calls                                           #
# --------------------------------------------------------------------------- #

ROSTER = json.loads(ROSTER_PATH.read_text(encoding="utf-8"))


def run_spec(run: str) -> dict:
    if run not in ROSTER["runs"]:
        raise ValueError(f"{run!r} is not a Wave C run ({', '.join(run_order())})")
    return ROSTER["runs"][run]


def run_order() -> List[str]:
    return sorted(ROSTER["runs"], key=lambda r: ROSTER["runs"][r]["order"])


def price(run: str) -> dict:
    return ROSTER["prices"]["usd_per_million_tokens"][run_spec(run)["model"]]


def condition(spec: dict) -> str:
    """NS: no sampler control. The tag is not a Wave B condition, so Wave B refuses these rows."""
    return f"NS__think{spec['think_label']}__syswa"


@lru_cache(maxsize=None)
def planned(run: str, pilot: bool = False) -> Tuple[dict, ...]:
    """The run's calls in Wave B issue order, each with its call key."""
    cond = condition(run_spec(run))
    calls = list(waveb.iter_calls(PILOT_DESIGN if pilot else BENCH_DESIGN))
    if pilot:
        calls = calls[:PILOT_CALLS]
    return tuple(dict(c, key=waveb.call_key(c, cond)) for c in calls)


def custom_id(run: str, key: str, attempt: int) -> str:
    """Batch custom_id (1 to 64 characters of [A-Za-z0-9_-]), a function of run, call key and attempt."""
    return "wc_" + hashlib.sha256(f"{run}|{key}".encode()).hexdigest()[:40] + f"_{attempt}"


def request_params(spec: dict, prompt: str, max_tokens: int) -> dict:
    """The exact Messages API body of one call. No sampler field is sent: these models reject them."""
    p = {"model": spec["model"], "max_tokens": max_tokens, "system": waveb.SYSTEM_PROMPTS["wa"],
         "output_config": {"effort": spec["effort"]}, "messages": [{"role": "user", "content": prompt}]}
    if spec["thinking"] is not None:
        p["thinking"] = dict(spec["thinking"])
    return p


# --------------------------------------------------------------------------- #
# Cost                                                                        #
# --------------------------------------------------------------------------- #


def input_bound(prompt: str) -> int:
    """Upper bound of input tokens: a token covers at least one UTF-8 byte."""
    return len(waveb.SYSTEM_PROMPTS["wa"].encode()) + len(prompt.encode()) + INPUT_OVERHEAD


def _usd(run: str, tokens_in: float, tokens_out: float, batch: bool = True) -> float:
    p = price(run)
    return ((tokens_in * p["input"] + tokens_out * p["output"]) / 1e6
            * (ROSTER["prices"]["batch_multiplier"] if batch else 1.0))


def worst_usd(run: str, prompt: str, max_tokens: int, batch: bool = True) -> float:
    """The multiplier is reserved because a workspace default can restrict inference to the US."""
    return _usd(run, input_bound(prompt), max_tokens, batch) * ROSTER["prices"]["us_inference_multiplier"]


def actual_usd(run: str, usage: Optional[dict], prompt: str, max_tokens: int) -> float:
    """Cost from returned usage; the worst case where usage is missing. Cache fields, which this
    runner never requests, are priced at or above their list prices."""
    if not usage or usage.get("input_tokens") is None or usage.get("output_tokens") is None:
        return worst_usd(run, prompt, max_tokens)
    tin = (usage["input_tokens"] + 2 * (usage.get("cache_creation_input_tokens") or 0)
           + (usage.get("cache_read_input_tokens") or 0))
    # the request names no region, so only a workspace default can lead to US-only inference
    geo = ROSTER["prices"]["us_inference_multiplier"] if usage.get("inference_geo") == "us" else 1.0
    return _usd(run, tin, usage["output_tokens"]) * geo


def _measured_input() -> Dict[tuple, int]:
    """Input tokens that Wave A logged for claude-opus-4-7 on these same prompts and system prompt."""
    out = {}
    for t in waveb.TASKS:
        p = waveb.WAVE_A_RAW / f"claude-opus-4-7_{t}.jsonl"
        for r in (waveb._load_jsonl(p) if p.exists() else []):
            for a in ("a", "b"):
                n = (r.get(f"usage_{a}") or {}).get("input_tokens")
                if n:
                    out[(t, r["pair_id"], a)] = n
    return out


def estimate() -> List[dict]:
    measured, out, us = _measured_input(), [], ROSTER["prices"]["us_inference_multiplier"]
    for r in run_order():
        spec, calls = run_spec(r), planned(r)
        est = 0
        for c in calls:
            n = measured.get((c["task"], c["row_id"], c["arm"]))
            est += math.ceil((n if n else len(c["prompt"].encode()) * ESTIMATE_TOKENS_PER_BYTE + ESTIMATE_BASE)
                             * ESTIMATE_MARGIN)
        bound, limit, n = sum(input_bound(c["prompt"]) for c in calls), spec["max_tokens"], len(calls)
        o = ASSUMED_OUTPUT[spec["think_label"]]
        out.append({"run": r, "calls": n, "input_est": est, "input_bound": bound, "output_assumed": o * n,
                    "output_max": limit * n, "expected_batch": _usd(r, est, o * n),
                    "expected_standard": _usd(r, est, o * n, batch=False), "worst_batch": us * _usd(r, bound, limit * n),
                    "worst_batch_short": us * _usd(r, bound, min(limit, SHORT_LIMIT) * n),
                    "worst_standard": us * _usd(r, bound, limit * n, batch=False),
                    "pilot_worst": sum(worst_usd(r, c["prompt"], limit) for c in planned(r, True))})
    return out


# --------------------------------------------------------------------------- #
# Durable state                                                               #
# --------------------------------------------------------------------------- #


def _append(recs: List[dict], path: Path) -> None:
    """Durable append: waveb's function for the first record (it repairs a torn tail), one write and
    one fsync for the rest. After a crash the missing records are taken from the batch again."""
    if not recs:
        return
    waveb._append_jsonl(recs[0], path)
    with open(path, "a", encoding="utf-8") as f:
        f.write("".join(json.dumps(r) + "\n" for r in recs[1:]))
        f.flush()
        os.fsync(f.fileno())


def _load(path: Path) -> List[dict]:
    return waveb._load_jsonl(path) if Path(path).exists() else []


class Window:
    """One credit window; its dates are given by the operator from the Billing page."""

    def __init__(self, start: float, expires: float, cap_usd: float = CAP_USD):
        if not start < expires:
            raise Refused("the credit window ends before it starts")
        if not 0 < cap_usd <= CAP_USD:
            raise Refused(f"cap {cap_usd} USD is outside (0, {CAP_USD}]")
        self.start, self.expires, self.cap = start, expires, cap_usd


class Ledger:
    """BATCHES.ndjson: the credit windows, the intent, submitted, void and collected events of every chunk,
    and the reasons why a run waits or is held, in order."""

    def __init__(self, root: Path):
        self.path = Path(root) / "BATCHES.ndjson"

    def chunks(self) -> Dict[str, dict]:
        out: Dict[str, dict] = {}
        for e in _load(self.path):
            if e["event"] == "intent":
                out[e["chunk_id"]] = dict(e, state="intent")
            elif e.get("chunk_id") in out:
                c = out[e["chunk_id"]]
                c.update({k: v for k, v in e.items() if k not in ("event", "ts")}, state=e["event"])
        return out

    def open_chunks(self) -> Dict[str, dict]:
        return {i: c for i, c in self.chunks().items() if c["state"] in ("intent", "submitted")}

    def add(self, event: str, chunk_id: str, **kw) -> None:
        _append([dict(event=event, chunk_id=chunk_id, ts=_now(), **kw)], self.path)
        _log(f"{chunk_id} {event} " + " ".join(f"{k}={v}" for k, v in kw.items() if k != "ids"))

    def notes(self, run: str) -> List[dict]:
        return [e for e in _load(self.path) if e["event"] == "note" and e["run"] == run]

    def note(self, run: str, kind: str, why: str) -> None:
        """Why a run waits ("waiting") or is held after a rejection ("rejected"), stored when it changes.
        STATE.json shows only the latest stop; these entries are kept."""
        last = self.notes(run)[-1:]
        if last and (last[0]["kind"], last[0]["why"], last[0]["code"]) == (kind, why, code_id()):
            return
        _append([{"event": "note", "run": run, "kind": kind, "why": why, "code": code_id(), "ts": _now()}], self.path)
        _log(f"{run} {kind}: {why}")

    def rejected(self, run: str) -> bool:
        """The provider rejected a request of this run as invalid. Repeating it cannot help, so the run is
        held for as long as the pinned code is the same."""
        return any(e["kind"] == "rejected" and e["code"] == code_id() for e in self.notes(run))

    def windows(self) -> List[Tuple[float, float]]:
        return [(e["start"], e["expires"]) for e in _load(self.path) if e["event"] == "window"]

    def register(self, w: Window) -> None:
        """Store the dates of a window at its first use. Spending is counted from its start, so other
        dates for the same credit would hide what is already spent."""
        for start, expires in self.windows():
            if (start, expires) == (w.start, w.expires):
                return
            if w.start < expires and start < w.expires:
                raise Refused(f"the ledger holds a credit window from {_iso(start)} to {_iso(expires)}; use these dates, "
                              "or start the next window at that expiry")
        _append([{"event": "window", "start": w.start, "expires": w.expires, "ts": _now()}], self.path)

    def committed_usd(self, w: Window) -> dict:
        """Collected chunks at actual cost, all others at worst case. A chunk in progress at any
        time of the window counts: which grant pays for a batch that crosses an expiry is not
        documented, so such a chunk counts in both windows."""
        spent = reserved = 0.0
        for c in self.chunks().values():
            if c["state"] == "void" or c["ts"] >= w.expires:
                continue
            if c["state"] == "collected":
                if c["ended"] > w.start:
                    spent += c["actual_usd"]
            else:
                reserved += c["worst_usd"]
        return {"spent": spent, "reserved": reserved, "total": spent + reserved}

    def grant_seen(self, w: Window) -> bool:
        """A chunk submitted in this window was paid for, so its grant has arrived."""
        return any(c["state"] == "collected" and c["ts"] >= w.start and c["actual_usd"] > 0
                   for c in self.chunks().values())


def code_id() -> str:
    return hashlib.sha256(json.dumps(frozen_hashes(), sort_keys=True).encode()).hexdigest()


def row_path(root: Path, run: str, pilot: bool) -> Path:
    s = run_spec(run)
    return waveb.out_path(s["model"], PILOT_DESIGN if pilot else BENCH_DESIGN, condition(s),
                          Path(root) / ("pilot" if pilot else "raw"))


def progress(run: str, root: Path, pilot: bool = False) -> dict:
    """Answered keys and the calls still to submit, in issue order. A call that ended in an error is
    submitted again: an error is the provider's or the account's, so it never counts against a judge.
    A call of a chunk that is in flight, or whose submission is unsettled, is not among them."""
    done, last = set(), {}
    for r in _load(row_path(root, run, pilot)):
        k = r["call_key"]
        last[k] = max(last.get(k, -1), r["attempt"])
        if r["error"] is None:
            done.add(k)
    open_ = {k for c in Ledger(root).open_chunks().values() if (c["run"], c["pilot"]) == (run, pilot)
             for k in c["ids"].values()}
    calls = planned(run, pilot)
    todo = [dict(c, attempt=last.get(c["key"], -1) + 1) for c in calls if c["key"] not in done | open_]
    return {"planned": len(calls), "done": len(done), "in_flight": len(open_ - done), "todo": todo}


def finished(run: str, root: Path, pilot: bool = False) -> bool:
    p = progress(run, root, pilot)
    return not p["todo"] and not p["in_flight"]


def pilot_verdict(run: str, root: Path) -> Optional[dict]:
    """None until every pilot call has an answer; then the admission of the run, with the token
    figures that set its output limit and its cost projection. Labels are used only to see
    whether an answer can be parsed."""
    if not finished(run, root, True):
        return None
    prompts = {c["key"]: c["prompt"] for c in planned(run, True)}
    rows = [r for r in _load(row_path(root, run, True)) if r["error"] is None]
    usable = [r for r in rows if not r["refusal"] and not r["truncated"]
              and r["parsed_label"] not in (None, waveb.UNCLEAR)]
    leaks = sum(bool(r["trace_produced"]) for r in rows) if run_spec(run)["think_label"] == "off" else 0
    used = [r for r in rows if r["input_tokens"] is not None and r["output_tokens"] is not None]
    v = {"admitted": len(usable) >= PILOT_MIN_USABLE and leaks == 0 and bool(used), "usable": len(usable),
         "of": len(prompts), "thinking_leaks": leaks}
    if used:
        v.update(input_per_byte=sum(r["input_tokens"] for r in used)
                 / sum(input_bound(prompts[r["call_key"]]) for r in used),
                 output_mean=sum(r["output_tokens"] for r in used) / len(used),
                 output_max=max(r["output_tokens"] for r in used))
    return v


def output_limit(run: str, root: Path, pilot: bool) -> int:
    """The roster's limit; for the benchmark of a thinking run, SHORT_LIMIT if no pilot response
    used more than half of it. The rule reads token counts and never labels."""
    limit = run_spec(run)["max_tokens"]
    if not pilot and limit > SHORT_LIMIT and 2 * pilot_verdict(run, root)["output_max"] <= SHORT_LIMIT:
        return SHORT_LIMIT
    return limit


def projected_usd(run: str, prompts: List[str], root: Path) -> float:
    """Cost of these benchmark calls at the token use of the run's pilot, plus PROJECTION_MARGIN."""
    v = pilot_verdict(run, root)
    return PROJECTION_MARGIN * _usd(run, v["input_per_byte"] * sum(map(input_bound, prompts)),
                                    v["output_mean"] * len(prompts))


def state_path(root: Path) -> Path:
    return Path(root) / "STATE.json"


def write_state(root: Path, status: str, **kw) -> dict:
    s = dict(status=status, ts=_iso(_now()), **kw)
    p = state_path(root)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(s, indent=1) + "\n", encoding="utf-8")
    for i in range(20):                           # a reader, such as the watchdog, can have it open for a moment
        try:
            os.replace(tmp, p)
            return s
        except PermissionError:
            if i == 19:
                raise
            time.sleep(0.25)


def _beat(root: Path, stage: str, ledger: Ledger, window: Window) -> None:
    """HEARTBEAT.json, written at every pass of the loop. One that is newer than STATE.json, without a
    live process, means that the runner died."""
    p = Path(root) / "HEARTBEAT.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps({"ts": _iso(_now()), "pid": os.getpid(), "stage": stage,
                               "in_flight": len(ledger.open_chunks()), "usd": ledger.committed_usd(window)}) + "\n",
                   encoding="utf-8")
    try:
        os.replace(tmp, p)
    except PermissionError:                       # a reader has it open; the next pass writes it
        pass


def assert_resumable(root: Path) -> None:
    """Before new calls: a holding checkpoint lasts until its resume time, a failure until it is cleared."""
    p = state_path(root)
    s = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    if s.get("status") == "failed":
        raise Refused(f"the last run failed ({s.get('detail')}); fix the cause, then remove {p}")
    e = s.get("earliest_resume")
    if s.get("status") == "checkpoint" and s.get("reason") in HOLDING and e and _now() < _epoch(e):
        raise Checkpoint(s["reason"], f"the checkpoint of {s['ts']} still holds", _epoch(e))


# --------------------------------------------------------------------------- #
# Error classes                                                               #
# --------------------------------------------------------------------------- #


def classify(status: Optional[int], etype: Optional[str], code: Optional[str], message: str) -> Optional[str]:
    """Reason of an API error; None for a rejected request. Status, type and code decide where they
    are documented. The exhausted-credit reply and a self-set spend limit have a documented text and no
    code, so those two are matched on their text; a changed text stops the runner or holds the run."""
    m = (message or "").lower()
    if code == "enforced_spend_limit_reached":
        return "spend_limit_tier"
    if "credit balance" in m:
        return "credits_exhausted"
    if status == 402 or etype == "billing_error":
        return "billing"
    if status == 429 or etype == "rate_limit_error":
        return "rate_limit"
    if "usage limit" in m or "spend limit" in m:
        return "spend_limit_own"
    if status == 401 or etype == "authentication_error":
        return "auth"
    if status == 403 or etype == "permission_error":
        return "permission"
    if (status or 0) >= 500 or etype in ("api_error", "timeout_error", "overloaded_error"):
        return "service"
    return None


def _next_month_utc(t: float) -> float:
    d = datetime.fromtimestamp(t, timezone.utc)
    return datetime(d.year + d.month // 12, d.month % 12 + 1, 1, tzinfo=timezone.utc).timestamp()


def checkpoint_for(reason: str, detail: str, window: Optional[Window] = None, grant_seen: bool = True,
                   retry_after: Optional[float] = None) -> Checkpoint:
    earliest = _now() + retry_after if retry_after else None
    if reason == "credits_exhausted" and not grant_seen:
        reason, earliest = "awaiting_grant", _now() + GRANT_HOLD_S   # nothing was paid in this window yet
    elif reason == "credits_exhausted" and window:
        earliest = window.expires                        # the next grant follows the next plan payment
    elif reason == "spend_limit_tier":
        earliest = _next_month_utc(_now())               # documented: 00:00 UTC on the first of the month
    elif reason in ("service", "auth", "permission", "rate_limit"):
        earliest = earliest or _now() + HOLD_S
    return Checkpoint(reason, _redact(detail), earliest)     # billing and a self-set limit need the owner


def stop_for(e: ApiFailure, window: Window, ledger: Ledger) -> Exception:
    """The stop that a failed request calls for."""
    why = classify(e.status, e.etype, e.code, e.message) or ("service" if e.ambiguous else None)
    if why is None:
        return Failed(_redact(str(e)))
    return checkpoint_for(why, e.message, window, ledger.grant_seen(window), e.retry_after)


# --------------------------------------------------------------------------- #
# Message Batches                                                             #
# --------------------------------------------------------------------------- #


def _user_env(name: str) -> Optional[str]:
    """A variable of the Windows user environment, for a process started before it was set."""
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as k:
            return winreg.QueryValueEx(k, name)[0]
    except (ImportError, OSError):
        return None


def auth_headers() -> Dict[str, str]:
    """The key in KEY_VAR if it is set, otherwise a fresh access token of the owner's CLI sign-in. Either
    one stays in memory: it is never printed, stored or put into a message."""
    k = (os.environ.get(KEY_VAR) or _user_env(KEY_VAR) or "").strip()
    if k:
        if not re.fullmatch(r"[\x21-\x7e]+", k):
            raise Refused(f"{KEY_VAR} holds characters that a header cannot carry")
        return {"x-api-key": k}
    exe = Path(os.environ.get(CLI_VAR) or CLI_PATH)
    if not exe.is_file():
        raise Refused(f"{KEY_VAR} is not set and {exe} does not exist (its path can be set in {CLI_VAR})")
    try:                                          # the CLI renews the token when it is about to expire
        r = subprocess.run([str(exe), "auth", "print-credentials", "--access-token", "--profile", CLI_PROFILE],
                           capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        token = r.stdout.strip() if r.returncode == 0 else ""
    except (OSError, ValueError, subprocess.SubprocessError):
        token = ""
    if not re.fullmatch(r"[\x21-\x7e]+", token):
        raise ApiFailure(401, "authentication_error", f"the CLI sign-in of profile {CLI_PROFILE} is absent or expired; "
                                                      f"sign in again with: ant auth login --profile {CLI_PROFILE}")
    return {"Authorization": f"Bearer {token}", "anthropic-beta": OAUTH_BETA}


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a, **k):          # a redirect would carry the key to another address
        return None


class HttpTransport:
    """The Message Batches REST client, on the standard library: one request per call, no retry, no
    redirect, no proxy. Tested against a local server only; no live call has been made."""

    def __init__(self, organization_id: str, workspace_id: str, base: str = API_BASE, timeout_s: float = 120):
        self._base, self._timeout = base, timeout_s
        self._ids: Dict[str, str] = {}
        self._open = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect()).open
        _, headers = self._call("GET", "/v1/messages/batches?limit=1")
        ids = {"anthropic-organization-id": organization_id, "anthropic-workspace-id": workspace_id}
        for h, want in ids.items():
            if not want or headers.get(h) != want:
                raise Refused(f"the API does not report the {h} named in the owner gate")
        self._ids = ids

    def _call(self, method: str, path: str, body: Optional[dict] = None) -> Tuple[bytes, object]:
        req = urllib.request.Request(self._base + path, method=method,
                                     data=None if body is None else json.dumps(body).encode(),
                                     headers={**auth_headers(), "anthropic-version": API_VERSION,
                                              "content-type": "application/json"})
        try:
            with self._open(req, timeout=self._timeout) as r:
                raw, headers = r.read(), r.headers
        except urllib.error.HTTPError as e:
            try:
                err = json.loads(e.read())["error"]
                etype, msg, code = err.get("type"), err.get("message") or "", (err.get("details") or {}).get("error_code")
            except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError, AttributeError):
                etype, msg, code = None, f"HTTP {e.code} without an error body", None
            ra = e.headers.get("retry-after") or ""
            raise ApiFailure(e.code, etype, msg, code, float(ra) if ra.replace(".", "", 1).isdigit() else None,
                             ambiguous=not 400 <= e.code < 500 or e.code == 408) from None
        except (OSError, http.client.HTTPException) as e:      # no connection, a timeout, a cut reply
            raise ApiFailure(None, "connection", type(e).__name__, ambiguous=True) from None
        if any(headers.get(h, want) != want for h, want in self._ids.items()):
            raise Failed("the credential changed to another organization or workspace")
        return raw, headers

    def _json(self, method: str, path: str, body: Optional[dict] = None) -> dict:
        raw, _ = self._call(method, path, body)
        try:
            return json.loads(raw)
        except ValueError:
            raise ApiFailure(200, "bad_reply", "the reply is not JSON", ambiguous=True) from None

    def create(self, requests: List[dict]) -> str:
        return self._json("POST", "/v1/messages/batches", {"requests": requests})["id"]

    def results(self, batch_id: str) -> List[dict]:
        raw, _ = self._call("GET", f"/v1/messages/batches/{batch_id}/results")
        try:
            return [json.loads(line) for line in raw.decode("utf-8").split("\n") if line.strip()]
        except ValueError:
            raise ApiFailure(200, "bad_reply", "the results are not JSON lines", ambiguous=True) from None

    def list_since(self, t: float) -> List[dict]:
        out, after = [], ""
        while True:                                            # newest first
            page = self._json("GET", f"/v1/messages/batches?limit=100{after}")
            for b in page["data"]:
                if _epoch(b["created_at"]) < t:
                    return out
                out.append({"id": b["id"], "status": b["processing_status"], "total": sum(b["request_counts"].values()),
                            "ended": _epoch(b["ended_at"]) if b.get("ended_at") else None})
            if not page.get("has_more"):
                return out
            after = f"&after_id={page['last_id']}"


class MockTransport:
    """Offline stand-in: every batch ends at once with deterministic labels and small usage."""

    def __init__(self):
        self.batches: Dict[str, dict] = {}

    def answer(self, req: dict) -> dict:
        prompt = req["params"]["messages"][0]["content"]
        usage = {"input_tokens": max(1, len(prompt.encode()) // 3), "output_tokens": 5, "service_tier": "batch"}
        return {"custom_id": req["custom_id"], "result": {"type": "succeeded", "message": {
            "model": req["params"]["model"], "stop_reason": "end_turn", "usage": usage,
            "content": [{"type": "text", "text": mock_label(prompt)}]}}}

    def create(self, requests: List[dict]) -> str:
        bid = f"mock_{len(self.batches)}"
        self.batches[bid] = {"id": bid, "status": "ended", "created": _now(), "ended": _now(),
                             "total": len(requests), "results": [self.answer(r) for r in requests]}
        return bid

    def results(self, batch_id: str) -> List[dict]:
        return list(reversed(self.batches[batch_id]["results"]))   # never in request order

    def list_since(self, t: float) -> List[dict]:
        return [{k: v for k, v in b.items() if k != "results"} for b in self.batches.values() if b["created"] >= t]


_TASK_CACHE: Dict[str, str] = {}


def mock_label(prompt: str) -> str:
    if not _TASK_CACHE:
        for d in (BENCH_DESIGN, PILOT_DESIGN):
            for c in waveb.iter_calls(d):
                _TASK_CACHE.setdefault(c["prompt"], c["task"])
    labels = list(waveb.LABEL_SETS[_TASK_CACHE[prompt]])
    return labels[int(hashlib.sha256(prompt.encode()).hexdigest()[:8], 16) % len(labels)]


def make_row(run: str, c: dict, *, attempt: int, pilot: bool, max_tokens: int, raw: str = "",
             finish: Optional[str] = None, err: Optional[str] = None, err_reason: Optional[str] = None,
             usage: Optional[dict] = None, model_echoed: Optional[str] = None, trace: Optional[bool] = None,
             extra: Optional[dict] = None, facts: Optional[dict] = None) -> dict:
    """One log row in the Wave B schema plus the Wave C fields."""
    spec, usage, facts = run_spec(run), usage or {}, facts or {}
    refusal = finish == "refusal"
    res = dict(waveb.EMPTY_RES, raw=raw, model_echoed=model_echoed, attempts=1, trace_produced=trace,
               finish_reason="length" if finish == "max_tokens" else finish,
               input_tokens=usage.get("input_tokens"), output_tokens=usage.get("output_tokens"))
    opts = {"num_ctx": 0, "num_predict": max_tokens, "top_p": None, "top_k": None}      # 0: no context limit is sent
    think = False if spec["think_label"] == "off" else spec["think_label"]
    meta = {"wave": WAVE, "run": run, "attempt": attempt, "stop_reason": finish, "refusal": refusal,
            "error_reason": err_reason, "usage": usage or None, "effort": spec["effort"],
            "thinking_param": spec["thinking"], "sampler_control": False, "mock": bool(facts.get("mock")),
            **(extra or {})}
    if refusal:                                   # a decline is not a judgement: no label, never re-issued
        meta.update(parsed_label=None, parsed_label_answerline=None)
    return waveb.build_record(
        key=c["key"], judge=spec["model"], provider="Anthropic", model_requested=spec["model"], digest=None,
        quant=None, c=c, design=c["design"], res=res, err=err, think_req=think, temperature=None, seed=None, opts=opts,
        commit=facts.get("commit") or "unknown", dry_run=pilot, cond=condition(spec),
        git={"dirty": facts.get("dirty")}, meta=meta, code_sha=facts.get("code_sha"), sys_prompt="wa",
        registered_arm="NS", roster_sha=facts.get("roster_sha"))


def reconcile(ledger: Ledger, transport) -> None:
    """Settle every intent without a batch id before anything is submitted."""
    chunks = ledger.chunks()
    known = {c.get("batch_id") for c in chunks.values()}
    for cid, c in chunks.items():
        if c["state"] != "intent":
            continue
        for b in transport.list_since(c["ts"] - CLOCK_SLACK_S):
            if b["id"] in known or b["total"] != len(c["ids"]):
                continue
            if b["status"] != "ended":
                raise Checkpoint("reconcile", f"batch {b['id']} may be chunk {cid}; its results are needed to tell",
                                 _now() + RECONCILE_WAIT_S)
            if {r["custom_id"] for r in transport.results(b["id"])} == set(c["ids"]):
                ledger.add("submitted", cid, batch_id=b["id"], adopted=True)
                known.add(b["id"])
                break
        else:
            if _now() < c["ts"] + RECONCILE_WAIT_S:
                raise Checkpoint("reconcile", f"chunk {cid} has no batch id yet", c["ts"] + RECONCILE_WAIT_S)
            ledger.add("void", cid, why="not in the server's batch list")


def collect(cid: str, ended: Optional[float], ledger: Ledger, transport, root: Path, window: Window,
            facts: dict) -> Optional[Checkpoint]:
    """Append every result of one ended chunk, matched by custom_id. Returns the checkpoint that
    its errors call for, if any; raises Failed on anything that concerns more than one run and that
    waiting does not fix."""
    c = ledger.chunks()[cid]
    run, limit = c["run"], c["max_tokens"]
    spec = run_spec(run)
    facts = dict(facts, code_sha=c["code_sha256"], commit=c["runner_commit"])    # of the code that issued the calls
    calls = {x["key"]: x for x in planned(run, c["pilot"])}
    path = row_path(root, run, c["pilot"])
    have = {r["custom_id"] for r in _load(path)}
    results = transport.results(c["batch_id"])
    got = [r["custom_id"] for r in results]
    if len(got) != len(set(got)) or set(got) != set(c["ids"]):
        raise Failed(f"batch {c['batch_id']}: its custom_ids are not those of chunk {cid}; nothing was recorded")
    total, stop, canceled, rejected, wrong_model, new = 0.0, None, False, None, None, []
    for r in results:
        call, res = calls[c["ids"][r["custom_id"]]], r["result"]
        extra = {"custom_id": r["custom_id"], "batch_id": c["batch_id"], "chunk_id": cid}
        kw = dict(attempt=int(r["custom_id"].rsplit("_", 1)[1]), pilot=c["pilot"], max_tokens=limit,
                  facts=facts)
        if res["type"] == "succeeded":
            m = res["message"]
            usd = actual_usd(run, m.get("usage"), call["prompt"], limit)
            blocks = m.get("content") or []
            other = m.get("model") != spec["model"]     # paid for, but not a judgement of this judge
            if other:
                wrong_model = str(m.get("model"))
            row = make_row(run, call, raw="".join(b["text"] for b in blocks if b["type"] == "text").strip(),
                           finish=m.get("stop_reason"), usage=m.get("usage"), model_echoed=m.get("model"),
                           trace=any(b["type"] in ("thinking", "redacted_thinking") for b in blocks),
                           err=f"answered by model {wrong_model}" if other else None,
                           err_reason="wrong_model" if other else None,
                           extra=dict(extra, cost_usd=usd, stop_details=m.get("stop_details")), **kw)
        else:                                     # errored, canceled, expired: documented as not billed
            usd = 0.0
            e = ((res.get("error") or {}).get("error") or {}) if res["type"] == "errored" else {}
            msg = e.get("message") or res["type"]
            why = (classify(None, e.get("type"), (e.get("details") or {}).get("error_code"), msg) or "rejected"
                   if res["type"] == "errored" else res["type"])
            row = make_row(run, call, err=_redact(f"{res['type']} {e.get('type')}: {msg}"), err_reason=why,
                           extra=dict(extra, cost_usd=usd), **kw)
            if why in HOLDING:
                stop = (why, msg) if stop is None or stop[0] == "service" else stop
            elif why == "rejected":
                rejected = rejected or _redact(f"{e.get('type')}: {msg}")
            elif why == "canceled":
                canceled = True
        total += usd
        if r["custom_id"] not in have:
            new.append(row)
    _append(new, path)
    if rejected:                                  # this run is held; the others continue
        ledger.note(run, "rejected", rejected)
    ledger.add("collected", cid, actual_usd=total, ended=ended or _now())
    if total > c["worst_usd"] + 1e-9:
        raise Failed(f"chunk {cid} cost {total:.4f} USD, above its worst case {c['worst_usd']:.4f}: the bound is wrong")
    if wrong_model:
        raise Failed(f"{run}: the server answered with model {wrong_model!r}, not {spec['model']!r}")
    if canceled:
        raise Failed(f"{run}: batch {c['batch_id']} was canceled, and not by this runner")
    return checkpoint_for(stop[0], stop[1], window, ledger.grant_seen(window)) if stop else None


def room(run: str, calls: List[dict], limit: int, ledger: Ledger, window: Window) -> List[dict]:
    """The longest prefix of the calls whose worst case fits under the cap; empty if that is less
    than one block."""
    left, n = window.cap - ledger.committed_usd(window)["total"], 0
    for c in calls:
        left -= worst_usd(run, c["prompt"], limit)
        if left < 0:
            break
        n += 1
    return calls[:n] if n >= min(MIN_CHUNK, len(calls)) else []


def assert_open(window: Window) -> None:
    """Time rules of a submission."""
    now = _now()
    if now >= _epoch(ROSTER["stop_instant"]):
        raise Checkpoint("stop_instant", "data collection has ended")
    if now >= window.expires:
        raise Checkpoint("window_expired", "the credit window has ended; read the new grant's dates on the Billing "
                                           "page and pass them as the next window")
    if now < window.start:
        raise Checkpoint("window_not_started", "the credit window has not started", window.start)
    if now >= window.expires - MARGIN_H * 3600:
        raise Checkpoint("window_margin", f"less than {MARGIN_H:g} h before the credits expire", window.expires)


def submit(run: str, pilot: bool, calls: List[dict], limit: int, ledger: Ledger, transport, window: Window,
           facts: dict) -> str:
    assert_open(window)
    worst = sum(worst_usd(run, c["prompt"], limit) for c in calls)
    if ledger.committed_usd(window)["total"] + worst > window.cap + 1e-9:
        raise Failed("a chunk above the cap reached the submission step")
    ids = {custom_id(run, c["key"], c["attempt"]): c["key"] for c in calls}
    cid = f"{'p' if pilot else 'b'}{len(ledger.chunks()):05d}"
    ledger.add("intent", cid, run=run, pilot=pilot, ids=ids, worst_usd=worst, max_tokens=limit,
               code_sha256=facts.get("code_sha"), runner_commit=facts.get("commit"))      # before the request
    try:
        bid = transport.create([{"custom_id": i, "params": request_params(run_spec(run), c["prompt"], limit)}
                                for i, c in zip(ids, calls)])
    except ApiFailure as e:
        if e.ambiguous:
            raise Checkpoint("reconcile", _redact(f"no clear answer to the create request ({e})"),
                             _now() + RECONCILE_WAIT_S) from None
        ledger.add("void", cid, why=_redact(str(e)))
        raise stop_for(e, window, ledger) from None
    ledger.add("submitted", cid, batch_id=bid)                                         # before the first poll
    return cid


def may_start(run: str, todo: List[dict], root: Path, ledger: Ledger, window: Window) -> Optional[str]:
    """Why a benchmark run may not start in this window, or None. Only cost and time count: the
    projected cost must fit in what is left after the calls in flight, at their projected cost,
    and a secondary run needs SECONDARY_MIN_H of submission time, which ends MARGIN_H before the
    window or at the stop instant, whichever is earlier."""
    if any(c["run"] == run and not c["pilot"] and c["state"] != "void" for c in ledger.chunks().values()):
        return None                               # it has started: it continues, in later windows too
    left = window.cap - ledger.committed_usd(window)["spent"]
    for c in ledger.open_chunks().values():
        prompts = {x["key"]: x["prompt"] for x in planned(c["run"], c["pilot"])}
        left -= (c["worst_usd"] if c["pilot"] else
                 min(c["worst_usd"], projected_usd(c["run"], [prompts[k] for k in c["ids"].values()], root)))
    need = projected_usd(run, [c["prompt"] for c in todo], root)
    if need > left:
        return f"cost: projected {need:.2f} USD, left {left:.2f} USD"
    last = min(window.expires - MARGIN_H * 3600, _epoch(ROSTER["stop_instant"]))
    if run_spec(run)["arm"] == "secondary" and _now() > last - SECONDARY_MIN_H * 3600:
        return f"time: less than {SECONDARY_MIN_H:g} h of submission time is left"
    return None


def fill(runs: List[str], pilot: bool, root: Path, ledger: Ledger, transport, window: Window,
         facts: dict) -> Dict[str, str]:
    """Submit chunks in run order until the cap is reserved or nothing is left. Returns the runs
    that may not start, with the reason. A run never overtakes an earlier one that has calls left."""
    held: Dict[str, str] = {}
    for run in runs:
        if ledger.rejected(run):
            continue
        if not pilot and not pilot_verdict(run, root)["admitted"]:
            continue
        todo = progress(run, root, pilot)["todo"]
        if not todo:
            continue
        assert_resumable(root)
        assert_open(window)
        why = None if pilot else may_start(run, todo, root, ledger, window)
        if why:
            held[run] = why
            ledger.note(run, "waiting", why)
            continue
        limit = output_limit(run, root, pilot)
        while todo:
            chunk = room(run, todo[:run_spec(run)["chunk_calls"]], limit, ledger, window)
            if not chunk:
                if not ledger.open_chunks():
                    com = ledger.committed_usd(window)
                    raise Checkpoint("spend_cap", f"{com['spent']:.2f} USD are spent and the next block does not fit "
                                                  f"under the cap of {window.cap:.2f} USD", window.expires)
                return held                       # room comes back when a batch is collected
            submit(run, pilot, chunk, limit, ledger, transport, window, facts)
            todo = todo[len(chunk):]
    return held


def run_batches(runs: List[str], *, root: Path, transport, window: Window, pilot: bool = False,
                facts: Optional[dict] = None, max_idle_s: float = 25 * 3600, poll_s: float = 30,
                sleep: Callable[[float], None] = time.sleep) -> dict:
    """Settle what is unsettled, then keep the cap filled with chunks, in run order, until every
    run is finished or a stop rule applies. After a stop rule, only what is in flight is collected."""
    root, facts = Path(root), facts or {}
    runs, ledger = [r for r in run_order() if r in runs], Ledger(root)
    stop: Optional[Exception] = None
    held: Dict[str, str] = {}
    settled, failures, last = False, 0, _now()
    ledger.register(window)
    while True:
        _beat(root, "pilot" if pilot else "benchmark", ledger, window)
        try:                                      # free read requests; repeating them costs nothing
            if not settled:
                reconcile(ledger, transport)
                settled = True
            opened = {i: c for i, c in ledger.open_chunks().items() if c["state"] == "submitted"}
            if opened:
                info = {b["id"]: b for b in transport.list_since(
                    min(c["ts"] for c in opened.values()) - CLOCK_SLACK_S)}
                for cid, c in opened.items():
                    b = info.get(c["batch_id"])
                    if b is None and _now() > c["ts"] + RECONCILE_WAIT_S:
                        raise Failed(f"batch {c['batch_id']} is not in the batch list of this workspace")
                    if b and b["status"] == "ended":
                        stop = collect(cid, b["ended"], ledger, transport, root, window, facts) or stop
                        last = _now()
            failures = 0
        except ApiFailure as e:
            failures += 1
            out = stop_for(e, window, ledger)
            if isinstance(out, Failed) or out.reason in ("auth", "permission") or failures >= MAX_READ_FAILURES:
                raise out from None
            sleep(max(poll_s, e.retry_after or 0))
            continue
        if stop is None:
            try:
                held = fill(runs, pilot, root, ledger, transport, window, facts)
            except (Checkpoint, Refused) as e:
                stop = e
        if not any(c["state"] == "submitted" for c in ledger.open_chunks().values()):
            break
        if _now() - last >= max_idle_s:
            raise Checkpoint("in_flight", f"no batch has ended for {max_idle_s / 60:.0f} min; run again to collect")
        sleep(poll_s)
    if stop:
        raise stop
    rejected = [r for r in runs if ledger.rejected(r)]
    left = [r for r in runs if r not in held and r not in rejected and progress(r, root, pilot)["todo"]
            and (pilot or pilot_verdict(r, root)["admitted"])]
    if left:                                      # cannot happen: fill either submits or stops
        raise Failed(f"calls are left without a reason: {left}")
    if held:
        raise Checkpoint("not_started", "; ".join(f"{r}: {w}" for r, w in held.items()), window.expires)
    return {"runs": {r: {k: v for k, v in progress(r, root, pilot).items() if k != "todo"} for r in runs},
            "rejected": rejected, "usd": ledger.committed_usd(window)}


# --------------------------------------------------------------------------- #
# Cost of a reproduction                                                      #
# --------------------------------------------------------------------------- #


def reproduction_cost(root: Path) -> dict:
    """Measured tokens of every logged request at the frozen list prices. First attempts of the
    benchmark, pilots and repeated attempts are separate; requests that failed carry no tokens."""
    fields = ("input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
    lines, m = [], ROSTER["prices"]["batch_multiplier"]
    for run in run_order():
        groups: Dict[str, List[dict]] = {"benchmark": [], "benchmark retries": [], "pilot": [], "pilot retries": []}
        for pilot in (False, True):
            for r in _load(row_path(root, run, pilot)):
                groups[("pilot" if pilot else "benchmark") + (" retries" if r["attempt"] else "")].append(r)
        for part, rows in groups.items():
            if not rows:
                continue
            tok = {f: sum((r["usage"] or {}).get(f) or 0 for r in rows) for f in fields}
            p = price(run)
            std = sum(tok[f] * p[k] for f, k in zip(fields, ("input", "output", "cache_write_5m", "cache_read"))) / 1e6
            lines.append({"run": run, "arm": run_spec(run)["arm"], "part": part, "calls": len(rows),
                          "calls_without_usage": sum(not r["usage"] for r in rows), **tok,
                          "usd_batch": round(std * m, 4), "usd_standard": round(std, 4)})
    total = {k: round(sum(x[k] for x in lines), 4) for k in ("calls", *fields, "usd_batch", "usd_standard")}
    return {"note": "List prices of the measured tokens, for a reproduction. The study itself was paid with the free "
                    "monthly API credit of a Claude plan. Inference restricted to the United States costs 1.1 times "
                    "as much.", "prices": ROSTER["prices"], "lines": lines, "total": total}


def write_reproduction_cost(root: Path, out_dir: Path) -> None:
    c = reproduction_cost(root)
    if not c["lines"]:
        return
    (out_dir / "REPRODUCTION_COST.json").write_text(json.dumps(c, indent=1) + "\n", encoding="utf-8")
    md = ["# Cost of reproducing Wave C", "", c["note"] + f" Prices: {c['prices']['source']}, read "
          f"{c['prices']['date_read']}.", "",
          "| Run | Part | Calls | Input tokens | Output tokens | Batch price | Standard price |", "|---|---|---|---|---|---|---|"]
    for x in [*c["lines"], dict(c["total"], run="Total", part="")]:
        md.append(f"| {x['run']} | {x['part']} | {x['calls']:,} | {x['input_tokens']:,} | {x['output_tokens']:,} | "
                  f"${x['usd_batch']:.2f} | ${x['usd_standard']:.2f} |")
    (out_dir / "REPRODUCTION_COST.md").write_text("\n".join(md) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- #
# Gates                                                                       #
# --------------------------------------------------------------------------- #


def frozen_hashes() -> dict:
    return {"waveB_hashes_json": waveb._sha_text(waveb.HASHES_PATH), "roster": waveb._sha_text(ROSTER_PATH),
            "code": {f: waveb._sha_text(_REPO / f) for f in CODE_FILES}}


def write_hashes() -> dict:
    h = frozen_hashes()
    HASHES_PATH.write_text(json.dumps(h, indent=1) + "\n", encoding="utf-8", newline="\n")
    return h


def assert_frozen() -> None:
    try:
        waveb.assert_frozen()
    except RuntimeError as e:
        raise Refused(str(e)) from None
    want, here = json.loads(HASHES_PATH.read_text(encoding="utf-8")), frozen_hashes()
    bad = sorted(k for k in set(want) | set(here) if want.get(k) != here.get(k))
    if bad:
        raise Refused(f"Wave C hashes differ from {HASHES_PATH.name} in: {bad}")


def git_state() -> dict:
    def git(*a):
        return subprocess.run(["git", "-C", str(_REPO), *a], capture_output=True, text=True)
    head = git("rev-parse", "HEAD")
    if head.returncode != 0:
        return {"commit": None, "dirty": None}
    st = git("status", "--porcelain", "--untracked-files=all", "--", ".", ":(exclude)data/results_waveC",
             ":(exclude)docs/wave_c/REPRODUCTION_COST.*")
    return {"commit": head.stdout.strip(), "dirty": bool(st.stdout.strip())}


GATE_FACTS = {"api_credit_claimed": True, "auto_reload_off": True, "purchased_balance_usd": 0,
              "payment_method_on_file": False}


def read_gate(root: Path) -> dict:
    p = Path(root) / "OWNER_GATE.json"
    if not p.exists():
        raise Refused(f"{p} is missing: the owner has not approved this run")
    try:
        g = json.loads(p.read_text(encoding="utf-8-sig"))     # a Windows editor may write a byte order mark
    except ValueError:
        g = None
    if not isinstance(g, dict):
        raise Refused(f"{p} is not a JSON object in UTF-8")
    return g


def assert_owner_gate(root: Path, pilot: bool) -> Tuple[dict, List[str]]:
    """OWNER_GATE.json is written by hand after the owner's yes; the runner only reads it. `pilots`
    and `benchmarks` map each of the six runs to "approve" or "decline". `later_declines` lists
    {"run", "date", "reason": "account" or "cost"} for benchmarks declined after their approval.
    Returns the gate and the approved runs of this stage."""
    g = read_gate(root)
    for k, v in GATE_FACTS.items():
        if g.get(k) != v or isinstance(g.get(k), bool) != isinstance(v, bool):
            raise Refused(f"the owner gate does not confirm {k} = {json.dumps(v)}")
    for k in ("organization_id", "workspace_id"):
        if not g.get(k):
            raise Refused(f"the owner gate names no {k}")
    stage = "pilots" if pilot else "benchmarks"
    d = g.get(stage) or {}
    if sorted(d) != sorted(ROSTER["runs"]) or not set(d.values()) <= {"approve", "decline"}:
        raise Refused(f"the owner gate does not approve or decline each of the six {stage}")
    runs = [r for r in run_order() if d[r] == "approve"]
    if not pilot:
        for x in g.get("later_declines", []):
            if x.get("run") not in runs or x.get("reason") not in ("account", "cost") or not x.get("date"):
                raise Refused("a later decline needs an approved run, a date and the reason account or cost")
        runs = [r for r in runs if r not in {x["run"] for x in g.get("later_declines", [])}]
    if not runs:
        raise Refused(f"the owner gate approves none of the {stage}")
    return g, runs


def fix_decisions(root: Path, gate: dict) -> None:
    """The first live command, a pilot, stores the owner's benchmark decisions before any call, so that
    they cannot depend on an answer. Later commands must find them unchanged."""
    p = Path(root) / "DECISIONS.json"
    if p.exists():
        if json.loads(p.read_text(encoding="utf-8"))["benchmarks"] != gate["benchmarks"]:
            raise Refused(f"the benchmark decisions differ from {p}; use later_declines")
        return
    _append([{"benchmarks": gate["benchmarks"], "ts": _iso(_now())}], p)


def decisions(root: Path) -> dict:
    """The owner's stored decisions, and the later declines with their dates and reasons."""
    p = Path(root) / "DECISIONS.json"
    if not p.exists():
        return {"decisions": {}, "later_declines": []}
    g = read_gate(root) if (Path(root) / "OWNER_GATE.json").exists() else {}
    return {"decisions": json.loads(p.read_text(encoding="utf-8"))["benchmarks"],
            "later_declines": g.get("later_declines", [])}


def declined(root: Path) -> List[str]:
    """Runs whose benchmark the owner declined, at first or later."""
    d = decisions(root)
    return [r for r, v in d["decisions"].items() if v == "decline"] + [x["run"] for x in d["later_declines"]]


def assert_pilots(runs: List[str], root: Path, pilot: bool) -> None:
    """The pilots of all runs of the benchmark are finished, or their requests were rejected, before its
    first call."""
    missing = [] if pilot else [r for r in runs if pilot_verdict(r, root) is None and not Ledger(root).rejected(r)]
    if missing:
        raise Refused(f"no finished pilot: {', '.join(missing)}")


def assert_no_mock_rows(root: Path) -> None:
    for d in ("raw", "pilot"):
        for p in (Path(root) / d).glob("*.jsonl"):
            if any(r.get("mock") for r in _load(p)):
                raise Refused(f"{p} holds mock rows")


def live_gates(root: Path) -> Tuple[dict, Dict[bool, List[str]], dict]:
    """Every check before the first live request. Returns the owner gate, the approved runs of each
    stage (True: pilots) and the row facts."""
    assert_frozen()
    g = git_state()
    if g["commit"] is None or g["dirty"]:
        raise Refused("a live run needs a clean checkout of the tagged commit")
    tag = waveb.public_tag_commit(PREREG_TAG)
    if tag is None:                               # the two cases cannot be told apart, and no call is issued in either
        raise Checkpoint("tag_not_seen", f"GitHub is unreachable or {PREREG_TAG} is not public", _now() + HOLD_S)
    if tag != g["commit"]:
        raise Refused(f"commit {g['commit'][:12]} does not carry {PREREG_TAG} in the public repository "
                      f"github.com/{waveb.PUBLIC_REPO}")
    assert_no_mock_rows(root)
    approved = {}
    for pilot in (True, False):                   # both for every command: see fix_decisions
        gate, approved[pilot] = assert_owner_gate(root, pilot)
    return gate, approved, dict(
        g, code_sha=code_id(), roster_sha=waveb._sha_text(ROSTER_PATH), mock=False)


class OneRunner:
    """An operating-system lock on wavec.lock. It ends with the process that holds it, so a crash, a
    reboot or a reused process id leaves nothing to clean up."""

    def __init__(self, root: Path):
        self.path = Path(root) / "wavec.lock"

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fd = os.open(self.path, os.O_RDWR | os.O_CREAT)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(self.fd, msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            os.close(self.fd)
            raise Refused(f"another run is active: it holds {self.path}") from None
        return self

    def __exit__(self, *exc):
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(self.fd, msvcrt.LK_UNLCK, 1)
        os.close(self.fd)


# --------------------------------------------------------------------------- #
# Analysis                                                                    #
# --------------------------------------------------------------------------- #


def label(run: str) -> str:
    spec = run_spec(run)
    return (f"Exploratory (Wave C, {run}, effort {spec['effort']}, thinking "
            f"{'off' if spec['think_label'] == 'off' else 'allowed'}, provider-default sampling)")


def run_status(root: Path) -> dict:
    """For every run of the roster: complete, incomplete or not run, with the reason and all stored notes."""
    out, d, ledger = {}, decisions(root), Ledger(root)
    later = {x["run"]: x for x in d["later_declines"]}
    for r in run_order():
        n, v, notes = progress(r, root), pilot_verdict(r, root), ledger.notes(r)
        if d["decisions"].get(r) == "decline":
            why = "declined by the owner before the first call"
        elif r in later:
            why = f"declined by the owner on {later[r]['date']} for a reason of {later[r]['reason']}"
        elif ledger.rejected(r):
            why = "the provider rejected its requests: " + [e for e in notes if e["kind"] == "rejected"][-1]["why"]
        elif v and not v["admitted"]:
            why = (f"not admitted: {v['usable']} of {v['of']} pilot calls usable, {v['thinking_leaks']} unexpected "
                   "thinking blocks")
        else:
            # a run that never started has a reason from before the end of data collection
            use = notes if n["done"] else [e for e in notes if e["ts"] < _epoch(ROSTER["stop_instant"])]
            why = use[-1]["why"] if use else "no command reached it"
        status = "complete" if n["done"] == n["planned"] else "incomplete" if n["done"] else "not run"
        out[r] = {"status": status, "answered": n["done"], "planned": n["planned"],
                  "notes": [dict(e, ts=_iso(e["ts"])) for e in notes]}
        if status != "complete":
            head = "not run" if status == "not run" else f"incomplete, {n['done']} of {n['planned']} calls answered"
            out[r].update(reason=why, sentence=f"{label(r)}: {head}. Reason: {why.rstrip('.')}.")
    return out


def analyse(records: List[dict], n_boot: Optional[int] = None) -> dict:
    """Descriptive estimates per run and task from the frozen Wave B estimators. No p-value, no
    verdict, no mean over runs, since they do not share one configuration. Only the support floor
    withholds an estimate; a low JSS across repeats is a part of DeltaJSS, so it is flagged."""
    import numpy as np
    from src import waveb_analysis as wa
    if any(r.get("wave") != WAVE or r["dry_run"] for r in records):
        raise ValueError("only Wave C benchmark rows can be analysed")
    items, groups = wa.s120_items(), wa.source_groups()
    ok: Dict[tuple, dict] = {}
    for r in records:
        if r["error"] is None:
            ok.setdefault((r["run"], r["call_key"]), r)
    W = wa.draw_weights(np.random.default_rng(wa.SEED), items, "source", groups, n_boot or wa.N_BOOT)
    out = {"role": "Wave C: exploratory, descriptive; no verdict; does not count toward any Wave B hypothesis or "
                   "decision D7", "mock": any(r.get("mock") for r in records), "cells": {}, "sentences": []}
    for name in [n for n in run_order() if any(k[0] == n for k in ok)]:
        spec, cond = run_spec(name), condition(run_spec(name))
        mine = [r for k, r in ok.items() if k[0] == name]
        kept, _ = wa.remove_thinking_leaks([r for r in mine if not r["refusal"]])
        cells = {f: wa.build_cells(kept, items, f, BENCH_DESIGN) for f in ("parsed_label", "parsed_label_answerline")}
        kept_keys = {r["call_key"] for r in kept}
        for t in waveb.TASKS:
            rows, plan = [r for r in mine if r["task"] == t], [c for c in planned(name) if c["task"] == t]
            cell, cell_al = (cells[f].get((spec["model"], cond, t), {}) for f in cells)
            a = wa.cell_arrays(cell, t, items[t])
            st = wa.cell_stats(a)
            refused = {r["item_id"] for r in rows if r["refusal"]}
            row = {"condition": cond, "included": st["n_clusters"] >= wa.SUPPORT_FLOOR, "n_items": len(items[t]),
                   "n_clusters": st["n_clusters"], "items_lost": len(items[t]) - st["n_clusters"],
                   "items_with_refusal": len(refused),
                   "items_with_missing_call": len({c["item_id"] for c in plan if (name, c["key"]) not in ok}),
                   "items_with_removed_call": len({r["item_id"] for r in rows if r["call_key"] not in kept_keys
                                                   and not r["refusal"]}),
                   "calls_truncated": sum(bool(r["truncated"]) for r in rows),
                   "calls_unclear": sum(r["parsed_label"] == waveb.UNCLEAR for r in rows),
                   "share_with_thinking_block": sum(bool(r["trace_produced"]) for r in rows) / len(rows) if rows else None}
            who = label(name)
            if row["included"]:
                rep = wa.STATS["delta"](a, W[t])
                lo, hi = wa.q(rep, 0.025), wa.q(rep, 0.975)
                row.update(jss_para=st["jss_para"], jss_rep=st["jss_rep"], delta=st["delta"], ci95=[lo, hi],
                           jss_rep_below_bar=st["jss_rep"] < wa.READ_BAR,
                           delta_answer_line=wa.point(wa.cell_arrays(cell_al, t, items[t]), "delta"),
                           delta_drop_unclear=wa.point(wa.cell_arrays(cell, t, items[t], "drop"), "delta"))
                text = (f"{who}: the position-balanced DeltaJSS on {t} is {st['delta']:.3f} [{lo:.3f}, {hi:.3f}] (95% "
                        "percentile interval, items resampled by source record, judge fixed); this is not a test, "
                        "carries no verdict and does not count toward decision D7.")
                if row["jss_rep_below_bar"]:
                    text += f" JSS across repeats is {st['jss_rep']:.3f}, below {wa.READ_BAR:.2f}."
            else:
                text = f"{who}: no estimate on {t} ({st['n_clusters']} complete items, fewer than {wa.SUPPORT_FLOOR})."
            out["sentences"].append(text)
            out["cells"][f"{name}:{t}"] = row
    return out


# --------------------------------------------------------------------------- #
# Command line                                                                #
# --------------------------------------------------------------------------- #


def _print_estimate() -> None:
    a = ASSUMED_OUTPUT
    print("Offline estimate. Input: Wave A counts of claude-opus-4-7 on the same prompts plus 10%, or 0.59 tokens per "
          "byte plus 10% where no count exists; the tokenizers of these models were not queried.")
    print(f"Expected case: assumed output of {a['off']} tokens per call with thinking off, {a['low']} at low effort and "
          f"{a['medium']} at medium effort. These are assumptions; the pilots measure them.")
    print("Worst case: one token per input byte and the full output limit on every call, "
          "times 1.1 for inference restricted to the US. The cap reserves this.")
    print(f"{'run':28}{'calls':>6}{'input est':>11}{'expected $':>12}{'(standard)':>12}{'worst $':>9}"
          f"{'worst, 2048 limit':>19}{'pilot worst $':>15}")
    rows = estimate()
    for r in [*rows, {k: sum(x[k] for x in rows) for k in rows[0] if k != "run"} | {"run": "total"}]:
        print(f"{r['run']:28}{r['calls']:>6}{r['input_est']:>11,}{r['expected_batch']:>12.2f}{r['expected_standard']:>12.2f}"
              f"{r['worst_batch']:>9.2f}{r['worst_batch_short']:>19.2f}{r['pilot_worst']:>15.2f}")


def _environment() -> str:
    """The interpreter of a live run is also the one of the analysis, so it needs numpy."""
    try:
        import numpy
    except ImportError:
        raise Refused(f"{sys.executable} has no numpy; use the environment of the Wave B runs") from None
    return f"python {sys.version.split()[0]}, numpy {numpy.__version__}, {sys.executable}"


def _run(a, root: Path) -> int:
    """One stage, or with --all the pilots and then the benchmarks."""
    stages = [True, False] if a.all else [a.pilot]
    if not a.mock and not a.yes:
        raise Refused("plan only: pass --yes to issue calls, after the owner's yes")
    if not a.mock and not (a.window_start and a.window_expires):
        raise Refused("--window-start and --window-expires are required: read them on the Billing page")
    with OneRunner(root):
        ledger, runs, pilot, out = Ledger(root), run_order(), stages[0], {}
        _log(f"start: {_environment()}")
        if a.mock:
            used = ledger.windows()
            window = Window(*(used[-1] if used else (_now() - 1, _now() + 30 * 86400)))
        else:
            window = Window(_epoch(a.window_start), _epoch(a.window_expires))
        try:
            if a.mock:
                gate, approved, facts, transport = {}, dict.fromkeys(stages, runs), {"mock": True}, MockTransport()
            else:
                gate, approved, facts = live_gates(root)
                if not a.pilot and not a.all:
                    assert_pilots(approved[False], root, False)
                transport = HttpTransport(gate["organization_id"], gate["workspace_id"])
                fix_decisions(root, gate)
            for pilot in stages:
                runs = approved[pilot]
                if a.all and pilot and all(pilot_verdict(r, root) or ledger.rejected(r) for r in runs):
                    continue                      # a restart goes straight to the benchmark
                assert_pilots(runs, root, pilot)
                out = run_batches(runs, root=root, transport=transport, window=window, pilot=pilot, facts=facts,
                                  max_idle_s=a.max_idle_min * 60, poll_s=0 if a.mock else 30, sleep=time.sleep)
                _log("pilots: " + json.dumps({r: pilot_verdict(r, root) for r in runs}) if pilot else "benchmarks done")
            write_state(root, "finished", pilot=pilot, result=out)
            _log(f"FINISHED: {json.dumps(out)}")
            return EXIT_OK
        except (Checkpoint, ApiFailure, Failed) as e:
            if isinstance(e, ApiFailure):             # the free identity check at start-up failed
                e = stop_for(e, window, ledger)
            if getattr(e, "reason", None) != "not_started":      # those runs have their own notes
                for r in runs:
                    if not finished(r, root) and not ledger.rejected(r):
                        ledger.note(r, "waiting", _redact(str(e)))
            if isinstance(e, Failed):
                write_state(root, "failed", detail=str(e), pilot=pilot, in_flight=len(ledger.open_chunks()))
                raise e from None
            s = write_state(root, "checkpoint", reason=e.reason, detail=e.detail, earliest_resume=_iso(e.earliest),
                            pilot=pilot, remaining={r: len(progress(r, root, pilot)["todo"]) for r in runs},
                            in_flight=len(ledger.open_chunks()), usd=ledger.committed_usd(window))
            _log(f"CHECKPOINT: {json.dumps(s)}")
            return EXIT_CHECKPOINT
        except Refused as e:
            p = state_path(root)
            if not a.mock and not (p.exists() and json.loads(p.read_text(encoding="utf-8"))["status"] == "failed"):
                write_state(root, "refused", detail=str(e), in_flight=len(ledger.open_chunks()))
            raise
        finally:
            write_reproduction_cost(root, root if a.mock else DOCS_DIR)


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description="JudgeSense Wave C runner (exploratory).")
    what = p.add_mutually_exclusive_group(required=True)
    what.add_argument("--estimate", action="store_true", help="calls, tokens and cost per run; offline")
    what.add_argument("--status", action="store_true", help="progress and state; offline")
    what.add_argument("--write-hashes", action="store_true", help="recompute docs/wave_c/hashes.json (before the tag)")
    what.add_argument("--analyse", action="store_true", help="descriptive analysis of the benchmark rows")
    what.add_argument("--pilot", action="store_true", help=f"the {PILOT_CALLS}-call pilot of each approved run")
    what.add_argument("--bench", action="store_true", help="the benchmark of each approved and admitted run, in order")
    what.add_argument("--all", action="store_true", help="the pilots, then the benchmarks; for unattended use")
    p.add_argument("--mock", action="store_true", help="offline run with fake answers; needs --out-dir")
    p.add_argument("--out-dir", default=None)
    p.add_argument("--window-start", help="ISO instant with offset: when the credit was granted")
    p.add_argument("--window-expires", help="ISO instant with offset: when the credit expires (Billing page)")
    p.add_argument("--max-idle-min", type=float, default=1500.0,
                   help="stop waiting when no batch ends for this long (a batch ends within 24 hours)")
    p.add_argument("--yes", action="store_true", help="issue live calls (after the owner's yes for these runs)")
    a = p.parse_args(argv)
    root = Path(a.out_dir) if a.out_dir else RESULTS_DIR
    if a.mock and (not a.out_dir or root.resolve() == RESULTS_DIR.resolve()):
        p.error("--mock needs an --out-dir other than data/results_waveC")
    try:
        if a.estimate:
            _print_estimate()
        elif a.write_hashes:
            print(json.dumps(write_hashes(), indent=1))
        elif a.status:
            for r in run_order():
                q = {k: v for k, v in progress(r, root).items() if k != "todo"}
                print(f"{r}: pilot {pilot_verdict(r, root)}; benchmark {q}")
            if state_path(root).exists():
                print(state_path(root).read_text(encoding="utf-8"))
        elif a.analyse:
            assert_frozen()
            verdicts = {r: pilot_verdict(r, root) for r in run_order()}
            if Ledger(root).open_chunks():
                raise Refused("a batch is in flight or unsettled; run --bench again to collect it")
            if _now() < _epoch(ROSTER["stop_instant"]) and any(
                    v is None or (v["admitted"] and not finished(r, root)) for r, v in verdicts.items()
                    if r not in declined(root) and not Ledger(root).rejected(r)):
                raise Refused("the wave is not complete and the stop instant has not passed")
            rows = [r for f in sorted((root / "raw").glob("*.jsonl")) for r in _load(f)]
            print(json.dumps(dict(analyse(rows), runs=run_status(root), pilots=verdicts, **decisions(root)), indent=1, default=float))
        else:
            return _run(a, root)
        return EXIT_OK
    except Refused as e:
        print("REFUSED:", e, file=sys.stderr)
        return EXIT_REFUSED
    except Failed as e:
        print("FAILED:", e, file=sys.stderr)
        return EXIT_FAILED


if __name__ == "__main__":
    raise SystemExit(main())
