"""
JudgeSense Wave G: exploratory runs of current OpenAI judges on the Wave B items. A port of src/wavec.py
to the OpenAI Batch API.

Rules: docs/WAVE_G_PREREGISTRATION.md. Runs, prices and queue limits: docs/wave_g/roster.json. Hashes:
docs/wave_g/hashes.json. Output: data/results_waveG/ (raw/, pilot/, BATCHES.ndjson, STATE.json,
HEARTBEAT.json).

Items, templates, issue order, call keys, parsers and log row come from the frozen
src/waveb.py, which is imported and never edited. All calls go through the Batch API
(/v1/chat/completions) and are paid only from the prepaid API credit.

Money rules, all enforced here:
  * A chunk is submitted only if the actual cost of everything collected in the
    credit window, plus the worst case of everything in flight, plus the worst case
    of the chunk, stays within the effective cap, which is fixed at the first live command from the
    credit then left and is at most CAP_USD, less the reserve for other active keys of the organization
    (amendment A1). There is one credit window, pinned in the roster.
  * The estimated prompt tokens of the chunks of one model that are in flight stay within
    QUEUE_SHARE of that model's batch queue limit; a chunk that does not fit waits for a collection.
  * No chunk is submitted within MARGIN_H of the window's expiry or after the stop instant.
  * The intent to submit is on disk before the request, and the batch id before the
    first poll. An intent without a batch id is reconciled against the server's own
    batch list before anything is submitted again. The worst case of an intent that was voided because
    no batch was found stays counted, and a batch that appears later is collected.
  * An exhausted credit, a 429, a service or a sign-in error stops all submissions; what is in flight is
    collected, the hold is stored in the ledger and the process ends with EXIT_CHECKPOINT and a state
    file. A billing error or a spend limit ends it as failed, held until the owner runs --clear-hold.
    A paid request is never retried in a loop.

Unattended use: `--all` runs the pilots and then the benchmarks. It can be started again at any
time; an operating-system lock, which ends with its process, lets one runner work at a time.

The benchmark needs an accepted "pilot_cost_check" in the owner gate; without it the runner stops after the
pilots with the status awaiting_owner, which must not be restarted.

Exit codes: 0 finished or awaiting_owner (STATE.json tells which), 75 checkpoint (run again later), 3 refused by a gate, 4 failed.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import math
import os
import re
import secrets
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from functools import lru_cache, partial
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO))
sys.path.insert(0, str(_REPO / "src"))

from src import waveb  # noqa: E402  (frozen: pinned by docs/wave_b/hashes.json)

WAVE = "G"
DOCS_DIR = _REPO / "docs" / "wave_g"
ROSTER_PATH = DOCS_DIR / "roster.json"
HASHES_PATH = DOCS_DIR / "hashes.json"
RESULTS_DIR = _REPO / "data" / "results_waveG"
PREREG_TAG = "waveG-prereg-A1"
CODE_FILES = ("src/waveg.py",)

BENCH_DESIGN = "S120"
PILOT_DESIGN = "DRY"
PILOT_CALLS = 48                 # the first two blocks of the Wave B DRY design
PILOT_MIN_USABLE = 46            # usable: no error, no refusal, not truncated, a label under the primary parser

CREDIT_HEADROOM = 3.68           # USD of the remaining credit that the effective cap leaves unused
CHECK_AFTER_S = 86400            # the pilot costs are compared this long after the last pilot batch ended, at least
# the provider's figure may exceed the runner's by this factor
CHECK_OVER = 1.05
# how far ahead of this clock the date of a comparison may be
CHECK_SKEW_S = 600
SHORT_FILES_S = 6 * 3600         # result files short of the batch's counts for this long: the absent lines did not run
LOST_AFTER_STOP_S = 30 * 3600    # a lost batch can no longer be at work this long after the stop instant
CAP_USD = 62.0                   # all runs together, pilots included (the credit is 65.68 USD, no card on file)
MARGIN_H = 3.0                   # no submission this close to the expiry of the window
SECONDARY_MIN_H = 1.0            # a secondary run starts only with this much submission time left
PROJECTION_MARGIN = 1.25         # on the cost projected from a pilot
SHORT_LIMIT = 2048               # benchmark output limit of a thinking run whose pilot stayed at or below half of it
MIN_CHUNK = 24                   # one block; a chunk is cut to what the cap allows, but not below this
RECONCILE_WAIT_S = 3600          # an unanswered create may still appear in the batch list for this long
MAX_READ_FAILURES = 20           # in a row, of free read requests (list, results)
HOLD_S = 900                     # pause after a service, sign-in or rate-limit error that names no time
CLOCK_SLACK_S = 86400            # the batch list is read from this long before a chunk, in case the local clock is fast
QUEUE_SHARE = 0.8                # of the batch queue limit of a model
INPUT_OVERHEAD = 64              # message framing tokens, on top of the byte bound
ESTIMATE_MARGIN = 1.10           # on token counts measured with claude-opus-4-7
ESTIMATE_TOKENS_PER_BYTE = 0.59  # largest ratio measured in Wave A on these prompts (0.588), used where no count exists
ESTIMATE_BASE = 40
ASSUMED_OUTPUT = {"off": 10, "low": 300, "medium": 600}   # tokens per call, an assumption and not a measurement

API_BASE = "https://api.openai.com"
ENDPOINT = "/v1/chat/completions"
KEY_VAR = "WAVEG_OPENAI_API_KEY"
TERMINAL = ("completed", "failed", "expired", "cancelled")   # batch states after which nothing changes

EXIT_OK, EXIT_REFUSED, EXIT_FAILED, EXIT_CHECKPOINT = 0, 3, 4, 75
NEEDS_PERSON = ("billing", "spend_limit_own")                # these end the process as failed
# Checkpoints that are stored in the ledger as holds, the most severe first. The others (cap, window,
# in flight, reconcile) are worked out again on every run.
HOLDING = ("credits_exhausted", "auth", "permission", "rate_limit", "service")
SEVERITY = {"credits_exhausted": 4, "auth": 3, "permission": 3, "rate_limit": 2, "service": 1}


class Refused(RuntimeError):
    """A gate is closed; no call was issued."""


class Failed(RuntimeError):
    """Something is wrong that waiting does not fix."""

    reason: Optional[str] = None


class Checkpoint(RuntimeError):
    """A clean stop: run the same command again at or after `earliest` (epoch seconds, None if unknown)."""

    def __init__(self, reason: str, detail: str = "", earliest: Optional[float] = None):
        super().__init__(f"{reason}: {detail}")
        self.reason, self.detail, self.earliest = reason, detail, earliest


class ShortFiles(RuntimeError):
    """The result files of an ended batch hold fewer lines than it counts; its chunk is left for later."""


class ApiFailure(RuntimeError):
    """A failed request, reduced to its fields. `ambiguous` means the server may have accepted it."""

    def __init__(self, status: Optional[int], etype: Optional[str], message: str, code: Optional[str] = None,
                 retry_after: Optional[float] = None, ambiguous: bool = False):
        super().__init__(f"{status} {etype} {code}: {message}")
        self.no_batch = False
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
    s = re.sub(r"sk-[A-Za-z0-9_*.-]+", "sk-[redacted]", str(s))
    s = re.sub(r"Bearer \S+", "Bearer [redacted]", s)
    return re.sub(r"\b(org|proj|user)[-_][A-Za-z0-9]{6,}|[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}", "[id]", s)[:400]


def _log(msg: str) -> None:
    print(f"{datetime.now().astimezone().isoformat(timespec='seconds')} {msg}", flush=True)


# --------------------------------------------------------------------------- #
# Roster, conditions, planned calls                                           #
# --------------------------------------------------------------------------- #

ROSTER = json.loads(ROSTER_PATH.read_text(encoding="utf-8"))


def run_spec(run: str) -> dict:
    if run not in ROSTER["runs"]:
        raise ValueError(f"{run!r} is not a Wave G run ({', '.join(run_order())})")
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
    return "wg_" + hashlib.sha256(f"{run}|{key}".encode()).hexdigest()[:40] + f"_{attempt}"


def request_params(spec: dict, prompt: str, max_tokens: int) -> dict:
    """The exact Chat Completions body of one call. No sampler field is sent."""
    return {"model": spec["model"],
            "messages": [{"role": "developer", "content": waveb.SYSTEM_PROMPTS["wa"]},
                         {"role": "user", "content": prompt}],
            "max_completion_tokens": max_tokens, "reasoning_effort": spec["effort"], "store": False}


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
    """The residency multiplier is reserved in every worst case."""
    return _usd(run, input_bound(prompt), max_tokens, batch) * ROSTER["prices"]["residency_multiplier"]


def actual_usd(run: str, usage: Optional[dict], prompt: str, max_tokens: int) -> float:
    """List price of the returned usage; of the worst case where usage is missing. Cached prompt tokens are not
    discounted, so this is an upper bound. completion_tokens include the reasoning tokens."""
    if not usage or usage.get("prompt_tokens") is None or usage.get("completion_tokens") is None:
        return _usd(run, input_bound(prompt), max_tokens)     # the multiplier is applied to the sum, once
    return _usd(run, usage["prompt_tokens"], usage["completion_tokens"])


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


def input_estimate(c: dict, measured: Dict[tuple, int]) -> int:
    """Estimated prompt tokens of one call: the Wave A count where there is one, else from the bytes,
    plus the margin."""
    n = measured.get((c["task"], c["row_id"], c["arm"]))
    return math.ceil((n if n else len(c["prompt"].encode()) * ESTIMATE_TOKENS_PER_BYTE + ESTIMATE_BASE)
                     * ESTIMATE_MARGIN)


@lru_cache(maxsize=1)
def _measured_cached() -> Dict[tuple, int]:
    return _measured_input()


def estimate() -> List[dict]:
    measured, out, res = _measured_input(), [], ROSTER["prices"]["residency_multiplier"]
    for r in run_order():
        spec, calls = run_spec(r), planned(r)
        est = sum(input_estimate(c, measured) for c in calls)
        bound, limit, n = sum(input_bound(c["prompt"]) for c in calls), spec["max_tokens"], len(calls)
        o = ASSUMED_OUTPUT[spec["think_label"]]
        out.append({"run": r, "calls": n, "input_est": est, "input_bound": bound, "output_assumed": o * n,
                    "output_max": limit * n, "expected_batch": _usd(r, est, o * n),
                    "expected_standard": _usd(r, est, o * n, batch=False), "worst_batch": res * _usd(r, bound, limit * n),
                    "worst_batch_short": res * _usd(r, bound, min(limit, SHORT_LIMIT) * n),
                    "worst_standard": res * _usd(r, bound, limit * n, batch=False),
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
    """The credit window and the cap that holds in it."""

    def __init__(self, start: float, expires: float, cap_usd: float = CAP_USD):
        if not start < expires:
            raise Refused("the credit window ends before it starts")
        if not 0 < cap_usd <= CAP_USD:
            raise Refused(f"cap {cap_usd} USD is outside (0, {CAP_USD}]")
        self.start, self.expires, self.cap = start, expires, cap_usd


class Ledger:
    """BATCHES.ndjson: the credit window, the effective cap, the intent, submitted, void and collected events
    of every chunk, the holds, and the reasons why a run waits or is held, in order."""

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

    def lost(self) -> Dict[str, dict]:
        """Voided intents whose batch may still appear; their worst case stays counted."""
        return {i: c for i, c in self.chunks().items() if c["state"] == "void" and c.get("keep")}

    def kept_usd(self) -> float:
        """Reserves that no collection releases for now: lost chunks, and lines that a batch counted and
        never gave."""
        return sum(worst_of(c) if c["state"] == "void" else held_of(c) for c in self.chunks().values()
                   if (c["state"] == "void" and c.get("keep")) or c["state"] == "collected")

    def short_since(self, chunk_id: str) -> Optional[float]:
        return next((e["ts"] for e in _load(self.path) if e["event"] == "short" and e["chunk"] == chunk_id), None)

    def pending_lost(self) -> Dict[str, dict]:
        """The lost chunks whose batch can still be at work at the provider."""
        return self.lost() if _now() < _epoch(ROSTER["stop_instant"]) + LOST_AFTER_STOP_S else {}

    def holds(self) -> Dict[str, Optional[float]]:
        """The active holds: reason to the instant it ends, None until the owner clears it."""
        out: Dict[str, Optional[float]] = {}
        for e in _load(self.path):
            if e["event"] == "hold":
                old = out.get(e["reason"], 0)
                out[e["reason"]] = None if e["until"] is None or old is None else max(old, e["until"])
            elif e["event"] == "hold_cleared":
                out.pop(e["reason"], None)
        return {r: u for r, u in out.items() if u is None or u > _now()}

    def hold(self, reason: str, until: Optional[float]) -> None:
        _append([{"event": "hold", "reason": reason, "until": until, "ts": _now()}], self.path)
        _log(f"hold {reason} until {_iso(until) or 'the owner clears it'}")

    def cap(self) -> Optional[float]:
        return next((e["effective_cap"] for e in _load(self.path) if e["event"] == "cap"), None)

    def cap_credit(self) -> Optional[float]:
        """The remaining credit stored with the cap at the first live command."""
        return next((e["credit_remaining_usd"] for e in _load(self.path) if e["event"] == "cap"), None)

    def reserve(self) -> float:
        """The largest reserve for other active keys ever stored (amendment A1); it is never lowered."""
        return max((e["reserve_usd"] for e in _load(self.path) if e["event"] == "key_reserve"), default=0.0)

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

    def nonce(self) -> Optional[str]:
        """The random name of this ledger, which every batch carries."""
        return next((e.get("nonce") for e in _load(self.path) if e["event"] == "window"), None)

    def windows(self) -> List[Tuple[float, float]]:
        return [(e["start"], e["expires"]) for e in _load(self.path) if e["event"] == "window"]

    def register(self, w: Window) -> None:
        """Store the dates of the credit window at its first use. There is one window."""
        used = self.windows()
        if used:
            if (w.start, w.expires) not in used:
                start, expires = used[0]
                raise Refused(f"the ledger holds a credit window from {_iso(start)} to {_iso(expires)}; "
                              "there is no second window")
            return
        _append([{"event": "window", "start": w.start, "expires": w.expires, "nonce": secrets.token_hex(8),
                  "ts": _now()}], self.path)

    def committed_usd(self, w: Window) -> dict:
        """Every chunk of the ledger: collected ones at actual cost times the residency multiplier, in case
        residency pricing applies, all others at worst case, which includes it, and the kept reserves. An
        amended price table counts where it gives more."""
        spent, reserved = 0.0, self.kept_usd()
        for c in self.chunks().values():
            if c["state"] == "collected":
                spent += (max(c["actual_usd"], _usd(c["run"], c.get("tokens_in", 0), c.get("tokens_out", 0)))
                          * ROSTER["prices"]["residency_multiplier"])
            elif c["state"] != "void":
                reserved += worst_of(c)
        return {"spent": spent, "reserved": reserved, "total": spent + reserved}


def worst_of(c: dict) -> float:
    """The worst case of a chunk, at the stored or the current prices, whichever is higher."""
    return max(c["worst_usd"], _usd(c["run"], c.get("bound_in", 0), c.get("bound_out", 0))
               * ROSTER["prices"]["residency_multiplier"])


def held_of(c: dict) -> float:
    """The worst case of the lines of a collected chunk that its batch counted and never gave."""
    return max(c.get("held_usd", 0.0), _usd(c["run"], c.get("held_in", 0), c.get("held_out", 0))
               * ROSTER["prices"]["residency_multiplier"])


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
    first: Dict[str, dict] = {}                   # a batch that appeared late can answer a call a second time
    for r in _load(row_path(root, run, True)):
        if r["error"] is None:
            first.setdefault(r["call_key"], r)
    rows = list(first.values())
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
    """Before new calls: a failure lasts until it is cleared."""
    p = state_path(root)
    s = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    if s.get("status") == "failed":
        raise Refused(f"the last run failed ({s.get('detail')}); fix the cause, then remove {p}")


def assert_no_hold(ledger: Ledger) -> None:
    """Before new calls: the holds stored in the ledger, which no later state can erase."""
    holds = ledger.holds()
    owner = sorted(r for r, u in holds.items() if u is None)
    if owner:
        raise Refused(f"held until the owner clears it: {', '.join(owner)} (--clear-hold REASON --yes)")
    if holds:
        r = max(holds, key=lambda x: SEVERITY.get(x, 0))
        raise Checkpoint(r, "a stored hold", holds[r])


def clear_hold(ledger: Ledger, reason: str) -> None:
    """The owner's action. An exhausted credit stays held until the window expires."""
    if reason not in ledger.holds():
        raise Refused(f"there is no active hold {reason!r} (active: {', '.join(ledger.holds()) or 'none'})")
    if reason == "credits_exhausted":
        raise Refused("an exhausted credit cannot be cleared before the window expires")
    _append([{"event": "hold_cleared", "reason": reason, "ts": _now()}], ledger.path)
    _log(f"hold {reason} cleared")


def worse(a: Optional[Exception], b: Optional[Exception]) -> Optional[Exception]:
    """The more severe of two stops: a failure, then by SEVERITY; the first one in a tie."""
    def rank(x):
        return -1 if x is None else 9 if isinstance(x, Failed) else SEVERITY.get(getattr(x, "reason", None), 0)
    return b if rank(b) > rank(a) else a


def record_hold(ledger: Ledger, stop: Exception) -> Exception:
    """Store the hold that a stop calls for, and return the stop."""
    reason = getattr(stop, "reason", None)
    if isinstance(stop, Failed) and reason in NEEDS_PERSON:
        ledger.hold(reason, None)
    elif isinstance(stop, Checkpoint) and reason in HOLDING:
        ledger.hold(reason, stop.earliest)
    return stop


# --------------------------------------------------------------------------- #
# Error classes                                                               #
# --------------------------------------------------------------------------- #


SPEND_CODES = ("organization_spend_limit_exceeded", "project_spend_limit_exceeded",
               "api_key_spend_limit_exceeded", "organization_usage_limit_exceeded")


def classify(status: Optional[int], etype: Optional[str], code: Optional[str], message: str) -> Optional[str]:
    """Reason of an API error; None for a rejected request. Code, status and type decide."""
    m = (message or "").lower()
    if code in ("credit_balance_exhausted", "insufficient_quota") or etype == "insufficient_quota":
        return "credits_exhausted"
    if code in SPEND_CODES:
        return "spend_limit_own"
    if status == 402 or str(etype).startswith("billing_") or str(code).startswith("billing_"):
        return "billing"
    if (status == 429 or code in ("rate_limit_exceeded", "slow_down", "token_limit_exceeded")
            or "enqueued token limit" in m):
        return "rate_limit"
    if status == 401 or code == "invalid_api_key":
        return "auth"
    if status == 403:
        return "permission"
    if (status or 0) >= 500 or etype == "server_error":
        return "service"
    return None


def checkpoint_for(reason: str, detail: str, window: Optional[Window] = None,
                   retry_after: Optional[float] = None) -> Exception:
    """The stop for a reason: a checkpoint, or a failure where a person is needed."""
    if reason in NEEDS_PERSON:
        f = Failed(_redact(f"{reason}: {detail}; this needs the owner"))
        f.reason = reason
        return f
    earliest = _now() + retry_after if retry_after else None
    if reason == "credits_exhausted" and window:
        earliest = window.expires                        # there is one grant, and it has arrived
    elif reason in ("service", "auth", "permission", "rate_limit"):
        earliest = earliest or _now() + HOLD_S
    return Checkpoint(reason, _redact(detail), earliest)


def stop_for(e: ApiFailure, window: Window, ledger: Ledger) -> Exception:
    """The stop that a failed request calls for."""
    why = classify(e.status, e.etype, e.code, e.message) or ("service" if e.ambiguous else None)
    if why is None:
        return Failed(_redact(str(e)))
    return checkpoint_for(why, e.message, window, e.retry_after)


# --------------------------------------------------------------------------- #
# Batch API                                                                   #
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
    """The key in KEY_VAR. It stays in memory: it is never printed, stored or put into a message."""
    k = (os.environ.get(KEY_VAR) or _user_env(KEY_VAR) or "").strip()
    if not k:
        raise Refused(f"{KEY_VAR} is not set")
    if not re.fullmatch(r"[\x21-\x7e]+", k):
        raise Refused(f"{KEY_VAR} holds characters that a header cannot carry")
    return {"Authorization": f"Bearer {k}"}


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a, **k):          # a redirect would carry the key to another address
        return None


def normalise(line: dict) -> dict:
    """One line of a batch output or error file, in the shape that collect reads."""
    resp, err = line.get("response") or {}, line.get("error")
    status, body = resp.get("status_code"), resp.get("body") or {}
    if err:
        code = err.get("code")
        if code in ("batch_expired", "batch_cancelled"):
            res = {"type": "expired" if code == "batch_expired" else "canceled"}
        else:
            res = {"type": "errored", "error": err, "status": status}
    elif status == 200:
        res = {"type": "succeeded", "message": body}
    else:
        res = {"type": "errored", "error": body.get("error") or {}, "status": status}
    return {"custom_id": line["custom_id"], "result": res}


def _batch(b: dict) -> dict:
    """A batch object, reduced to what the runner reads."""
    state = b["status"]
    ended = b.get(f"{state}_at")                             # none while it is not terminal
    return {"id": b["id"], "state": state, "status": "ended" if state in TERMINAL else state,
            "total": (b.get("request_counts") or {}).get("total") or 0, "ended": ended,
            "completed": (b.get("request_counts") or {}).get("completed") or 0,
            "failed": (b.get("request_counts") or {}).get("failed") or 0,
            "metadata": b.get("metadata") or {}, "errors": (b.get("errors") or {}).get("data") or [],
            "output_file_id": b.get("output_file_id"), "error_file_id": b.get("error_file_id")}


class HttpTransport:
    """The Batch API REST client, on the standard library: one request per call, no retry, no
    redirect, no proxy. Tested against a local server only; no live call has been made."""

    nonce: Optional[str] = None                      # of the ledger, set before a batch is created

    def __init__(self, organization_id: str, project_id: str, base: str = API_BASE, timeout_s: float = 120):
        self._base, self._timeout = base, timeout_s
        ids = {"openai-organization": organization_id, "openai-project": project_id}
        self._want, self._ids = ids, {}
        self._open = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect()).open
        _, headers = self._call("GET", "/v1/batches?limit=1")
        for h, want in ids.items():
            if not want or headers.get(h) != want:
                raise Refused(f"the API does not report the {h} named in the owner gate")
        self._ids = ids

    def _call(self, method: str, path: str, data: Optional[bytes] = None,
              content_type: str = "application/json") -> Tuple[bytes, object]:
        req = urllib.request.Request(self._base + path, method=method, data=data,
                                     headers={**auth_headers(), "content-type": content_type})
        try:
            with self._open(req, timeout=self._timeout) as r:
                raw, headers = r.read(), r.headers
        except urllib.error.HTTPError as e:
            if any(e.headers.get(h) not in (None, want) for h, want in self._want.items()):
                raise Failed("the credential changed to another organization or project") from None
            try:
                err = json.loads(e.read())["error"]
                etype, msg, code = err.get("type"), str(err.get("message") or ""), err.get("code")
            except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError, AttributeError):
                etype, msg, code = None, f"HTTP {e.code} without an error body", None
            ra = e.headers.get("retry-after") or ""
            raise ApiFailure(e.code, etype, _redact(msg), code,
                             float(ra) if ra.replace(".", "", 1).isdigit() else None,
                             ambiguous=not 400 <= e.code < 500 or e.code == 408) from None
        except (OSError, http.client.HTTPException) as e:      # no connection, a timeout, a cut reply
            raise ApiFailure(None, "connection", type(e).__name__, ambiguous=True) from None
        if any(headers.get(h) != want for h, want in self._ids.items()):
            raise Failed("the credential changed to another organization or project")
        return raw, headers

    def _json(self, method: str, path: str, data: Optional[bytes] = None,
              content_type: str = "application/json") -> dict:
        raw, _ = self._call(method, path, data, content_type)
        try:
            out = json.loads(raw)
            if not isinstance(out, dict):
                raise ValueError
        except ValueError:
            raise ApiFailure(200, "bad_reply", "the reply is not a JSON object", ambiguous=True) from None
        return out

    def _id(self, reply: dict) -> str:
        if not reply.get("id"):
            raise ApiFailure(200, "bad_reply", "the reply has no id", ambiguous=True)
        return reply["id"]

    def create(self, requests: List[dict], chunk_id: str) -> str:
        """Upload the JSONL file of the chunk, then create its batch."""
        jsonl = "".join(json.dumps({"custom_id": r["custom_id"], "method": "POST", "url": ENDPOINT,
                                    "body": r["body"]}) + "\n" for r in requests).encode()
        b = "waveg-" + os.urandom(16).hex()
        body = (f'--{b}\r\nContent-Disposition: form-data; name="purpose"\r\n\r\nbatch\r\n'
                f'--{b}\r\nContent-Disposition: form-data; name="file"; filename="{chunk_id}.jsonl"\r\n'
                'Content-Type: application/jsonl\r\n\r\n').encode() + jsonl + f"\r\n--{b}--\r\n".encode()
        try:
            file_id = self._id(self._json("POST", "/v1/files", body, f"multipart/form-data; boundary={b}"))
        except ApiFailure as e:
            e.no_batch = True                    # the batch was never asked for
            raise
        return self._id(self._json("POST", "/v1/batches", json.dumps(
            {"input_file_id": file_id, "endpoint": ENDPOINT, "completion_window": "24h",
             "metadata": {"chunk_id": chunk_id, "wave": WAVE, "ledger": self.nonce}}).encode()))

    def status(self, batch_id: str) -> dict:
        return _batch(self._json("GET", f"/v1/batches/{batch_id}"))

    def results(self, batch_id: str) -> List[dict]:
        b, out = self.status(batch_id), []
        for f in (b["output_file_id"], b["error_file_id"]):
            if not f:
                continue
            raw, _ = self._call("GET", f"/v1/files/{f}/content")
            try:
                out += [normalise(json.loads(line)) for line in raw.decode("utf-8").split("\n") if line.strip()]
            except (ValueError, KeyError, TypeError, AttributeError):
                raise ApiFailure(200, "bad_reply", "the results are not JSON lines", ambiguous=True) from None
        return out

    def list_since(self, t: float) -> List[dict]:
        out, after = [], ""
        while True:                                            # newest first
            page = self._json("GET", f"/v1/batches?limit=100{after}")
            try:
                for b in page["data"]:
                    if b["created_at"] < t:
                        return out
                    out.append(_batch(b))
                if not page.get("has_more"):
                    return out
                after = f"&after={page['last_id']}"
            except (KeyError, TypeError, AttributeError) as e:     # a failed free read
                raise ApiFailure(200, "bad_reply", f"malformed batch list ({type(e).__name__}: {e})",
                                 ambiguous=True) from None


class MockTransport:
    """Offline stand-in: every batch ends at once with deterministic labels and small usage."""

    nonce: Optional[str] = None

    def __init__(self):
        self.batches: Dict[str, dict] = {}

    def answer(self, req: dict) -> dict:
        body = req["body"]
        prompt = body["messages"][-1]["content"]
        n = max(1, len(prompt.encode()) // 3)
        usage = {"prompt_tokens": n, "completion_tokens": 5, "total_tokens": n + 5,
                 "prompt_tokens_details": {"cached_tokens": 0},
                 "completion_tokens_details": {"reasoning_tokens": 0}}
        return {"custom_id": req["custom_id"], "result": {"type": "succeeded", "message": {
            "id": "chatcmpl-" + req["custom_id"], "object": "chat.completion", "model": body["model"],
            "system_fingerprint": "fp_mock", "usage": usage,
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": mock_label(prompt), "refusal": None}}]}}}

    def create(self, requests: List[dict], chunk_id: str) -> str:
        bid = f"mock_{len(self.batches):05d}"
        self.batches[bid] = {"id": bid, "state": "completed", "created": _now(), "ended": _now(),
                             "total": len(requests),
                             "metadata": {"chunk_id": chunk_id, "wave": WAVE, "ledger": self.nonce},
                             "errors": [], "results": [self.answer(r) for r in requests]}
        return bid

    def status(self, batch_id: str) -> dict:
        b = {k: v for k, v in self.batches[batch_id].items() if k != "results"}
        return dict(b, status="ended" if b["state"] in TERMINAL else b["state"])

    def results(self, batch_id: str) -> List[dict]:
        return list(reversed(self.batches[batch_id]["results"]))   # never in request order

    def list_since(self, t: float) -> List[dict]:
        return [self.status(i) for i, b in self.batches.items() if b["created"] >= t]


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
    """One log row in the Wave B schema plus the Wave G fields."""
    spec, usage, facts = run_spec(run), usage or {}, facts or {}
    refusal = finish == "refusal"
    res = dict(waveb.EMPTY_RES, raw=raw, model_echoed=model_echoed, attempts=1, trace_produced=trace,
               finish_reason="length" if finish == "max_tokens" else finish,
               input_tokens=usage.get("input_tokens"), output_tokens=usage.get("output_tokens"))
    opts = {"num_ctx": 0, "num_predict": max_tokens, "top_p": None, "top_k": None}      # 0: no context limit is sent
    think = False if spec["think_label"] == "off" else spec["think_label"]
    meta = {"wave": WAVE, "run": run, "attempt": attempt, "stop_reason": finish, "refusal": refusal,
            "error_reason": err_reason, "usage": usage or None, "effort": spec["effort"],
            "reasoning_effort": spec["effort"], "sampler_control": False, "mock": bool(facts.get("mock")),
            **(extra or {})}
    if refusal:                                   # a decline is not a judgement: no label, never re-issued
        meta.update(parsed_label=None, parsed_label_answerline=None)
    return waveb.build_record(
        key=c["key"], judge=spec["model"], provider="OpenAI", model_requested=spec["model"], digest=None,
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
        ids = set(c["ids"])
        for b in transport.list_since(c["ts"] - CLOCK_SLACK_S):
            meta = b["metadata"]                     # total is 0 while a batch is being validated
            if (b["id"] in known or meta.get("chunk_id") != cid or meta.get("wave") != WAVE
                    or meta.get("ledger") != ledger.nonce()
                    or (b["total"] and b["total"] != len(ids))):
                continue
            # a batch in progress is adopted on its metadata; collect then checks its ids
            if b["status"] == "ended" and b["state"] != "failed":   # a failed batch has no results
                got = {r["custom_id"] for r in transport.results(b["id"])}
                if got != ids and not (b["state"] in ("expired", "cancelled") and got <= ids):
                    continue
            ledger.add("submitted", cid, batch_id=b["id"], adopted=True)
            known.add(b["id"])
            break
        else:
            if _now() < c["ts"] + RECONCILE_WAIT_S:
                raise Checkpoint("reconcile", f"chunk {cid} has no batch id yet", c["ts"] + RECONCILE_WAIT_S)
            ledger.add("void", cid, why="not in the server's batch list", keep=True)


def adopt_lost(ledger: Ledger, transport) -> None:
    """A batch of a voided intent that appears after all is collected like any other; until then the
    worst case of the chunk stays counted against the cap."""
    lost = ledger.lost()
    if not lost:
        return
    known = {c.get("batch_id") for c in ledger.chunks().values()}
    for b in transport.list_since(min(c["ts"] for c in lost.values()) - CLOCK_SLACK_S):
        meta = b["metadata"]
        cid = meta.get("chunk_id")
        if (cid in lost and meta.get("wave") == WAVE and meta.get("ledger") == ledger.nonce() and b["id"] not in known
                and (not b["total"] or b["total"] == len(lost[cid]["ids"]))):
            ledger.add("submitted", cid, batch_id=b["id"], adopted=True)
            del lost[cid]


def assert_one_ledger(ledger: Ledger, transport, window: Window) -> None:
    """Every batch of the wave that the provider holds was sent from this ledger, one batch to a chunk, so that
    a second or a reset ledger or a repeated create cannot spend the credit a second time. Free list reads only."""
    chunks, nonce = ledger.chunks(), ledger.nonce()
    seen: Dict[str, str] = {}
    for b in transport.list_since(window.start - CLOCK_SLACK_S):
        meta = b["metadata"]
        if meta.get("wave") != WAVE:
            continue
        cid = meta.get("chunk_id")
        if meta.get("ledger") != nonce or cid not in chunks:
            raise Refused(f"batch {b['id']} of wave {WAVE} is not in this ledger: another ledger has spent on this "
                          f"credit. Restore {ledger.path}; nothing was submitted.")
        c = chunks[cid]
        if c["state"] == "void" and not c.get("keep") and not c.get("batch_id"):
            raise Refused(f"unexpected batch {b['id']} for chunk {cid}, which was believed not created; "
                          f"the owner must inspect it. Nothing was submitted.")
        first = c.get("batch_id") or seen.setdefault(cid, b["id"])
        if b["id"] != first:
            raise Refused(f"chunk {cid} has two batches, {first} and {b['id']}: the credit was spent twice for it; "
                          f"nothing was submitted.")


def collect_pass(ledger: Ledger, transport, root: Path, window: Window, facts: dict) -> None:
    """One pass that collects what has ended, lost chunks included, and submits nothing."""
    try:
        reconcile(ledger, transport)
    except Checkpoint:
        pass                                        # an intent too young to be voided
    adopt_lost(ledger, transport)
    opened = {i: c for i, c in ledger.open_chunks().items() if c["state"] == "submitted"}
    if not opened:
        return
    info = {b["id"]: b for b in transport.list_since(min(c["ts"] for c in opened.values()) - CLOCK_SLACK_S)}
    for cid, c in opened.items():
        b = info.get(c["batch_id"])
        if b and b["status"] == "ended":
            try:
                collect(cid, b["ended"], ledger, transport, root, window, facts)   # its holds are stored
            except ShortFiles:
                pass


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
    have = {(r["custom_id"], r.get("batch_id")) for r in _load(path)}
    batch = transport.status(c["batch_id"])
    if batch["state"] == "failed":                  # refused at validation: nothing ran and nothing is billed
        errs = batch["errors"]
        detail = _redact("; ".join(f"{e.get('code')}: {e.get('message')}" for e in errs) or "no error given")
        whys = [classify(None, e.get("code"), e.get("code"), e.get("message") or "") for e in errs]
        if None in whys:                            # a bad request holds its run, not the wave
            ledger.note(run, "rejected", detail)
        out: Optional[Exception] = None              # the holds are stored before the chunk is closed
        for why in filter(None, whys):
            out = worse(out, record_hold(ledger, checkpoint_for(why, detail, window)))
        ledger.add("void", cid, why=detail, keep=False)   # its calls are open again, same attempt number
        if not errs:
            raise Failed(f"the provider refused the whole submission of chunk {cid}: {detail}")
        if isinstance(out, Failed):
            raise out
        return out
    results = transport.results(c["batch_id"])
    unseen: set = set()                             # lines the batch counts and its files never gave
    if batch["state"] in ("expired", "cancelled"):  # a line that is in neither file did not run
        kind = "expired" if batch["state"] == "expired" else "canceled"
        absent = set(c["ids"]) - {r["custom_id"] for r in results}
        ran = sum(r["result"]["type"] in ("succeeded", "errored") for r in results)
        counted = batch.get("completed", 0) + batch.get("failed", 0)
        if absent and ran < counted:                # the files are not complete yet: read them again later
            since = ledger.short_since(cid)
            if since is None:
                since = _now()
                _append([{"event": "short", "chunk": cid, "ts": since}], ledger.path)
            if _now() - since >= SHORT_FILES_S:     # they will not be: not run, with the reserve kept
                unseen = absent
        if absent and ran < counted and not unseen:
            raise ShortFiles(f"batch {c['batch_id']} counts {counted} finished requests and its files hold {ran}")
        results = results + [{"custom_id": i, "result": {"type": kind}} for i in absent]
    got = [r["custom_id"] for r in results]
    if len(got) != len(set(got)) or set(got) != set(c["ids"]):
        raise Failed(f"batch {c['batch_id']}: its custom_ids are not those of chunk {cid}; nothing was recorded")
    total, rejected, wrong_model, new = 0.0, None, None, []
    tokens_in = tokens_out = 0                      # of the billed lines, to price them again if prices change
    stops: Dict[str, str] = {}                      # reason to the first message that gave it
    canceled = batch["state"] == "cancelled"        # whatever its lines say
    for r in results:
        call, res = calls[c["ids"][r["custom_id"]]], r["result"]
        extra = {"custom_id": r["custom_id"], "batch_id": c["batch_id"], "chunk_id": cid}
        kw = dict(attempt=int(r["custom_id"].rsplit("_", 1)[1]), pilot=c["pilot"], max_tokens=limit,
                  facts=facts)
        if res["type"] == "succeeded":
            m = res["message"]
            usd = actual_usd(run, m.get("usage"), call["prompt"], limit)
            u = m.get("usage") or {}
            known = u.get("prompt_tokens") is not None and u.get("completion_tokens") is not None
            tokens_in += u["prompt_tokens"] if known else input_bound(call["prompt"])
            tokens_out += u["completion_tokens"] if known else limit
            choice = (m.get("choices") or [{}])[0]
            msg = choice.get("message") or {}
            finish, refused = choice.get("finish_reason"), msg.get("refusal")
            extra.update(response_id=m.get("id"), system_fingerprint=m.get("system_fingerprint"),
                         provider_finish_reason=finish, refusal_text=refused or None)
            if refused or finish == "content_filter":
                finish = "refusal"
            elif finish == "length":
                finish = "max_tokens"
            usage = m.get("usage") or None
            reasoning = None
            if usage:
                reasoning = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
                usage = dict(usage, input_tokens=usage.get("prompt_tokens"),
                             output_tokens=usage.get("completion_tokens"), reasoning_tokens=reasoning,
                             cached_tokens=(usage.get("prompt_tokens_details") or {}).get("cached_tokens"))
            echoed = m.get("model")                     # the alias or a dated snapshot of it
            other = not re.fullmatch(re.escape(spec["model"]) + r"(-[0-9][0-9-]*)?", str(echoed))
            if other:                                   # paid for, but not a judgement of this judge
                wrong_model = str(echoed)
            row = make_row(run, call, raw=(msg.get("content") or "").strip(), finish=finish, usage=usage,
                           model_echoed=echoed, trace=(reasoning or 0) > 0,
                           err=f"answered by model {wrong_model}" if other else None,
                           err_reason="wrong_model" if other else None,
                           extra=dict(extra, cost_usd=usd), **kw)
        elif res["type"] == "errored" and (res.get("error") or {}).get("code") == "invalid_prompt":
            usd = 0.0                             # the prompt was flagged: a refusal of this call, not billed
            row = make_row(run, call, finish="refusal", extra=dict(
                extra, cost_usd=usd, refusal_code="invalid_prompt",
                refusal_text=_redact(res["error"].get("message") or "")), **kw)
        else:                                     # errored, canceled, expired: not billed
            usd = 0.0
            e = (res.get("error") or {}) if res["type"] == "errored" else {}
            msg = e.get("message") or res["type"]
            why = res["type"]
            if why == "errored":                  # only a reply that says the request is bad holds the run
                status = res.get("status")
                why = classify(status, e.get("type"), e.get("code"), msg) or (
                    "rejected" if status in (400, 404, 422) else "service")
                if why == "permission" and status == 403:     # on a line it is about this run's model
                    why = "rejected"
            kind = " ".join(str(x) for x in (e.get("type"), e.get("code")) if x)
            row = make_row(run, call, err=_redact(f"{res['type']} {kind}: {msg}"),
                           err_reason=why, extra=dict(extra, cost_usd=usd), **kw)
            if why in HOLDING or why in NEEDS_PERSON:
                stops.setdefault(why, msg)
            elif why == "rejected":
                rejected = rejected or _redact(f"{kind}: {msg}")
            elif why == "canceled":
                canceled = True
        total += usd
        if (r["custom_id"], c["batch_id"]) not in have:
            new.append(row)
    _append(new, path)
    out = None
    for why, msg in stops.items():                  # stored before anything below can raise
        out = worse(out, record_hold(ledger, checkpoint_for(why, msg, window)))
    if rejected:                                  # this run is held; the others continue
        ledger.note(run, "rejected", rejected)
    lost_lines = [calls[c["ids"][i]]["prompt"] for i in unseen]
    ledger.add("collected", cid, actual_usd=total, ended=ended or _now(), tokens_in=tokens_in, tokens_out=tokens_out,
               held_usd=sum(worst_usd(run, p, limit) for p in lost_lines),
               held_in=sum(map(input_bound, lost_lines)), held_out=limit * len(lost_lines))
    billed = total * ROSTER["prices"]["residency_multiplier"]
    if billed > worst_of(c) + 1e-9:
        raise Failed(f"chunk {cid} cost {billed:.4f} USD, above its worst case {worst_of(c):.4f}: the bound is wrong")
    if wrong_model:
        raise Failed(f"{run}: the server answered with model {wrong_model!r}, not {spec['model']!r}")
    if canceled:
        raise Failed(f"{run}: batch {c['batch_id']} was canceled, and not by this runner")
    if isinstance(out, Failed):
        raise out
    return out


def started(run: str, ledger: Ledger) -> bool:
    """A benchmark chunk of the run is in flight, unsettled, collected or lost."""
    return any(c["run"] == run and not c["pilot"] and (c["state"] != "void" or c.get("keep"))
               for c in ledger.chunks().values())


def reserved_for(earlier: List[str], full: List[str], root: Path, ledger: Ledger) -> float:
    """What an overtaking run leaves free: the projected cost, as committed spend, of the calls not yet
    submitted of every earlier main run that is queue-blocked or has not started and can still run."""
    usd = 0.0
    for r in earlier:
        if (run_spec(r)["arm"] != "main" or (r not in full and started(r, ledger)) or ledger.rejected(r)
                or not pilot_verdict(r, root)["admitted"]):
            continue
        todo = progress(r, root)["todo"]
        if todo:
            usd += ROSTER["prices"]["residency_multiplier"] * projected_usd(r, [c["prompt"] for c in todo], root)
    return usd


def room(run: str, calls: List[dict], limit: int, ledger: Ledger, window: Window,
         reserve: float = 0.0) -> List[dict]:
    """The longest prefix of the calls whose worst case fits under the cap, less `reserve`; empty if that
    is less than one block."""
    left, n = window.cap - ledger.committed_usd(window)["total"] - reserve, 0
    for c in calls:
        left -= worst_usd(run, c["prompt"], limit)
        if left < 0:
            break
        n += 1
    return calls[:n] if n >= min(MIN_CHUNK, len(calls)) else []


def estimated_tokens(calls: List[dict]) -> int:
    measured = _measured_cached()
    return sum(input_estimate(c, measured) for c in calls)


def queue_room(run: str, calls: List[dict], ledger: Ledger) -> List[dict]:
    """The longest prefix of the calls that fits into the batch queue of the model, next to the
    chunks of that model that are in flight or lost; empty if that is less than one block."""
    model = run_spec(run)["model"]
    left = QUEUE_SHARE * ROSTER["queue_limits"]["queue_limit_tokens"][model]
    left -= sum(c["est_tokens"] for c in [*ledger.open_chunks().values(), *ledger.pending_lost().values()]
                if run_spec(c["run"])["model"] == model)
    measured, n = _measured_cached(), 0
    for c in calls:
        left -= input_estimate(c, measured)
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
        raise Checkpoint("window_expired", "the credit has expired; there is no second window")
    if now < window.start:
        raise Checkpoint("window_not_started", "the credit window has not started", window.start)
    if now >= window.expires - MARGIN_H * 3600:
        raise Checkpoint("window_margin", f"less than {MARGIN_H:g} h before the credits expire", window.expires)


def submit(run: str, pilot: bool, calls: List[dict], limit: int, ledger: Ledger, transport, window: Window,
           facts: dict) -> Optional[str]:
    """The chunk id; None if the provider rejected the request, which holds the run."""
    assert_open(window)
    worst = sum(worst_usd(run, c["prompt"], limit) for c in calls)
    if ledger.committed_usd(window)["total"] + worst > window.cap + 1e-9:
        raise Failed("a chunk above the cap reached the submission step")
    ids = {custom_id(run, c["key"], c["attempt"]): c["key"] for c in calls}
    assert_one_ledger(ledger, transport, window)     # a free read; its failure is the caller's failed read
    cid = f"{'p' if pilot else 'b'}{len(ledger.chunks()):05d}"
    ledger.add("intent", cid, run=run, pilot=pilot, ids=ids, worst_usd=worst, max_tokens=limit,
               est_tokens=estimated_tokens(calls),
               bound_in=sum(input_bound(c["prompt"]) for c in calls), bound_out=limit * len(calls),
               code_sha256=facts.get("code_sha"), runner_commit=facts.get("commit"))      # before the request
    transport.nonce = ledger.nonce()
    try:
        bid = transport.create([{"custom_id": i, "body": request_params(run_spec(run), c["prompt"], limit)}
                                for i, c in zip(ids, calls)], cid)
    except ApiFailure as e:
        if e.ambiguous and not e.no_batch:
            raise Checkpoint("reconcile", _redact(f"no clear answer to the create request ({e})"),
                             _now() + RECONCILE_WAIT_S) from None
        if (not e.ambiguous and e.status in (400, 404, 422)
                and classify(e.status, e.etype, e.code, e.message) is None):
            ledger.note(run, "rejected", _redact(str(e)))
            ledger.add("void", cid, why=_redact(str(e)), keep=False)
            return None
        ledger.add("void", cid, why=_redact(str(e)), keep=False)
        raise record_hold(ledger, stop_for(e, window, ledger)) from None
    ledger.add("submitted", cid, batch_id=bid)                                         # before the first poll
    return cid


def may_start(run: str, todo: List[dict], root: Path, ledger: Ledger, window: Window,
              reserve: float = 0.0) -> Optional[str]:
    """Why a benchmark run may not start in this window, or None. Only cost and time count: the
    projected cost must fit in what is left after the calls in flight, at their projected cost,
    and a secondary run needs SECONDARY_MIN_H of submission time, which ends MARGIN_H before the
    window or at the stop instant, whichever is earlier."""
    if started(run, ledger):
        return None                               # it has started: it continues, in later windows too
    res = ROSTER["prices"]["residency_multiplier"]     # projections are compared with committed spend
    left = window.cap - ledger.committed_usd(window)["spent"] - reserve
    left -= ledger.kept_usd()
    for c in ledger.open_chunks().values():
        prompts = {x["key"]: x["prompt"] for x in planned(c["run"], c["pilot"])}
        left -= (worst_of(c) if c["pilot"] else
                 min(worst_of(c), res * projected_usd(c["run"], [prompts[k] for k in c["ids"].values()], root)))
    need = res * projected_usd(run, [c["prompt"] for c in todo], root)
    if need > left:
        return f"cost: projected {need:.2f} USD, left {left:.2f} USD"
    last = min(window.expires - MARGIN_H * 3600, _epoch(ROSTER["stop_instant"]))
    if run_spec(run)["arm"] == "secondary" and _now() > last - SECONDARY_MIN_H * 3600:
        return f"time: less than {SECONDARY_MIN_H:g} h of submission time is left"
    return None


def fill(runs: List[str], pilot: bool, root: Path, ledger: Ledger, transport, window: Window,
         facts: dict) -> Dict[str, str]:
    """Submit chunks in run order until the cap or a batch queue is full or nothing is left. Returns the runs
    that may not start, with the reason. A run never overtakes an earlier one that has calls left,
    with one exception: while the batch queue of a main run's model is full, a later main run of
    another model may submit. A secondary run waits as long as any main run still can submit."""
    held: Dict[str, str] = {}
    short = False                                 # a main run is held by cost
    stuck: Optional[str] = None                   # a run whose queue only lost batches hold
    full: List[str] = []                          # main runs whose model's queue is full
    waiting = False                               # a main run has calls that a collection may let through
    for run in runs:
        spec = run_spec(run)
        main = spec["arm"] == "main"
        if ledger.rejected(run):
            continue
        if not pilot and not pilot_verdict(run, root)["admitted"]:
            continue
        todo = progress(run, root, pilot)["todo"]
        if not todo:
            continue
        if not main and waiting:
            break
        if any(run_spec(r)["model"] == spec["model"] for r in full):
            continue
        assert_resumable(root)
        assert_no_hold(ledger)
        assert_open(window)
        reserve = 0.0                             # pilots have no projection to reserve with
        if main and (full or short) and not pilot:    # an earlier main run waits for budget or queue
            reserve = reserved_for(runs[:runs.index(run)], full, root, ledger)
        why = None if pilot else may_start(run, todo, root, ledger, window, reserve)
        if why:
            held[run] = why
            ledger.note(run, "waiting", why)
            short = short or main
            waiting = waiting or (main and bool(ledger.open_chunks()))   # without them it can never start
            continue
        limit = output_limit(run, root, pilot)
        while todo:
            chunk = room(run, todo[:run_spec(run)["chunk_calls"]], limit, ledger, window, reserve)
            if not chunk:
                if not ledger.open_chunks():
                    if reserve and room(run, todo[:run_spec(run)["chunk_calls"]], limit, ledger, window):
                        held[run] = (f"cost: the next block does not fit under the cap beside {reserve:.2f} USD "
                                     "kept for earlier main runs")
                        ledger.note(run, "waiting", held[run])
                        break
                    com = ledger.committed_usd(window)
                    raise Checkpoint("spend_cap", f"{com['spent']:.2f} USD are spent and the next block does not fit "
                                                  f"under the cap of {window.cap:.2f} USD", window.expires)
                return held                       # room comes back when a batch is collected
            chunk = queue_room(run, chunk, ledger)
            if not chunk:
                if not any(run_spec(c["run"])["model"] == spec["model"] for c in ledger.open_chunks().values()):
                    if not any(run_spec(c["run"])["model"] == spec["model"] for c in ledger.pending_lost().values()):
                        raise Failed(f"{run}: one block is larger than the batch queue limit allows")
                    stuck = run
                if not main:
                    return _queue_wait(held, stuck, ledger)    # the queue drains when a batch is collected
                full.append(run)
                waiting = True
                break
            cid = submit(run, pilot, chunk, limit, ledger, transport, window, facts)
            if cid is None:
                break
            if full:
                ledger.note(run, "overtake", f"chunk {cid} submits ahead of {full[0]}, whose batch queue is full")
            todo = todo[len(chunk):]
    return _queue_wait(held, stuck, ledger)


def _queue_wait(held: Dict[str, str], stuck: Optional[str], ledger: Ledger) -> Dict[str, str]:
    """With nothing in flight, a queue that only a lost batch fills is a checkpoint."""
    if stuck and not ledger.open_chunks():
        raise Checkpoint("lost_in_queue", f"{stuck}: a lost batch may still fill the queue of its model",
                         _now() + HOLD_S)
    return held


def run_batches(runs: List[str], *, root: Path, transport, window: Window, pilot: bool = False,
                check: Optional[Callable[[], Optional[str]]] = None,
                facts: Optional[dict] = None, max_idle_s: float = 25 * 3600, poll_s: float = 30,
                sleep: Callable[[float], None] = time.sleep) -> dict:
    """Settle what is unsettled, then keep the cap filled with chunks, in run order, until every
    run is finished or a stop rule applies. After a stop rule, only what is in flight is collected."""
    root, facts = Path(root), facts or {}
    runs, ledger = [r for r in run_order() if r in runs], Ledger(root)
    stop: Optional[Exception] = None
    held: Dict[str, str] = {}
    settled, failures, last = False, 0, _now()
    paused: Optional[Checkpoint] = None            # the hold of a failed read
    ledger.register(window)
    unguarded = 0                                  # failed reads before a create, in a row

    def failed_read(e: ApiFailure, count: int) -> None:
        nonlocal paused
        out = record_hold(ledger, stop_for(e, window, ledger))        # stored at once
        if isinstance(out, Failed) or out.reason in ("auth", "permission") or count >= MAX_READ_FAILURES:
            raise worse(out, stop) from None
        if out.reason in HOLDING:                  # nothing is submitted until it has passed
            paused = out
        sleep(max(poll_s, e.retry_after or 0))

    while True:
        _beat(root, "pilot" if pilot else "benchmark", ledger, window)
        try:                                      # free read requests; repeating them costs nothing
            if not settled:
                reconcile(ledger, transport)
                settled = True
            adopt_lost(ledger, transport)
            opened = {i: c for i, c in ledger.open_chunks().items() if c["state"] == "submitted"}
            if opened:
                info = {b["id"]: b for b in transport.list_since(
                    min(c["ts"] for c in opened.values()) - CLOCK_SLACK_S)}
                unread: Optional[ApiFailure] = None
                for cid, c in opened.items():
                    b = info.get(c["batch_id"])
                    if b is None and _now() > c["ts"] + RECONCILE_WAIT_S:
                        raise Failed(f"batch {c['batch_id']} is not in the batch list of this project")
                    if b and b["status"] == "ended":
                        try:
                            stop = worse(stop, collect(cid, b["ended"], ledger, transport, root, window, facts))
                            last = _now()
                        except ShortFiles:
                            pass                     # read again at a later pass; nothing is held for it
                        except ApiFailure as e:
                            unread = e
                if unread:
                    raise unread
            failures = 0
        except ApiFailure as e:
            failures += 1
            failed_read(e, failures)
            continue
        flying = any(c["state"] == "submitted" for c in ledger.open_chunks().values())
        why_closed = check() if check and stop is None else None
        if why_closed:                             # the operator check no longer covers the pilots
            stop = Checkpoint("awaiting_owner", why_closed)
        if stop is None and not (flying and paused and _now() < paused.earliest):
            try:
                held = fill(runs, pilot, root, ledger, transport, window, facts)
                unguarded = 0
            except ApiFailure as e:                  # only the read before a create gets here
                unguarded += 1
                failed_read(e, unguarded)
                continue
            except (Checkpoint, Refused) as e:
                stop = e
            except Failed as e:
                raise worse(e, stop) from None
        if not any(c["state"] == "submitted" for c in ledger.open_chunks().values()):
            break
        if _now() - last >= max_idle_s:
            raise worse(Checkpoint("in_flight", f"no batch has ended for {max_idle_s / 60:.0f} min; run again to collect"),
                        stop)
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
    fields = ("input_tokens", "output_tokens", "cached_tokens", "reasoning_tokens")
    lines, m = [], ROSTER["prices"]["batch_multiplier"]
    for run in run_order():
        groups: Dict[str, List[dict]] = {"benchmark": [], "benchmark retries": [], "pilot": [], "pilot retries": [],
                                         "duplicate answers": []}
        for pilot in (False, True):
            answered = set()
            for r in _load(row_path(root, run, pilot)):
                part = ("pilot" if pilot else "benchmark") + (" retries" if r["attempt"] else "")
                if r["error"] is None:
                    if r["call_key"] in answered:
                        part = "duplicate answers"
                    answered.add(r["call_key"])
                groups[part].append(r)
        for part, rows in groups.items():
            if not rows:
                continue
            tok = {f: sum((r["usage"] or {}).get(f) or 0 for r in rows) for f in fields}
            p = price(run)
            std = (tok["input_tokens"] * p["input"] + tok["output_tokens"] * p["output"]) / 1e6
            lines.append({"run": run, "arm": run_spec(run)["arm"], "part": part, "calls": len(rows),
                          "calls_without_usage": sum(not r["usage"] for r in rows), **tok,
                          "usd_batch": round(std * m, 4), "usd_standard": round(std, 4)})
    total = {k: round(sum(x[k] for x in lines), 4) for k in ("calls", *fields, "usd_batch", "usd_standard")}
    return {"note": "List prices of the measured tokens, for a reproduction. Cached input tokens are counted at the "
                    "full input price, and output tokens include the reasoning tokens. The study itself was paid with "
                    "prepaid API credit. Data residency costs 1.1 times as much.",
            "prices": ROSTER["prices"], "lines": lines, "total": total}


def write_reproduction_cost(root: Path, out_dir: Path) -> None:
    c = reproduction_cost(root)
    if not c["lines"]:
        return
    (out_dir / "REPRODUCTION_COST.json").write_text(json.dumps(c, indent=1) + "\n", encoding="utf-8")
    md = ["# Cost of reproducing Wave G", "", c["note"] + f" Prices: {c['prices']['source']}, read "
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
        raise Refused(f"Wave G hashes differ from {HASHES_PATH.name} in: {bad}")


def git_state() -> dict:
    def git(*a):
        return subprocess.run(["git", "-C", str(_REPO), *a], capture_output=True, text=True)
    head = git("rev-parse", "HEAD")
    if head.returncode != 0:
        return {"commit": None, "dirty": None}
    st = git("status", "--porcelain", "--untracked-files=all", "--", ".", ":(exclude)data/results_waveG",
             ":(exclude)docs/wave_g/REPRODUCTION_COST.*")
    return {"commit": head.stdout.strip(), "dirty": bool(st.stdout.strip())}


GATE_FACTS = {"api_credit_claimed": True, "auto_reload_off": True, "purchased_balance_usd": 0,
              "payment_method_on_file": False, "data_sharing_off": True}


def key_months() -> int:
    """Amendment A1: the calendar months (UTC) from the start of the credit window to the later of its
    expiry and the end of LOST_AFTER_STOP_S after the stop instant. Each other active key may spend
    its monthly limit once in each of them."""
    a = datetime.fromtimestamp(_epoch(ROSTER["window_start"]), timezone.utc)
    b = datetime.fromtimestamp(max(_epoch(ROSTER["window_expires"]),
                                   _epoch(ROSTER["stop_instant"]) + LOST_AFTER_STOP_S), timezone.utc)
    return (b.year - a.year) * 12 + b.month - a.month + 1


def key_reserve(g: dict) -> float:
    """Amendment A1. Either the Wave G key is the only active API key of the organization and no other key
    is listed, or it is not and `other_active_keys` lists every other active key with its name and the hard
    monthly limit set on it; the reserve is the sum of those limits times key_months()."""
    only, others = g.get("waveg_key_only_active_key"), g.get("other_active_keys")
    if not isinstance(only, bool):
        raise Refused("the owner gate does not say whether the Wave G key is the only active API key")
    if only:
        if others not in (None, []):
            raise Refused("the owner gate lists other active keys although the Wave G key is the only one")
        return 0.0
    if not isinstance(others, list) or not others:
        raise Refused("the owner gate says other API keys are active but does not list them in other_active_keys")
    names, total = set(), 0.0
    for k in others:
        lim = k.get("hard_limit_usd_per_month") if isinstance(k, dict) else None
        name = k.get("name") if isinstance(k, dict) else None
        if not isinstance(name, str) or not name.strip() or name in names:
            raise Refused("each entry of other_active_keys needs its own non-empty name")
        if isinstance(lim, bool) or not isinstance(lim, (int, float)) or not math.isfinite(lim) or lim <= 0:
            raise Refused(f"the other active key {name!r} needs a positive hard_limit_usd_per_month")
        names.add(name)
        total += lim
    return round(total * key_months(), 6)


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
    left = g.get("credit_remaining_usd")
    if isinstance(left, bool) or not isinstance(left, (int, float)) or not math.isfinite(left):
        raise Refused("the owner gate gives no number for credit_remaining_usd")
    key_reserve(g)
    for k in ("organization_id", "project_id"):
        if not g.get(k):
            raise Refused(f"the owner gate names no {k}")
    stage = "pilots" if pilot else "benchmarks"
    d = g.get(stage) or {}
    if sorted(d) != sorted(ROSTER["runs"]) or not set(d.values()) <= {"approve", "decline"}:
        raise Refused(f"the owner gate does not approve or decline each of the six {stage}")
    runs = [r for r in run_order() if d[r] == "approve"]
    if not pilot:
        unpiloted = [r for r in runs if (g.get("pilots") or {}).get(r) == "decline"]
        if unpiloted:
            raise Refused(f"the owner gate approves a benchmark whose pilot it declines: {', '.join(unpiloted)}")
        for x in g.get("later_declines", []):
            if x.get("run") not in runs or x.get("reason") not in ("account", "cost") or not x.get("date"):
                raise Refused("a later decline needs an approved run, a date and the reason account or cost")
        runs = [r for r in runs if r not in {x["run"] for x in g.get("later_declines", [])}]
    if not runs:
        raise Refused(f"the owner gate approves none of the {stage}")
    return g, runs


def effective_cap(ledger: Ledger, gate: dict, store: bool = True) -> float:
    """The cap of the wave: fixed at the first live command from the credit then left, and never raised.
    Amendment A1: each command lowers it further, to that credit less CREDIT_HEADROOM less the largest
    reserve for other active keys ever stored or now given by the gate."""
    cap, credit = ledger.cap(), ledger.cap_credit()
    if cap is None:
        credit = gate["credit_remaining_usd"]
        cap = round(min(CAP_USD, credit - CREDIT_HEADROOM), 6)
        if cap <= 0:
            raise Refused(f"{credit} USD of credit leave no cap above {CREDIT_HEADROOM} USD")
        if store:
            _append([{"event": "cap", "effective_cap": cap, "credit_remaining_usd": credit, "ts": _now()}],
                    ledger.path)
    now, stored = key_reserve(gate), ledger.reserve()
    if store and now > stored:
        _append([{"event": "key_reserve", "reserve_usd": now, "ts": _now()}], ledger.path)
    out = round(min(cap, credit - CREDIT_HEADROOM - max(now, stored)), 6)
    if out <= 0:
        raise Refused(f"the reserve of {max(now, stored)} USD for other active keys leaves no cap")
    return out


def pilot_costs(ledger: Ledger) -> Tuple[float, float, int]:
    """The list price, at the current price table, of the billed pilot rows (the worst case where a row has
    no usage); the instant at which the last collected pilot chunk ended, and the number of such chunks."""
    usd = 0.0
    for run in run_order():
        prompts = {c["key"]: c["prompt"] for c in planned(run, True)}
        for r in _load(row_path(ledger.path.parent, run, True)):
            if not r.get("cost_usd"):                # not billed
                continue
            known = r["input_tokens"] is not None and r["output_tokens"] is not None
            usd += _usd(run, r["input_tokens"] if known else input_bound(prompts[r["call_key"]]),
                        r["output_tokens"] if known else r["num_predict"])
    done = [c for c in ledger.chunks().values() if c["pilot"] and c["state"] == "collected"]
    return usd, max((c["ended"] for c in done), default=0.0), len(done)


def assert_pilot_cost_check(ledger: Ledger, gate: dict) -> Optional[str]:
    """None once the operator's comparison of the pilot costs is accepted, else why it is not. An acceptance
    is stored in the ledger and stands for as long as the gate says passed, the pinned code is the same and no
    further pilot chunk has been collected; after that a new comparison, with a later date, is needed."""
    g = gate.get("pilot_cost_check")
    usd, ended, chunks = pilot_costs(ledger)
    need = (f'the owner gate needs "pilot_cost_check" with result passed; the runner\'s pilot cost is {usd:.4f} USD '
            f'and its date must be {_iso(ended + CHECK_AFTER_S)} or later')
    if not isinstance(g, dict) or g.get("result") != "passed":
        return need
    past = [e for e in _load(ledger.path) if e["event"] == "pilot_cost_check"]
    if any((e["code"], e["pilot_ended"], e["pilot_chunks"]) == (code_id(), ended, chunks) for e in past):
        return None
    nums = [g.get("openai_usd"), g.get("runner_usd")]
    if any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) or x < 0 for x in nums):
        return need + "; openai_usd and runner_usd must be numbers"
    try:
        date = _epoch(g.get("date"))
    except (Refused, ValueError, TypeError, AttributeError):
        return need + "; date must be an ISO instant with an offset"
    if any(date <= _epoch(e["date"]) for e in past):
        return need + "; the stored comparison is out of date and a new one, with a later date, is needed"
    if date > _now() + CHECK_SKEW_S:
        return need + "; the date is in the future"
    if date < ended + CHECK_AFTER_S:
        return need + "; the comparison was made too early"
    if abs(nums[1] - usd) > 0.01:
        return need + "; runner_usd is not the runner's figure"
    if nums[0] > CHECK_OVER * nums[1]:
        return need + f"; openai_usd is more than {CHECK_OVER} times runner_usd"
    _append([{"event": "pilot_cost_check", "result": "passed", "openai_usd": nums[0], "runner_usd": nums[1],
              "date": g["date"], "code": code_id(), "pilot_ended": ended, "pilot_chunks": chunks,
              "ts": _now()}], ledger.path)
    return None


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
    """An operating-system lock on waveg.lock. It ends with the process that holds it, so a crash, a
    reboot or a reused process id leaves nothing to clean up."""

    def __init__(self, root: Path):
        self.path = Path(root) / "waveg.lock"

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
    return (f"Exploratory (Wave G, {run}, reasoning effort {run_spec(run)['effort']}, "
            "provider-default sampling)")


def run_status(root: Path) -> dict:
    """For every run of the roster: complete, incomplete or not run, with the reason and all stored notes."""
    out, d, ledger = {}, decisions(root), Ledger(root)
    later = {x["run"]: x for x in d["later_declines"]}
    for r in run_order():
        n, v, notes = progress(r, root), pilot_verdict(r, root), ledger.notes(r)
        reasons = [e for e in notes if e["kind"] != "overtake"]           # an overtake is not a reason
        if d["decisions"].get(r) == "decline":
            why = "declined by the owner before the first call"
        elif r in later:
            why = f"declined by the owner on {later[r]['date']} for a reason of {later[r]['reason']}"
        elif ledger.rejected(r):
            why = "the provider rejected its requests: " + [e for e in notes if e["kind"] == "rejected"][-1]["why"]
        elif v and not v["admitted"]:
            why = (f"not admitted: {v['usable']} of {v['of']} pilot calls usable, {v['thinking_leaks']} calls with "
                   "unexpected reasoning tokens")
        else:
            # a run that never started has a reason from before the end of data collection
            use = reasons if n["done"] else [e for e in reasons if e["ts"] < _epoch(ROSTER["stop_instant"])]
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
        raise ValueError("only Wave G benchmark rows can be analysed")
    items, groups = wa.s120_items(), wa.source_groups()
    ok: Dict[tuple, dict] = {}
    for r in records:
        if r["error"] is None:
            ok.setdefault((r["run"], r["call_key"]), r)
    W = wa.draw_weights(np.random.default_rng(wa.SEED), items, "source", groups, n_boot or wa.N_BOOT)
    out = {"role": "Wave G: exploratory, descriptive; no verdict; does not count toward any Wave B hypothesis or "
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
          "byte plus 40, plus 10%, where no count exists; the tokenizers of these models were not queried.")
    print(f"Expected case: assumed output of {a['off']} tokens per call with reasoning off, {a['low']} at low effort and "
          f"{a['medium']} at medium effort. These are assumptions; the pilots measure them.")
    print("Worst case: one token per input byte and the full output limit on every call, "
          "times 1.1 for data residency. The cap reserves this.")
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


def _has_failed(root: Path) -> bool:
    """A stored failure is not overwritten by a later checkpoint or refusal."""
    p = state_path(root)
    return p.exists() and json.loads(p.read_text(encoding="utf-8"))["status"] == "failed"


def _await_owner(root: Path, detail: str, ledger: Ledger, window: Window) -> int:
    if not _has_failed(root):
        write_state(root, "awaiting_owner", detail=detail, pilot=False, usd=ledger.committed_usd(window))
    _log(f"AWAITING OWNER: {detail}")
    return EXIT_OK                                   # not a checkpoint: a restart would change nothing


def _run(a, root: Path) -> int:
    """One stage, or with --all the pilots and then the benchmarks."""
    stages = [True, False] if a.all else [a.pilot]
    if not a.mock and not a.yes:
        raise Refused("plan only: pass --yes to issue calls, after the owner's yes")
    for given, name in ((a.window_start, "window_start"), (a.window_expires, "window_expires")):
        if not a.mock and given and _epoch(given) != _epoch(ROSTER[name]):
            raise Refused(f"--{name.replace('_', '-')} differs from the roster's {ROSTER[name]}")
    if not a.mock and root.resolve() != RESULTS_DIR.resolve():
        raise Refused(f"a live run writes to {RESULTS_DIR} only")
    with OneRunner(root):
        ledger, runs, pilot, out = Ledger(root), run_order(), stages[0], {}
        _log(f"start: {_environment()}")
        if a.mock:
            used = ledger.windows()
            window = Window(*(used[-1] if used else (_now() - 1, _now() + 30 * 86400)))
        else:
            window = Window(_epoch(ROSTER["window_start"]), _epoch(ROSTER["window_expires"]))
        try:
            if a.mock:
                gate, approved, facts, transport = {}, dict.fromkeys(stages, runs), {"mock": True}, MockTransport()
            else:
                gate, approved, facts = live_gates(root)
                if not a.pilot and not a.all:
                    assert_pilots(approved[False], root, False)
                effective_cap(ledger, gate, store=False)     # no client where no cap is left
                transport = HttpTransport(gate["organization_id"], gate["project_id"])
                ledger.register(window)
                assert_one_ledger(ledger, transport, window)
                window = Window(window.start, window.expires, effective_cap(ledger, gate))
                fix_decisions(root, gate)
            for pilot in stages:
                runs = approved[pilot]
                if a.all and pilot and all(pilot_verdict(r, root) or ledger.rejected(r) for r in runs):
                    continue                      # a restart goes straight to the benchmark
                assert_pilots(runs, root, pilot)
                check = None if a.mock or pilot else partial(assert_pilot_cost_check, ledger, gate)
                detail = check() if check else None
                if detail:                           # what has ended is still collected
                    collect_pass(ledger, transport, root, window, facts)
                    detail = check()
                if detail:
                    return _await_owner(root, detail, ledger, window)
                out = run_batches(runs, root=root, transport=transport, window=window, pilot=pilot, facts=facts, check=check,
                                  max_idle_s=a.max_idle_min * 60, poll_s=0 if a.mock else 30, sleep=time.sleep)
                _log("pilots: " + json.dumps({r: pilot_verdict(r, root) for r in runs}) if pilot else "benchmarks done")
            if not _has_failed(root):                 # a failure stays on record
                write_state(root, "finished", pilot=pilot, result=out)
            _log(f"FINISHED: {json.dumps(out)}")
            return EXIT_OK
        except (Checkpoint, ApiFailure, Failed) as e:
            if isinstance(e, ApiFailure):             # the free identity check at start-up failed
                e = record_hold(ledger, stop_for(e, window, ledger))
            if getattr(e, "reason", None) == "awaiting_owner":
                return _await_owner(root, e.detail, ledger, window)
            if getattr(e, "reason", None) != "not_started":      # those runs have their own notes
                for r in runs:
                    if not finished(r, root) and not ledger.rejected(r):
                        ledger.note(r, "waiting", _redact(str(e)))
            if isinstance(e, Failed):
                write_state(root, "failed", detail=str(e), pilot=pilot, in_flight=len(ledger.open_chunks()))
                raise e from None
            put = write_state if not _has_failed(root) else lambda _, status, **kw: dict(status=status, **kw)
            s = put(root, "checkpoint", reason=e.reason, detail=e.detail, earliest_resume=_iso(e.earliest),
                            pilot=pilot, remaining={r: len(progress(r, root, pilot)["todo"]) for r in runs},
                            in_flight=len(ledger.open_chunks()), usd=ledger.committed_usd(window))
            _log(f"CHECKPOINT: {json.dumps(s)}")
            return EXIT_CHECKPOINT
        except Refused as e:
            if not a.mock and not _has_failed(root):
                write_state(root, "refused", detail=str(e), in_flight=len(ledger.open_chunks()))
            raise
        finally:
            write_reproduction_cost(root, root if a.mock else DOCS_DIR)


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description="JudgeSense Wave G runner (exploratory).")
    what = p.add_mutually_exclusive_group(required=True)
    what.add_argument("--estimate", action="store_true", help="calls, tokens and cost per run; offline")
    what.add_argument("--status", action="store_true", help="progress and state; offline")
    what.add_argument("--write-hashes", action="store_true", help="recompute docs/wave_g/hashes.json (before the tag)")
    what.add_argument("--analyse", action="store_true", help="descriptive analysis of the benchmark rows")
    what.add_argument("--pilot", action="store_true", help=f"the {PILOT_CALLS}-call pilot of each approved run")
    what.add_argument("--bench", action="store_true", help="the benchmark of each approved and admitted run, in order")
    what.add_argument("--all", action="store_true", help="the pilots, then the benchmarks; for unattended use")
    what.add_argument("--clear-hold", metavar="REASON", help="the owner lifts a stored hold; needs --yes")
    p.add_argument("--mock", action="store_true", help="offline run with fake answers; needs --out-dir")
    p.add_argument("--out-dir", default=None)
    p.add_argument("--window-start", help="optional; must equal the roster's window_start")
    p.add_argument("--window-expires", help="optional; must equal the roster's window_expires")
    p.add_argument("--max-idle-min", type=float, default=1500.0,
                   help="stop waiting when no batch ends for this long (a batch ends within 24 hours)")
    p.add_argument("--yes", action="store_true", help="issue live calls (after the owner's yes for these runs)")
    a = p.parse_args(argv)
    root = Path(a.out_dir) if a.out_dir else RESULTS_DIR
    if a.mock and (not a.out_dir or root.resolve() == RESULTS_DIR.resolve()):
        p.error("--mock needs an --out-dir other than data/results_waveG")
    try:
        if a.estimate:
            _print_estimate()
        elif a.write_hashes:
            print(json.dumps(write_hashes(), indent=1))
        elif a.clear_hold:
            if not a.yes:
                raise Refused("clearing a hold is the owner's action: pass --yes")
            with OneRunner(root):
                clear_hold(Ledger(root), a.clear_hold)
        elif a.status:
            print("holds: " + json.dumps({r: _iso(u) for r, u in Ledger(root).holds().items()}))
            for r in run_order():
                q = {k: v for k, v in progress(r, root).items() if k != "todo"}
                print(f"{r}: pilot {pilot_verdict(r, root)}; benchmark {q}")
            if state_path(root).exists():
                print(state_path(root).read_text(encoding="utf-8"))
        elif a.analyse:
            assert_frozen()
            verdicts = {r: pilot_verdict(r, root) for r in run_order()}
            if Ledger(root).open_chunks() or Ledger(root).pending_lost():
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
