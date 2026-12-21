"""
JudgeSense Wave R: exploratory results for four additional judges, on the Wave B protocol.

Rules: docs/WAVE_R_PREREGISTRATION.md. Roster: docs/wave_r/roster.json. Hashes:
docs/wave_r/hashes.json. Analysis: src/waver_analysis.py. Output:
data/results_waveR/raw/ (benchmark) and data/results_waveR/dryrun/ (dry runs).

Wave R reuses the frozen Wave B machinery and edits none of it. Every template,
item set, issue order, call key, sampler field, seed, budget, timeout, retry
rule, parser, log row and admission rule comes from src/waveb.py and
analysis/parser_audit.py, whose hashes stay pinned by docs/wave_b/hashes.json
(waveb.assert_frozen is called before every call). What this module adds:

  * its own roster, hashes, public tag (waveR-prereg), stop instants, output
    directories, Kaggle GPU-hour budget and run order;
  * a mechanical admission from the judge's DRY output (rules a to d of the
    Wave B pre-registration, section 2), so no second tag is needed: rule a
    from a fit record (/api/ps after a warm-up at the arm's context), rule b
    from the DRY digest equal to the digest pinned in the roster, rules c and d
    and the sampler check from parser_audit.wave_b_admission;
  * a call loop that mirrors waveb._run with these gates in place of Wave B's.

Wave R arms are T0 and T07; there is no reasoning-only judge, no
thinking study and no X60 arm. Wave R never writes to data/results_waveB/ and
never enters any Wave B analysis.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO))
sys.path.insert(0, str(_REPO / "src"))

from src import waveb  # noqa: E402  (frozen: pinned by docs/wave_b/hashes.json)
from analysis import parser_audit  # noqa: E402  (frozen: pinned by docs/wave_b/hashes.json)

WAVE = "R"
DOCS_DIR = _REPO / "docs" / "wave_r"
ROSTER_PATH = DOCS_DIR / "roster.json"
HASHES_PATH = DOCS_DIR / "hashes.json"
RESULTS_DIR = _REPO / "data" / "results_waveR"
OUT_DIR = RESULTS_DIR / "raw"
DRYRUN_DIR = RESULTS_DIR / "dryrun"
CODE_FILES = ("src/waver.py", "src/waver_analysis.py")
PREREG_TAG = "waveR-prereg-A1"               # amendment A1; the laptop tier ran under waveR-prereg
TIERS = ("RK", "RL")                         # RK = Kaggle T4 x2, RL = this laptop
PLACEMENTS = {"RK": ("one_gpu", "split"), "RL": ("local",)}
ALLOWED_ARMS = ("T0", "T07")                 # subset of waveb.ARMS; no reasoning-only judge in Wave R
ARM_RANK = {"T0": 0, "T07": 1}
CLASSES = ("New", "Current", "Anchor")
BENCH_DESIGN = "S120"
DRY_DESIGN = "DRY"
FIT_FILE = "FIT.ndjson"
VERDICT_FILE = "DRY_VERDICT.ndjson"          # the frozen DRY admission decision, one per judge
HALT_FILE = "DRY_HALTS.ndjson"               # DRY sessions that stopped without a verdict
HALT_SESSIONS = 2                            # halts in this many distinct sessions, an hour apart: not admitted
ATTEMPT_FILE = "DRY_ATTEMPTS.ndjson"   # one row per (judge, DRY session) that reached the DRY steps
MAX_DRY_SESSIONS = 3                   # a judge with no DRY verdict after three DRY sessions is not admitted
STOP_REASONS = ("stop_instant", "quota_exhausted", "every_step_complete", "owner")
STOP_REASONS_ORDER = ("every_step_complete", "quota_exhausted", "stop_instant", "owner")   # closure precedence
RUN_CLOSED_FILE = waveb.RUN_CLOSED_FILE      # same file name, Wave R directories only
PRIORITY_MARGIN_H = 1.0                      # quota left must exceed the Wave R session hours by this margin
TIER_K_SESSION_H = 9.5                       # Wave B Tier K session length (its notebook's SESSION_HOURS)
TIER_K_SESSION_OVERHEAD_H = 0.5              # setup per remaining Tier K session
WAVEB_RAW_DEFAULT = _REPO.parent / "judgeSense" / "data" / "results_waveB" / "raw"   # read only, laptop gate

import http.client  # noqa: E402
import urllib.error  # noqa: E402
# the server did not answer (connection refused, reset or timed out): a halt in a DRY session
_UNREACHABLE = (urllib.error.URLError, ConnectionError, TimeoutError, http.client.HTTPException)


def _connection_lost(exc: BaseException) -> bool:
    """A connection-level failure (refused, reset, disconnected): the server is gone. An HTTP
    error reply (for example a failed load or a rejected field) and a timeout are answers of a
    live server and are not connection losses."""
    if isinstance(exc, urllib.error.HTTPError):
        return False
    if isinstance(exc, urllib.error.URLError):
        return not isinstance(exc.reason, TimeoutError)   # refused, reset, host unreachable
    return isinstance(exc, (ConnectionError, http.client.RemoteDisconnected, http.client.IncompleteRead))


# messages of the gate refusals that waveb.sampler_check can raise (waveb.assert_server, waveb._Lock)
_GATE_MESSAGES = ("is not the pinned", "another run holds this lock", "Modelfile")


class StallHalt(RuntimeError):
    """The Wave B stall rule stopped a run (the same condition and message as waveb._run,
    which raises a plain RuntimeError); a subclass so a DRY session can tell a stall from
    a gate refusal."""


# --------------------------------------------------------------------------- #
# Roster                                                                      #
# --------------------------------------------------------------------------- #


def _version(v: str) -> Tuple[int, ...]:
    return tuple(int(x) for x in str(v).split("."))


def validate_roster(r: dict) -> dict:
    """Structural rules of the Wave R roster; raises ValueError on the first breach."""
    if r.get("wave") != WAVE:
        raise ValueError("roster: wave must be 'R'")
    if r.get("ollama_version") != waveb.OLLAMA_VERSION:
        raise ValueError(f"roster: ollama_version must be the Wave B pin {waveb.OLLAMA_VERSION}")
    if set(r.get("stop_instants", {})) != set(TIERS):
        raise ValueError(f"roster: stop_instants must name exactly {TIERS}")
    for t, v in list(r["stop_instants"].items()) + list(r.get("start_instants", {}).items()):
        if datetime.fromisoformat(v).tzinfo is None:
            raise ValueError(f"roster: instant of {t} has no time zone")
    if set(r.get("start_instants", {})) - set(TIERS):
        raise ValueError("roster: start_instants names an unknown tier")
    if not float(r.get("kaggle_gpu_hours") or 0) > 0:
        raise ValueError("roster: kaggle_gpu_hours must be positive")
    end = r.get("wave_a_window_end", waveb.WAVE_A_WINDOW_END)[:10]
    clash = set(r.get("judges", {})) & set(waveb.all_judges())
    if clash:
        raise ValueError(f"roster: names already used by Wave B: {sorted(clash)}")
    for name, s in r.get("judges", {}).items():
        where = f"roster: {name}"
        if s.get("tier") not in TIERS:
            raise ValueError(f"{where}: tier must be one of {TIERS}")
        if s.get("placement") not in PLACEMENTS[s["tier"]]:
            raise ValueError(f"{where}: placement {s.get('placement')} is not allowed on {s['tier']}")
        if not re.fullmatch(r"[0-9a-f]{64}", s.get("digest") or ""):
            raise ValueError(f"{where}: digest must be a pinned sha256")
        arms = s.get("arms") or []
        if not arms or any(a not in ALLOWED_ARMS for a in arms):
            raise ValueError(f"{where}: arms must be a non-empty subset of {ALLOWED_ARMS}")
        if s.get("reasoning"):
            raise ValueError(f"{where}: Wave R has no reasoning-only judge")
        if s.get("think_switch") not in ("flag", None):
            raise ValueError(f"{where}: think_switch must be flag or null (thinking off)")
        for k in ("admitted", "ts_testable", "ts_enabled", "budget_ts", "budget_reasoning"):
            if k in s:
                raise ValueError(f"{where}: field {k} is not a Wave R roster field")
        if s.get("requires_ollama") and _version(s["requires_ollama"]) > _version(r["ollama_version"]):
            raise ValueError(f"{where}: needs Ollama {s['requires_ollama']}, the pin is {r['ollama_version']}")
        if s.get("cls") not in CLASSES:
            raise ValueError(f"{where}: cls must be one of {CLASSES}")
        if (s["cls"] == "New") != ((s.get("released") or "") > end):
            raise ValueError(f"{where}: New if and only if released after the Wave A window ({end})")
        if (s["cls"] == "Anchor") != bool(s.get("wave_a_judge")):
            raise ValueError(f"{where}: Anchor if and only if it names a Wave A judge")
        if not isinstance(s.get("priority"), int) or s["priority"] < 1:
            raise ValueError(f"{where}: priority must be a positive integer")
    for t in TIERS:
        pr = [s["priority"] for s in r.get("judges", {}).values() if s["tier"] == t]
        if len(pr) != len(set(pr)):
            raise ValueError(f"roster: priorities of tier {t} are not unique")
    return r


def load_roster(path: Optional[Path] = None) -> dict:
    return validate_roster(json.loads(Path(path or ROSTER_PATH).read_text(encoding="utf-8")))


ROSTER = load_roster()
STOP_EPOCH = {t: datetime.fromisoformat(v).timestamp() for t, v in ROSTER["stop_instants"].items()}
START_EPOCH = {t: datetime.fromisoformat(v).timestamp() for t, v in ROSTER.get("start_instants", {}).items()}


def all_judges() -> Dict[str, dict]:
    return {k: dict(v) for k, v in ROSTER["judges"].items()}


def judge_spec(judge: str) -> dict:
    spec = ROSTER["judges"].get(judge)
    if spec is None:
        raise ValueError(f"{judge} is not in docs/wave_r/roster.json")
    return dict(spec)


def tier_judges(tier: str) -> Dict[str, dict]:
    return {k: v for k, v in all_judges().items() if v["tier"] == tier}


# --------------------------------------------------------------------------- #
# Hashes                                                                      #
# --------------------------------------------------------------------------- #


def code_hashes() -> Dict[str, str]:
    return {f: waveb._sha_text(_REPO / f) for f in CODE_FILES}


def roster_sha256() -> str:
    return waveb._sha_text(ROSTER_PATH)


def frozen_hashes() -> dict:
    """What the Wave R pre-registration pins: its code, its roster, the screened candidates
    (docs/wave_r/candidates.json), and the Wave B
    hashes.json, which in turn pins every template, parser, item set, dataset and
    Wave B module that Wave R imports."""
    return {"waveB_hashes_json": waveb._sha_text(waveb.HASHES_PATH), "code": code_hashes(),
            "roster": roster_sha256(), "candidates": waveb._sha_text(DOCS_DIR / "candidates.json")}


def code_sha256() -> str:
    """Logged on every Wave R row (field code_sha256): Wave R code plus Wave B hashes.json."""
    h = {"waveR_code": code_hashes(), "waveB_hashes_json": waveb._sha_text(waveb.HASHES_PATH)}
    return hashlib.sha256(json.dumps(h, sort_keys=True).encode()).hexdigest()


def write_hashes() -> dict:
    h = frozen_hashes()
    HASHES_PATH.parent.mkdir(parents=True, exist_ok=True)
    HASHES_PATH.write_text(json.dumps(h, indent=1) + "\n", encoding="utf-8", newline="\n")
    return h


def assert_frozen() -> dict:
    """Wave B pins first (unchanged), then the Wave R pins."""
    waveb.assert_frozen()
    committed = json.loads(HASHES_PATH.read_text(encoding="utf-8"))
    here = frozen_hashes()
    bad = sorted(k for k in set(committed) | set(here) if committed.get(k) != here.get(k))
    if bad:
        raise RuntimeError(f"Wave R hashes differ from {HASHES_PATH.name} in: {bad}")
    return here


# --------------------------------------------------------------------------- #
# Pre-run checks                                                              #
# --------------------------------------------------------------------------- #


def git_state() -> dict:
    """HEAD, whether HEAD contains src/waver.py, and whether the tree is dirty outside
    data/results_waveR/. None where git is unavailable (Kaggle upload)."""
    def git(*args):
        return subprocess.run(["git", "-C", str(_REPO), *args], capture_output=True, text=True)
    try:
        head = git("rev-parse", "HEAD")
    except Exception:  # noqa: BLE001
        return {"commit": None, "waver_in_commit": None, "dirty": None}
    if head.returncode != 0:
        return {"commit": None, "waver_in_commit": None, "dirty": None}
    commit = head.stdout.strip()
    has = git("cat-file", "-e", f"{commit}:src/waver.py").returncode == 0
    st = git("status", "--porcelain", "--untracked-files=all", "--", ".", ":(exclude)data/results_waveR")
    return {"commit": commit, "waver_in_commit": has, "dirty": bool(st.stdout.strip())}


def preflight(real: bool, out_dir: Path, tier: str, allow_dirty: bool = False,
              attested_commit: Optional[str] = None) -> dict:
    assert_frozen()
    if time.time() < START_EPOCH.get(tier, 0):
        raise RuntimeError(f"Wave R start instant of {tier} ({ROSTER['start_instants'][tier]}) has not come; "
                           "no call is issued")
    if time.time() >= STOP_EPOCH[tier]:
        raise RuntimeError(f"Wave R stop instant of {tier} ({ROSTER['stop_instants'][tier]}) has passed; "
                           "no call is issued")
    g = git_state()
    if g["commit"] is None:
        if real and not attested_commit:
            raise RuntimeError("no git repository: a benchmark run needs the commit attested by the notebook "
                               "after the hash check")
        g = {"commit": attested_commit or "unknown", "waver_in_commit": None, "dirty": None}
    else:
        if not g["waver_in_commit"] and (real or not allow_dirty):
            raise RuntimeError(f"HEAD {g['commit'][:12]} does not contain src/waver.py; commit first")
        if g["dirty"] and (real or not allow_dirty):
            raise RuntimeError("working tree is dirty (outside data/results_waveR/); commit first"
                               + ("" if real else " or pass --allow-dirty for a dry run"))
    if real:
        if Path(out_dir).resolve() == DRYRUN_DIR.resolve():
            raise RuntimeError("a benchmark run cannot write to the Wave R dry-run directory")
        waveb.assert_no_dryrun_rows(Path(out_dir))
    return g


def assert_prereg_tag(commit: Optional[str], has_git: bool = True) -> str:
    """No Wave R benchmark call unless the commit carries waveR-prereg in the public
    repository; without git (Kaggle) the uploaded docs/wave_r/hashes.json must also equal
    the one at that commit there. GitHub unreachable: no call."""
    if commit and waveb.public_tag_commit(PREREG_TAG) == commit:
        if not has_git and waveb.public_file_sha(commit, "docs/wave_r/hashes.json") != waveb._sha_text(HASHES_PATH):
            raise RuntimeError("the uploaded docs/wave_r/hashes.json is not the one of the public tagged commit")
        return PREREG_TAG
    raise RuntimeError(f"commit {str(commit)[:12]} does not carry {PREREG_TAG} in the public repository "
                       f"github.com/{waveb.PUBLIC_REPO} (or GitHub is unreachable); no Wave R benchmark call")


# ---- Kaggle GPU-hour meter (the Wave B meter, tier "RK") -------------------


def quota_state(dirs: Iterable[Path], exclude: Iterable[str] = ()) -> dict:
    m = waveb.gpu_hours_used([Path(d) for d in dirs], "RK", exclude)
    b = float(ROSTER["kaggle_gpu_hours"])
    m.update(budget_hours=b, remaining_hours=b - m["hours_used"], exhausted=m["hours_used"] >= b)
    return m


def assert_quota(dirs: Iterable[Path], session_id: Optional[str] = None) -> dict:
    st = quota_state(dirs, exclude=[session_id] if session_id else ())
    if st["n_dry_sessions"] < 1:
        raise RuntimeError("the Wave R meter holds no DRY session (SESSIONS.ndjson): attach the Wave R DRY output")
    if st["exhausted"]:
        raise RuntimeError(f"Wave R Kaggle GPU hours used up: {st['hours_used']:.2f} h of {st['budget_hours']} h; "
                           "no further Wave R Kaggle call")
    return st


def session_refusal(remaining_hours: float) -> Optional[str]:
    need = waveb.SESSION_RESERVE_S + waveb.SESSION_SETUP_S
    if remaining_hours * 3600 < need:
        return (f"Wave R Kaggle hours left ({remaining_hours:.2f} h) are below the session reserve plus setup "
                f"({need / 3600:.2f} h): this session is refused")
    return None


def tier_k_need(projection_path: Path) -> float:
    """Tier K's projected remaining hours from Wave B's PROJECTION_K.ndjson: the largest
    cumulative_wall_hours over the steps of its last line (steps accumulate in run order)."""
    lines = [ln for ln in Path(projection_path).read_text(encoding="utf-8").splitlines() if ln.strip()]
    steps = json.loads(lines[-1]).get("steps", {})
    return max((float(st.get("cumulative_wall_hours") or 0.0) for st in steps.values()), default=0.0)


def tier_k_priority(quota_left_h: Optional[float], tier_k_remaining_h: Optional[float], session_h: float,
                    tier_k_done: bool, now: Optional[float] = None) -> dict:
    """Wave B Tier K goes first on the shared Kaggle quota (pre-registration section 4): a Wave R
    Kaggle session, DRY included, starts only once Wave B Tier K is finished (waveb_tier_done:
    every Tier K step complete, or Wave B closed) or Wave B's stop instant (waveb.STOP_EPOCH,
    29 Dec 2026 23:59 ET) has passed, and only if this session's hours fit in the week's quota
    left less a margin of PRIORITY_MARGIN_H. tier_k_remaining_h (tier_k_need of the latest
    PROJECTION_K.ndjson) is logged only. The notebook enforces the result and logs it."""
    now = time.time() if now is None else now
    inputs = {"quota_left_h": quota_left_h, "tier_k_remaining_h": tier_k_remaining_h, "session_h": session_h,
              "tier_k_done": tier_k_done, "margin_h": PRIORITY_MARGIN_H, "now": now}
    if not tier_k_done and now < waveb.STOP_EPOCH:
        return {"ok": False, "inputs": inputs,
                "reason": "Wave B Tier K is not finished and the Wave B stop instant has not passed"}
    if quota_left_h is None or float(quota_left_h) - float(session_h) - PRIORITY_MARGIN_H < 0:
        return {"ok": False, "inputs": inputs, "reason": "quota left does not cover this session and the margin"}
    return {"ok": True, "inputs": inputs,
            "reason": "Wave B Tier K is finished" if tier_k_done else "Wave B stop instant has passed"}


def waveb_tier_done(waveb_raw: Optional[Path], tier: str) -> dict:
    """Whether a Wave B tier is finished, from a Wave B raw or output directory (read only):
    Wave B is closed (RUN_CLOSED.json), or the tier's stop point, counted as the Wave B
    run-order gate counts it (waveb_analysis.run_progress), is 'every step complete' AND no
    planned key of the tier is error-only (so Wave B's own re-issue pass, decision G5, comes
    first; error-only keys that never clear leave the tier unfinished until its stop instant)."""
    if waveb_raw is None or not Path(waveb_raw).is_dir():
        return {"done": False, "basis": f"Wave B directory {waveb_raw} not found"}
    raw = Path(waveb_raw)
    if waveb.run_closed([raw]) is not None:
        return {"done": True, "basis": "Wave B RUN_CLOSED.json"}
    from src import waveb_analysis as A
    records, rep = A.load_calls(sorted(raw.glob("*__*__T*.jsonl")))
    prog = A.run_progress(records, error_only=rep["error_only"], withdrawn=waveb.withdrawn_judges([raw]),
                          overflow=rep["overflow"])[tier]
    n_err = sum(st.get("error_only", 0) for st in prog["steps"].values())
    done = prog["stop_point"] == "every step complete" and n_err == 0
    return {"done": done, "basis": f"Wave B tier {tier} stop point {prog['stop_point']}, {n_err} error-only keys"}


def assert_tier_l_done(waveb_raw: Optional[Path]) -> dict:
    """No Wave R laptop call (DRY included) until Wave B Tier L is finished (waveb_tier_done:
    Wave B closed, or every Tier L step complete with no error-only key). Reads the Wave B raw
    directory; writes nothing there; computes call counts only."""
    if waveb_raw is None or not Path(waveb_raw).is_dir():
        raise RuntimeError(f"Wave B raw directory {waveb_raw} not found: the Tier L gate cannot be checked")
    st = waveb_tier_done(Path(waveb_raw), "L")
    if not st["done"]:
        raise RuntimeError(f"Wave B Tier L is not finished ({st['basis']}); no Wave R laptop call")
    return {"ok": True, "basis": st["basis"]}


# --------------------------------------------------------------------------- #
# Admission (rules a to d, mechanical, from the DRY output)                   #
# --------------------------------------------------------------------------- #


def _arm_think(spec: dict):
    return waveb._think_value(spec, "effort" if spec.get("think_switch") == "effort" else "off")


def required_ctx(spec: dict) -> int:
    return waveb.budget_for(spec, BENCH_DESIGN, _arm_think(spec))["num_ctx"]


def _ps_entry(tag: str, url: Optional[str] = None) -> Optional[dict]:
    for m in waveb._get((url or waveb.OLLAMA_URL) + "/api/ps").get("models", []):
        if m.get("name") == tag or m.get("model") == tag:
            return m
    return None


def fit_check(judge: str, spec: Optional[dict] = None, url: Optional[str] = None, out_dir: Optional[Path] = None,
              call=None, ps=None) -> dict:
    """Rule a: a warm-up call at the arm's context (non-benchmark prompt), then /api/ps;
    the judge fits if every byte of the loaded model is in GPU memory (size_vram >= size).
    One record per check in FIT.ndjson of the dry-run directory. A failed load or call is
    recorded as not fitting, with the error."""
    spec = dict(spec or judge_spec(judge))
    think = _arm_think(spec)
    ctx = required_ctx(spec)
    opts = dict(waveb.sampler(0.0, waveb.SEED, think, waveb.budget_for(spec, BENCH_DESIGN, think)),
                num_predict=waveb.HEALTH_PROBE_NUM_PREDICT)
    call = call or (lambda: waveb.ollama_call(spec["tag"], waveb.PROBE_PROMPT, opts, think,
                                              timeout=waveb.TIMEOUT_TS_S, url=url))
    ps = ps or (lambda: _ps_entry(spec["tag"], url))
    rec = {"check": "fit", "judge": judge, "tag": spec["tag"], "num_ctx": ctx, "placement": spec.get("placement"),
           "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "dry_run": True, "error": None,
           "waveR_hashes_sha256": waveb._sha_text(HASHES_PATH)}
    # the lock and /api/ps are taken outside the recorded part: a lock clash or an
    # unreachable /api/ps raises and records nothing; only the warm-up call's own error
    # (a failed load, a timeout) is recorded as not fitting
    with waveb._Lock(waveb.server_lock_path(url), ".lock"):
        try:
            call()
            call_err = None
        except Exception as exc:  # noqa: BLE001
            if _connection_lost(exc):
                raise   # the server itself is gone: no fit record (dry_session records a halt)
            call_err = f"{type(exc).__name__}: {exc}"[:300]
        e = ps() if call_err is None else None
    if call_err is not None:
        rec.update(size=None, size_vram=None, context_length=None, fits=False, error=call_err)
    else:
        size = (e or {}).get("size")
        vram = (e or {}).get("size_vram")
        rec.update(size=size, size_vram=vram, context_length=(e or {}).get("context_length"),
                   fits=bool(e) and bool(size) and vram is not None and vram >= size)
        if not e:
            rec["error"] = "model not listed by /api/ps after the warm-up call"
    rec.update(gpu=waveb._gpu_name(), ts=datetime.now(timezone.utc).isoformat())
    d = Path(out_dir or DRYRUN_DIR)
    d.mkdir(parents=True, exist_ok=True)
    waveb._append_jsonl(rec, d / FIT_FILE)
    return rec


def _fit_records(judge: str, dry_dir: Path) -> List[dict]:
    p = Path(dry_dir) / FIT_FILE
    if not p.exists():
        return []
    hsha = waveb._sha_text(HASHES_PATH)   # only fit records written by the pinned code count
    return [r for r in waveb._load_jsonl(p) if r.get("judge") == judge and r.get("check") == "fit"
            and r.get("waveR_hashes_sha256") == hsha]


def dry_complete(judge: str, spec: dict, dry_dir: Path) -> bool:
    """Every DRY call key of every arm of the judge has a record (success or error row), and
    its sampler-check summary exists."""
    seen = waveb._keys_by_file([Path(dry_dir)])
    for arm in spec["arms"]:
        for c in waveb.cells_for(spec, arm):
            want = {waveb.call_key(x, c["condition"]) for x in waveb.iter_calls(DRY_DESIGN)}
            if want - seen.get(waveb.out_path(judge, DRY_DESIGN, c["condition"], Path(".")).name, set()):
                return False
    sc = Path(dry_dir) / f"{judge}__SAMPLERCHECK.jsonl"
    return sc.exists() and '"sampler_summary"' in sc.read_text(encoding="utf-8")


def live_admission(judge: str, spec: Optional[dict], dry_dir: Path) -> dict:
    """The admission rules computed from the DRY output as it stands: rule a (the EARLIEST
    fit record at the arm's context, by time), rule b (the single DRY digest equals the
    digest pinned in the roster), rules c and d and the sampler check
    (parser_audit.wave_b_admission, frozen). Used once per judge, to write its verdict."""
    spec = dict(spec or judge_spec(judge))
    adm = parser_audit.wave_b_admission(Path(dry_dir)).get(judge)
    fits = sorted((r for r in _fit_records(judge, dry_dir) if r.get("num_ctx") == required_ctx(spec)),
                  key=lambda r: r.get("ts") or "")
    first_fit = fits[0] if fits else None
    rule_a = bool(first_fit and first_fit.get("fits"))
    rule_b = bool(adm and adm.get("single_digest") and adm.get("digest_to_pin") == spec["digest"])
    cd = bool(adm and adm.get("passes_c_d_and_sampler_check"))
    reasons = []
    hsha = waveb._sha_text(HASHES_PATH)
    off = sorted({r.get("waveR_hashes_sha256") for f in Path(dry_dir).glob(f"{judge}__{DRY_DESIGN}__*.jsonl")
                  for r in waveb._load_jsonl(f)} - {hsha})
    if off:   # DRY rows written by other code than the pinned (tagged) one
        reasons.append(f"DRY rows carry Wave R hashes {off}, not the pinned {hsha[:12]}")
    if not adm:
        reasons.append("no DRY rows")
    if not rule_a:
        reasons.append("rule a: no fit record at context %d, or it does not fit" % required_ctx(spec))
    if adm and not rule_b:
        reasons.append(f"rule b: DRY digests {adm.get('dry_digests')} are not the pinned {spec['digest']}")
    if adm and not cd:
        reasons.append("rules c/d, sampler check or single digest failed (parser_audit.wave_b_admission)")
    return {"judge": judge, "admitted": bool(adm) and rule_a and rule_b and cd and not off, "rule_a": rule_a,
            "rule_a_record": first_fit, "rule_b": rule_b, "rules_c_d_sampler": cd, "wave_b_admission": adm,
            "dry_complete": dry_complete(judge, spec, Path(dry_dir)), "reasons": reasons}


def _verdicts(judge: str, dry_dir: Path) -> List[dict]:
    p = Path(dry_dir) / VERDICT_FILE
    rows = [r for r in waveb._load_jsonl(p) if r.get("judge") == judge] if p.exists() else []
    return sorted(rows, key=lambda r: r.get("ts") or "")


def record_verdict(dry_dir: Path, judge: str, admitted: bool, basis: str, detail: Optional[dict] = None) -> dict:
    """Freeze a judge's DRY decision. The earliest verdict record is final; no DRY call of
    the judge is issued after it."""
    rec = {"judge": judge, "admitted": bool(admitted), "basis": basis, "detail": detail,
           "ts": datetime.now(timezone.utc).isoformat()}
    Path(dry_dir).mkdir(parents=True, exist_ok=True)
    waveb._append_jsonl(rec, Path(dry_dir) / VERDICT_FILE)
    return rec


def record_not_run(dry_dir: Path, judge: str, note: str) -> dict:
    """A judge that is not run (its licence fails at the pull, or the owner refuses the pull;
    pre-registration section 7) gets a final not-admitted verdict, so no tier waits on it.
    Written only from the tagged, clean tree (CLI --not-run), never over an existing verdict."""
    if not note.strip():
        raise RuntimeError("a not-run verdict needs a note that states the reason")
    if _verdicts(judge, dry_dir):
        raise RuntimeError(f"{judge} already has a DRY verdict")
    return record_verdict(dry_dir, judge, False, f"not run: {note.strip()}", None)


def apply_dry_cap(dry_dir: Path) -> Dict[str, dict]:
    """A judge with no DRY verdict after MAX_DRY_SESSIONS attempts (sessions that passed the
    digest, server-version and rule b checks; the attempt row is written before the fit
    check) gets a not-admitted verdict. Applied when DRY outputs are merged
    (every Kaggle session, before the install) and at the start of a DRY session, so no
    further session is spent on that judge."""
    ap = Path(dry_dir) / ATTEMPT_FILE
    if not ap.exists():
        return {}
    by: Dict[str, set] = {}
    for r in waveb._load_jsonl(ap):
        by.setdefault(r["judge"], set()).add(r["session_id"])
    out = {}
    for j, sids in sorted(by.items()):
        if len(sids) >= MAX_DRY_SESSIONS and not _verdicts(j, dry_dir):
            out[j] = record_verdict(dry_dir, j, False, f"no DRY verdict after {MAX_DRY_SESSIONS} DRY sessions",
                                    {"sessions": sorted(sids)})
    return out


def finalize_dry(judge: str, dry_dir: Path, spec: Optional[dict] = None) -> Optional[dict]:
    """Write the verdict when the rules decide it: the first fit record failed, or the DRY is
    complete. Otherwise None (the DRY is not finished)."""
    if _verdicts(judge, dry_dir):
        return _verdicts(judge, dry_dir)[0]
    live = live_admission(judge, spec, dry_dir)
    if live["rule_a_record"] and not live["rule_a"]:
        return record_verdict(dry_dir, judge, False, "rule a failed (first fit record)", live)
    if live["rule_a"] and live["dry_complete"]:
        basis = "DRY complete" if live["admitted"] else "DRY complete; " + "; ".join(map(str, live.get("reasons") or []))
        return record_verdict(dry_dir, judge, live["admitted"], basis[:300], live)
    hsha = waveb._sha_text(HASHES_PATH)
    t0_err = [r for f in Path(dry_dir).glob(f"{judge}__{DRY_DESIGN}__*.jsonl") for r in waveb._load_jsonl(f)
              if r.get("temperature") == 0.0 and r.get("error") is not None
              and r.get("waveR_hashes_sha256") == hsha]
    if live["rule_a"] and t0_err:   # DRY error rows are final: rule c (every T0 DRY call returned) cannot pass
        return record_verdict(dry_dir, judge, False, "rule c cannot pass: a temperature-0 DRY call failed", live)
    return None


def record_dry_halt(dry_dir: Path, judge: str, session_id: Optional[str], reason: str) -> Optional[dict]:
    """A DRY session of the judge stopped without a verdict (a failed pull, a stall, a server
    failure). Halts in HALT_SESSIONS distinct sessions at least an hour apart, with no
    verdict, freeze the judge as not admitted, so no tier waits on it forever."""
    rec = {"judge": judge, "session_id": session_id or waveb.PROCESS_SESSION, "reason": str(reason)[:300],
           "ts": datetime.now(timezone.utc).isoformat()}
    Path(dry_dir).mkdir(parents=True, exist_ok=True)
    waveb._append_jsonl(rec, Path(dry_dir) / HALT_FILE)
    rows = [r for r in waveb._load_jsonl(Path(dry_dir) / HALT_FILE) if r.get("judge") == judge]
    first = {}
    for r in sorted(rows, key=lambda r: r["ts"]):
        first.setdefault(r.get("session_id"), datetime.fromisoformat(r["ts"]).timestamp())
    kept, last = 0, None
    for t in sorted(first.values()):
        if last is None or t - last >= 3600:
            kept, last = kept + 1, t
    if kept >= HALT_SESSIONS and not _verdicts(judge, dry_dir):
        return record_verdict(dry_dir, judge, False, f"DRY halted in {kept} sessions", {"halts": rows})
    return None


def admission(judge: str, spec: Optional[dict], dry_dir: Path) -> dict:
    """The judge's frozen DRY decision: its earliest verdict record (record_verdict). Without
    one the judge has no DRY verdict and is not admitted."""
    v = _verdicts(judge, dry_dir)
    if v:
        return {"judge": judge, "admitted": v[0]["admitted"], "has_dry_verdict": True, "basis": v[0]["basis"],
                "verdict": v[0], "reasons": (v[0].get("detail") or {}).get("reasons", [v[0]["basis"]])}
    return {"judge": judge, "admitted": False, "has_dry_verdict": False, "basis": None, "verdict": None,
            "reasons": ["no DRY verdict yet"]}


# --------------------------------------------------------------------------- #
# Run order (pre-registration section 4)                                      #
# --------------------------------------------------------------------------- #


def cell_rank(spec: dict, arm: str) -> Tuple[int, int]:
    """Cells run in order of (judge priority, arm): a judge's T0 and T07 both precede the next
    judge's. The run order is the cut order reversed."""
    return (int(spec["priority"]), ARM_RANK[arm])


def planned_keys(cond: str) -> set:
    return {waveb.call_key(c, cond) for c in waveb.iter_calls(BENCH_DESIGN)}


def tier_cells(tier: str, admitted: Iterable[str], withdrawn: Iterable[str] = ()) -> List[tuple]:
    """(rank, judge, cell) for every planned benchmark cell of the tier: admitted judges only,
    withdrawn judges none."""
    admitted, withdrawn = set(admitted), set(withdrawn)
    out = []
    for name, sp in sorted(tier_judges(tier).items()):
        if name not in admitted or name in withdrawn:
            continue
        for a in sp["arms"]:
            for c in waveb.cells_for(sp, a):
                out.append((cell_rank(sp, a), name, c))
    return sorted(out, key=lambda x: (x[0], x[1]))


def assert_all_dry_done(tier: str, dry_dir: Path) -> Dict[str, dict]:
    """Every DRY session of a tier comes before its first benchmark call: every judge of the
    tier has a frozen DRY verdict (DRY_VERDICT.ndjson) in the attached DRY output."""
    adm = {j: admission(j, sp, dry_dir) for j, sp in tier_judges(tier).items()}
    missing = sorted(j for j, a in adm.items() if not a["has_dry_verdict"])
    if missing:
        raise RuntimeError(f"run order: the DRY output holds no verdict for {missing}; every {tier} DRY session "
                           "precedes the first benchmark call")
    return adm


def assert_order(tier: str, judge: str, arm: str, dirs: Iterable[Path], dry_dir: Path) -> None:
    """Refuse a cell while an earlier cell of the tier (smaller rank) of an admitted,
    non-withdrawn judge lacks a record (success or error row) for a planned call key."""
    dirs = [Path(d) for d in dirs]
    adm = assert_all_dry_done(tier, dry_dir)
    admitted = [j for j, a in adm.items() if a["admitted"]]
    mine = cell_rank(judge_spec(judge), arm)
    seen = waveb._keys_by_file(dirs)
    missing = []
    for rank, name, c in tier_cells(tier, admitted, waveb.withdrawn_judges(dirs)):
        if rank >= mine:
            continue
        have = seen.get(waveb.out_path(name, BENCH_DESIGN, c["condition"], Path(".")).name, set())
        lack = planned_keys(c["condition"]) - have
        if lack:
            missing.append(f"{name} {c['arm']} {c['condition']}: {len(lack)} calls")
    if missing:
        raise RuntimeError("Wave R run order: earlier cells are incomplete: " + "; ".join(missing[:8]))


def project_plan(tier: str, dirs: Iterable[Path], admitted: Iterable[str], throughput_dirs: Iterable[Path] = (),
                 note: str = "") -> dict:
    """Remaining calls and hours per cell from measured latencies (waveb._measured_seconds,
    at least waveb.MIN_MEASURED_CALLS calls, else waveb.ASSUMED_S_PER_CALL). Informs; cuts nothing."""
    dirs = [Path(d) for d in dirs]
    done = waveb._keys_by_file(dirs, success_only=True)
    lat = waveb._measured_seconds(dirs + [Path(d) for d in throughput_dirs])
    cells, total = [], 0.0
    for rank, name, c in tier_cells(tier, admitted, waveb.withdrawn_judges(dirs)):
        cond, kind = c["condition"], waveb._think_kind(c["condition"])
        have = done.get(waveb.out_path(name, BENCH_DESIGN, cond, Path(".")).name, set())
        rem = len(planned_keys(cond) - have)
        xs = lat.get((name, cond, "S"), [])
        if len(xs) >= waveb.MIN_MEASURED_CALLS[kind]:
            s, basis = sum(xs) / len(xs), f"measured ({len(xs)} calls)"
        else:
            s, basis = waveb.ASSUMED_S_PER_CALL[kind], f"assumed ({len(xs)} measured calls)"
        h = rem * s / 3600
        total += h
        cells.append({"judge": name, "condition": cond, "rank": list(rank), "remaining": rem,
                      "s_per_call": round(s, 3), "basis": basis, "hours": round(h, 3)})
    return {"wave": WAVE, "tier": tier, "logged_utc": datetime.now(timezone.utc).isoformat(), "note": note,
            "stop_instant": ROSTER["stop_instants"][tier], "cells": cells, "hours_serial": round(total, 3),
            "rule": "informative only: a cut is 'stop issuing'; whatever does not fit is cut from the end"}


def write_projection(out_dir: Path, proj: dict) -> Path:
    p = Path(out_dir) / f"PROJECTION_{proj['tier']}.ndjson"
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8") as f:
        f.write(json.dumps(proj, sort_keys=True) + "\n")
    return p


# --------------------------------------------------------------------------- #
# Runner                                                                      #
# --------------------------------------------------------------------------- #


def _run(*, judge: str, design: str, temperature: float, think, spec: dict, digest: Optional[str], call_fn,
         meta: dict, out_dir: Optional[Path] = None, dry_run: bool = False, limit_per_task: Optional[int] = None,
         deadline: Optional[float] = None, allow_dirty: bool = False, attested_commit: Optional[str] = None,
         prior_dirs: Optional[List[Path]] = None, dry_dir: Optional[Path] = None, server_url: Optional[str] = None,
         throughput_dirs: Optional[List[Path]] = None, session_id: Optional[str] = None, probe_fn=None,
         sleep: float = 0.0, waveb_raw: Optional[Path] = None) -> dict:
    """One registered Wave R cell of one judge. Mirrors waveb._run (issue order, seeds,
    sampler, budget, timeouts, retries, stall rule, log row, locks, resume) with the Wave R
    gates: Wave R hashes and Wave B hashes, Wave R stop instant, public tag waveR-prereg,
    Wave R meter, mechanical admission from the DRY output, pinned digest, Wave R run order."""
    tier = spec["tier"]
    if design not in (BENCH_DESIGN, DRY_DESIGN):
        raise ValueError(f"Wave R designs are {BENCH_DESIGN} and {DRY_DESIGN}")
    is_dry = dry_run or design == DRY_DESIGN or limit_per_task is not None
    if not is_dry and design != BENCH_DESIGN:
        raise ValueError("a benchmark run uses S120")
    if is_dry and design != DRY_DESIGN:
        raise ValueError("a dry run uses the DRY items, never S120")
    out_dir = Path(out_dir or (DRYRUN_DIR if is_dry else OUT_DIR))
    if is_dry and out_dir.resolve() == OUT_DIR.resolve():
        raise RuntimeError(f"dry-run output cannot go to the benchmark directory {OUT_DIR}")
    for d in [out_dir] + [Path(x) for x in prior_dirs or ()]:
        if "results_waveB" in Path(d).resolve().as_posix().split("/"):
            raise RuntimeError(f"{d}: Wave R never reads or writes Wave B result directories")
    g = preflight(real=not is_dry, out_dir=out_dir, tier=tier, allow_dirty=allow_dirty,
                  attested_commit=attested_commit)
    if tier == "RL":
        assert_tier_l_done(waveb_raw)
    think = waveb.resolve_think(spec, think)
    arm = waveb.resolve_cell(spec, design, temperature, think, "wa")
    if arm not in ALLOWED_ARMS:
        raise ValueError(f"{arm} is not a Wave R arm")
    gate_dirs = [out_dir] + [Path(x) for x in prior_dirs or ()]
    if is_dry and _verdicts(judge, out_dir):
        raise RuntimeError(f"{judge} has a DRY verdict; no further DRY call")
    if not is_dry:
        if waveb.run_closed(gate_dirs) is not None:
            raise RuntimeError("Wave R is closed (RUN_CLOSED.json); no benchmark call is issued")
        assert_prereg_tag(g["commit"], has_git=g.get("waver_in_commit") is not None)
        if tier == "RK":
            assert_quota(gate_dirs + [Path(d) for d in throughput_dirs or ()], session_id)
        if dry_dir is None:
            raise RuntimeError("a Wave R benchmark run needs the DRY output (admission is read from it)")
        adm = admission(judge, spec, Path(dry_dir))
        if not adm["admitted"]:
            raise RuntimeError(f"{judge} is not admitted: {'; '.join(adm['reasons'])}")
        if judge in waveb.withdrawn_judges(gate_dirs):
            raise RuntimeError(f"{judge} was withdrawn ({waveb.withdrawn_judges(gate_dirs)[judge].get('reason')}); "
                               "no further call")
        if digest is None:
            raise RuntimeError(f"{spec['tag']}: the server lists no digest; not drift, nothing withdrawn")
        if digest != spec["digest"]:
            waveb.record_withdrawal(out_dir, judge, spec, digest)
            raise RuntimeError(f"{spec['tag']}: digest {digest} is not the pinned {spec['digest']}; {judge} is "
                               "withdrawn from every remaining Wave R cell")
        assert_order(tier, judge, arm, gate_dirs, Path(dry_dir))
    waveb.assert_server(meta, "wa")
    cond = waveb.condition_tag(temperature, think, "wa")
    path = waveb.out_path(judge, design, cond, out_dir)
    stop = min(deadline, STOP_EPOCH[tier]) if deadline else STOP_EPOCH[tier]
    reasoning = bool(spec.get("reasoning"))
    tmo = waveb.timeout_for(think, reasoning, design)
    budget = waveb.budget_for(spec, design, think)
    system_text = waveb.SYSTEM_PROMPTS["wa"]
    csha, rsha = code_sha256(), roster_sha256()
    hsha = waveb._sha_text(HASHES_PATH)
    n_new = n_err = 0
    projection = None
    stall = waveb.StallRule(probe_fn)
    last_beat = time.time()

    def project(note):
        adm_now = [j for j, a in assert_all_dry_done(tier, Path(dry_dir)).items() if a["admitted"]]
        proj = project_plan(tier, gate_dirs, adm_now, throughput_dirs or [Path(dry_dir)],
                            note=f"{judge} {cond}: {note}")
        write_projection(out_dir, proj)
        return proj
    with waveb._Lock(waveb.server_lock_path(server_url), ".lock"), waveb._Lock(path):
        merged = waveb.merge_prior(path, prior_dirs, real=not is_dry)
        # DRY: a call key is issued once (an error row is final); benchmark: Wave B resume
        done = ({r["call_key"] for r in waveb._load_jsonl(path)} if is_dry and path.exists()
                else waveb.completed_keys(path))
        todo = [c for c in waveb._select(waveb.iter_calls(design), limit_per_task, None)
                if waveb.call_key(c, cond) not in done]
        persistent = ({r["call_key"] for r in waveb._load_jsonl(path)
                       if r.get("error") is not None and r.get("timeout_exhausted")} - done) if path.exists() else set()
        if not is_dry:
            projection = project("before the run")
        for c in todo:
            key = waveb.call_key(c, cond)
            if time.time() >= stop:
                break
            seed = waveb.call_seed(waveb.SEED, key, fresh=temperature > 0)
            opts = waveb.sampler(temperature, seed, think, budget)
            err, t_out = None, False
            try:
                res = call_fn(c["prompt"], opts, think, tmo, system_text)
            except Exception as exc:  # noqa: BLE001
                kinds = getattr(exc, "waveb_attempt_timeouts", None)
                res, err = dict(waveb.EMPTY_RES), f"{type(exc).__name__}: {exc}"
                t_out = all(kinds) if kinds else waveb._is_timeout(exc)
                if kinds:
                    res["attempts"] = len(kinds)
            rec = waveb.build_record(key=key, judge=judge, provider="ollama", model_requested=spec["tag"],
                                     digest=digest, quant=spec.get("quant"), c=c, design=design, res=res,
                                     err=err, think_req=think, temperature=temperature, seed=seed, opts=opts,
                                     commit=g["commit"], dry_run=is_dry, reasoning=reasoning, cond=cond, git=g,
                                     meta=meta, timeout_s=tmo, code_sha=csha, sys_prompt="wa",
                                     registered_arm=arm, roster_sha=rsha, timeout_exhausted=t_out)
            rec.update(wave=WAVE, wave_tier=tier, waveR_hashes_sha256=hsha)
            waveb._append_jsonl(rec, path)
            n_new += 1
            n_err += bool(err)
            if not is_dry and n_new % waveb.PROJECT_AFTER == 0:
                projection = project(f"after {n_new} calls of this run")
            if time.time() - last_beat >= waveb.HEARTBEAT_S:
                waveb.heartbeat(out_dir, session_id)
                last_beat = time.time()
            halt = None
            if err:
                halt = stall.failed(key, t_out, persistent=key in persistent)
            else:
                stall.ok()
            if halt:
                msg = f"{judge}: {halt['msg']} ({err[:120]})"
                if halt["server_failure"] and not is_dry:
                    waveb.record_serve_failure(out_dir, judge, spec, session_id, n_new - n_err, msg,
                                               probe=halt["probe"])
                    if waveb.serve_failure_check(judge, spec, out_dir, gate_dirs, digest):
                        msg += f"; {judge} is withdrawn from every remaining Wave R cell (server failure)"
                waveb.heartbeat(out_dir, session_id)
                raise (waveb.ServerFailure if halt["server_failure"] else StallHalt)(msg)
            if sleep:
                time.sleep(sleep)
        waveb.heartbeat(out_dir, session_id)
    return {"new": n_new, "errors": n_err, "merged": merged, "path": str(path), "dry_run": is_dry,
            "condition": cond, "arm": arm, "projection": projection}


def run_local(judge: str, arm: str, *, dry_run: bool = False, url: Optional[str] = None,
              spec: Optional[dict] = None, **kw) -> dict:
    """Run one registered arm (T0 or T07) of one Wave R judge against an Ollama server.
    Dry run: the DRY items of the same arm."""
    spec = dict(spec or judge_spec(judge))
    if arm not in spec["arms"]:
        raise ValueError(f"{judge}: {arm} is not one of its arms {spec['arms']}")
    (cell,) = waveb.cells_for(spec, arm)
    digest = waveb.ollama_digest(spec["tag"], url)
    if digest is None:
        raise RuntimeError(f"{spec['tag']} is not installed in Ollama")
    meta = waveb.ollama_server_meta(spec["tag"], url)
    meta["reasoning_effort"] = spec.get("reasoning_effort")
    meta["placement"] = spec.get("placement")

    def call_fn(prompt, opts, think, tmo, system):
        return waveb.ollama_call(spec["tag"], prompt, opts, think, timeout=tmo, system=system, url=url)
    return _run(judge=judge, design=DRY_DESIGN if dry_run else BENCH_DESIGN, temperature=cell["temperature"],
                think=cell["think"], spec=spec, digest=digest, call_fn=call_fn, meta=meta, dry_run=dry_run,
                server_url=url, probe_fn=lambda: waveb.health_probe(spec, url), **kw)


def dry_session(judge: str, *, url: Optional[str] = None, out_dir: Optional[Path] = None,
                session_id: Optional[str] = None, **kw) -> dict:
    """The whole DRY of one judge, in this order: the pre-run checks; the served digest
    against the pinned one (a different digest is a not-admitted verdict, rule b, with no
    call); the fit check (rule a; the earliest record is final; a failure is a not-admitted
    verdict with no further call); the sampler check (waveb.sampler_check, frozen; once per
    judge); every arm on the DRY items (each key issued once); then the verdict. A session
    cut before the DRY is complete records no verdict and is resumed; a stall or a server
    failure is recorded as a halt (record_dry_halt). No DRY call after a verdict."""
    spec = judge_spec(judge)
    out_dir = Path(out_dir or DRYRUN_DIR)
    if kw.pop("allow_dirty", False):
        raise RuntimeError("a Wave R DRY session runs only from the tagged, clean tree")
    g = preflight(real=False, out_dir=out_dir, tier=spec["tier"], allow_dirty=False,
                  attested_commit=kw.get("attested_commit"))
    assert_prereg_tag(g["commit"], has_git=g.get("waver_in_commit") is not None)   # DRY after the tag only
    if spec["tier"] == "RL":
        assert_tier_l_done(kw.get("waveb_raw"))
    with waveb._Lock(waveb.server_lock_path(url), ".lock"):   # a clash raises here and records nothing
        pass
    if waveb.run_closed([out_dir, Path(kw.pop("raw_dir", None) or OUT_DIR)]) is not None:
        raise RuntimeError("Wave R is closed (RUN_CLOSED.json); no DRY call")
    capped = apply_dry_cap(out_dir)
    if judge in capped:
        return {"judge": judge, "verdict": capped[judge], "admission": admission(judge, spec, out_dir)}
    try:
        return _dry_steps(judge, spec, url, out_dir, session_id, kw)
    except _UNREACHABLE + (RuntimeError,) as exc:
        kaggle_missing = spec["tier"] == "RK" and "is not installed in Ollama" in str(exc)
        if isinstance(exc, RuntimeError) and "version None" not in str(exc) and not kaggle_missing:
            if not _verdicts(judge, out_dir):   # rows already written may decide (rule c) before the refusal
                finalize_dry(judge, out_dir, spec)
            raise   # a gate refusal or a verdict-time refusal: not a halt (on Kaggle, a model the pull
                    # did not install is a failed pull, a halt)
        halt = (f"{'model not installed after the pull' if kaggle_missing else 'server unreachable'}: "
                f"{type(exc).__name__}: {exc}")[:300]
        if not _verdicts(judge, out_dir):   # rows already written may decide (rule c) first
            v = finalize_dry(judge, out_dir, spec)
            if v is not None:
                return {"judge": judge, "halt": halt, "verdict": v, "admission": admission(judge, spec, out_dir)}
        return {"judge": judge, "halt": halt, "verdict": record_dry_halt(out_dir, judge, session_id, halt),
                "admission": admission(judge, spec, out_dir)}


def _dry_steps(judge: str, spec: dict, url: str, out_dir: Path, session_id: Optional[str], kw: dict) -> dict:
    """The DRY steps after the gates (pre-registration section 3, steps 1 to 4)."""
    out = {"judge": judge}
    if _verdicts(judge, out_dir):
        raise RuntimeError(f"{judge} already has a DRY verdict; no further DRY call")
    digest = waveb.ollama_digest(spec["tag"], url)
    if digest is None:
        raise RuntimeError(f"{spec['tag']} is not installed in Ollama")
    waveb.assert_server(waveb.ollama_server_meta(spec["tag"], url), "wa")   # a gate: raises, records nothing
    if digest != spec["digest"]:
        out["verdict"] = record_verdict(out_dir, judge, False, "rule b: served digest is not the pinned one",
                                        {"served": digest, "pinned": spec["digest"]})
        out["admission"] = admission(judge, spec, out_dir)
        return out
    sid = session_id or waveb.PROCESS_SESSION   # an attempt: the gates passed and a call is about to be issued
    ap = out_dir / ATTEMPT_FILE
    if not (ap.exists() and any(r.get("judge") == judge and r.get("session_id") == sid for r in waveb._load_jsonl(ap))):
        waveb._append_jsonl({"judge": judge, "session_id": sid, "ts": datetime.now(timezone.utc).isoformat()}, ap)
    if not [r for r in _fit_records(judge, out_dir) if r.get("num_ctx") == required_ctx(spec)]:
        out["fit"] = fit_check(judge, spec, url=url, out_dir=out_dir)
    out["verdict"] = finalize_dry(judge, out_dir, spec)
    if out["verdict"]:
        out["admission"] = admission(judge, spec, out_dir)
        return out
    try:
        if "fit" not in out:   # resumed session: an unrecorded warm-up, so no DRY call meets a cold load
            think = _arm_think(spec)
            opts = dict(waveb.sampler(0.0, waveb.SEED, think, waveb.budget_for(spec, BENCH_DESIGN, think)),
                        num_predict=waveb.HEALTH_PROBE_NUM_PREDICT)
            with waveb._Lock(waveb.server_lock_path(url), ".lock"):
                try:
                    waveb.ollama_call(spec["tag"], waveb.PROBE_PROMPT, opts, think, timeout=waveb.TIMEOUT_TS_S,
                                      url=url)
                except Exception as exc:  # noqa: BLE001
                    if _connection_lost(exc):
                        raise
                    raise waveb.ServerFailure(f"warm-up failed: {type(exc).__name__}: {exc}") from exc
        sc = out_dir / f"{judge}__SAMPLERCHECK.jsonl"
        if not (sc.exists() and any('"sampler_summary"' in ln for ln in open(sc, encoding="utf-8"))):
            try:
                out["sampler_check"] = waveb.sampler_check(judge, out_dir=out_dir, spec=spec, url=url)
            except Exception as exc:  # noqa: BLE001
                if (isinstance(exc, RuntimeError) and any(m in str(exc) for m in _GATE_MESSAGES)
                        and "version None" not in str(exc)):   # no version read: the server is down, a halt
                    raise   # a gate refusal inside waveb.sampler_check (server version, server lock): not a halt
                raise waveb.ServerFailure(f"sampler check failed: {type(exc).__name__}: {exc}") from exc
        for arm in spec["arms"]:
            out[arm] = run_local(judge, arm, dry_run=True, url=url, out_dir=out_dir, session_id=session_id, **kw)
    except (StallHalt, waveb.ServerFailure) as exc:
        out["halt"] = f"{type(exc).__name__}: {exc}"[:300]
        out["verdict"] = (record_dry_halt(out_dir, judge, session_id, out["halt"])
                          or finalize_dry(judge, out_dir, spec))   # a failed temperature-0 DRY call decides now
        out["admission"] = admission(judge, spec, out_dir)
        return out
    out["verdict"] = finalize_dry(judge, out_dir, spec)
    out["admission"] = admission(judge, spec, out_dir)
    return out


# --------------------------------------------------------------------------- #
# Merging, import and closure                                                 #
# --------------------------------------------------------------------------- #


def _row_files(d: Path) -> List[str]:
    return sorted(p.name for p in Path(d).glob("*__*__T*.jsonl"))


def merge_all_prior(out_dir: Path, prior_dirs: Iterable[Path], real: bool = False) -> int:
    """Copy every earlier session's call rows (deduplicated on call key and time), WITHDRAWN,
    SESSIONS, SERVE_FAILURES and FIT records into out_dir. Sampler-check files are not call
    rows and are skipped (the Wave B DRY-only merge defect does not arise here)."""
    prior = [Path(d) for d in prior_dirs or ()]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    waveb.merge_withdrawals(out_dir, prior)
    waveb.merge_sessions(out_dir, prior)
    waveb._merge_ndjson(out_dir, prior, waveb.SERVE_FAILURES_FILE,
                        lambda r: (r.get("judge"), r.get("session_id"), r.get("ts")))
    waveb._merge_ndjson(out_dir, prior, FIT_FILE, lambda r: (r.get("judge"), r.get("num_ctx"), r.get("ts")))
    waveb._merge_ndjson(out_dir, prior, VERDICT_FILE, lambda r: (r.get("judge"), r.get("ts")))
    waveb._merge_ndjson(out_dir, prior, HALT_FILE, lambda r: (r.get("judge"), r.get("session_id"), r.get("ts")))
    waveb._merge_ndjson(out_dir, prior, ATTEMPT_FILE, lambda r: (r.get("judge"), r.get("session_id")))
    names = sorted({n for d in prior for n in _row_files(d)})
    return sum(waveb.merge_prior(out_dir / n, prior, real=real) for n in names)


def merge_dry_outputs(out_dir: Path, dry_dirs: Iterable[Path]) -> dict:
    """One DRY directory from several DRY sessions (one per judge on Kaggle): call rows,
    FIT and SESSIONS records as in merge_all_prior, and each judge's sampler-check file
    (copied whole from the first directory that holds its summary; never merged line by
    line, so a check is never counted twice). Admission and the meter read the result."""
    dirs = [Path(d) for d in dry_dirs or ()]
    out_dir = Path(out_dir)
    rows = merge_all_prior(out_dir, dirs, real=False)
    def first_ts(text):
        ts = [r.get("ts") for r in (json.loads(ln) for ln in text.splitlines() if ln.strip())
              if r.get("check") == "sampler" and r.get("ts")]
        return min(ts) if ts else ""
    best: Dict[str, Tuple[str, str]] = {}
    for d in dirs + [out_dir]:
        for f in sorted(Path(d).glob("*__SAMPLERCHECK.jsonl")):
            text = f.read_text(encoding="utf-8")
            if '"sampler_summary"' in text and (f.name not in best or first_ts(text) < best[f.name][0]):
                best[f.name] = (first_ts(text), text)
    copied = []
    for name, (_, text) in sorted(best.items()):     # the earliest complete check of each judge
        dst = out_dir / name
        if not dst.exists() or dst.read_text(encoding="utf-8") != text:
            dst.write_text(text, encoding="utf-8", newline="\n")
            copied.append(name)
    for j in sorted(all_judges()):   # after the sampler checks are in place   # verdicts the merged rows already decide, before any install
        if not _verdicts(j, out_dir):
            finalize_dry(j, out_dir, judge_spec(j))
    apply_dry_cap(out_dir)
    vp = out_dir / VERDICT_FILE
    if vp.exists():
        by: Dict[str, List[dict]] = {}
        for r in sorted(waveb._load_jsonl(vp), key=lambda r: r.get("ts") or ""):
            by.setdefault(r["judge"], []).append(r)
        bad = sorted(j for j, rs in by.items() if len(rs) > 1)
        late = []
        fp = out_dir / FIT_FILE
        if fp.exists():   # a judge fit-checked in two sessions: a branch (the earliest record stands)
            n_fit: Dict[str, int] = {}
            for r in waveb._load_jsonl(fp):
                n_fit[r["judge"]] = n_fit.get(r["judge"], 0) + 1
            late += [j for j, n in n_fit.items() if n > 1]
        for f in out_dir.glob(f"*__{DRY_DESIGN}__*.jsonl"):
            keys = [r.get("call_key") for r in waveb._load_jsonl(f)]
            if len(keys) != len(set(keys)):
                late.append(f.name.split("__")[0])   # a DRY key issued twice: a branch
        for j, rs in by.items():
            for f in out_dir.glob(f"{j}__{DRY_DESIGN}__*.jsonl"):
                if any((r.get("ts") or "") > rs[0]["ts"] for r in waveb._load_jsonl(f)):
                    late.append(j)
        if bad or late:
            # an earlier output was not attached to a later DRY session; the earliest verdict stands
            # (admission() reads only it) and the branch is reported in every session manifest
            conflicts = {"several_verdicts": bad, "rows_after_verdict_or_duplicate_keys": sorted(set(late)),
                         "rule": "the earliest verdict stands; the branch is reported in the paper"}
            waveb._append_jsonl(dict(conflicts, ts=datetime.now(timezone.utc).isoformat()),
                                out_dir / "DRY_CONFLICTS.ndjson")
            print("DRY branch conflict:", conflicts)
    return {"rows": rows, "sampler_checks": copied}


def import_output(raw_dir: Path, src_dirs: Iterable[Path]) -> dict:
    src = [Path(d) for d in src_dirs]
    rows = merge_all_prior(Path(raw_dir), src, real=True)
    return {"rows": rows, "withdrawn": sorted(waveb.withdrawn_judges([Path(raw_dir)]))}


def session_allowed(judge: str, raw_dir: Path, dry_dir: Path) -> dict:
    """Pre-registration section 4: a benchmark session runs the judge of the earliest cell
    that still has a call key without a record; once every cell of the tier has a record for
    every key, a final retry session of any admitted judge is allowed."""
    tc = tier_complete(judge_spec(judge)["tier"], raw_dir, dry_dir)
    open_cells = [r for r in tc["cells"] if r["with_record"] < r["planned"]]
    if not open_cells:
        n_err = 0
        for r in tc["cells"]:
            if r["judge"] == judge:
                f = Path(raw_dir) / waveb.out_path(judge, BENCH_DESIGN, r["condition"], Path(".")).name
                if f.exists():
                    keys = {x["call_key"] for x in waveb._load_jsonl(f) if "call_key" in x}
                    n_err += len(keys - waveb.completed_keys(f))
        return {"ok": judge in tc["admitted"] and n_err > 0, "error_only_keys": n_err,
                "reason": f"every cell has a record: final retry session ({n_err} error-only keys of {judge}; "
                          "one session per judge, in priority order)"}
    nxt = open_cells[0]["judge"]
    return {"ok": judge == nxt, "reason": f"the earliest cell with a key without a record is {nxt} "
            f"{open_cells[0]['condition']}"}


def laptop_run_allowed(judge: str, arm: str, raw_dir: Path, dry_dir: Path) -> dict:
    """Pre-registration section 4, laptop: a run of a cell that still has a key without a record
    is allowed (waver.assert_order keeps the arm order); a run of a cell whose keys all have
    records is a retry, allowed only once every cell of the tier has a record for every key and
    only if the cell has error-only keys."""
    spec = judge_spec(judge)
    cond = waveb.cells_for(spec, arm)[0]["condition"]
    tc = tier_complete(spec["tier"], raw_dir, dry_dir) if Path(raw_dir).is_dir() else {"cells": []}
    mine = [r for r in tc["cells"] if r["judge"] == judge and r["condition"] == cond]
    if not mine or mine[0]["with_record"] < mine[0]["planned"]:
        return {"ok": True, "reason": "cell has keys without a record"}
    if any(r["with_record"] < r["planned"] for r in tc["cells"]):
        return {"ok": False, "reason": "retry refused: another cell of the tier still has keys without a record"}
    f = Path(raw_dir) / waveb.out_path(judge, BENCH_DESIGN, cond, Path(".")).name
    keys = {x["call_key"] for x in waveb._load_jsonl(f) if "call_key" in x} if f.exists() else set()
    n_err = len(keys - waveb.completed_keys(f)) if f.exists() else 0
    return {"ok": n_err > 0, "error_only_keys": n_err,
            "reason": f"final retry of {judge} {arm}: {n_err} error-only keys (at most one retry run per arm)"}


def tier_complete(tier: str, raw_dir: Path, dry_dir: Path) -> dict:
    adm = {j: a for j, a in assert_all_dry_done(tier, dry_dir).items()}
    admitted = [j for j, a in adm.items() if a["admitted"]]
    seen = waveb._keys_by_file([Path(raw_dir)])
    rows = []
    for rank, name, c in tier_cells(tier, admitted, waveb.withdrawn_judges([Path(raw_dir)])):
        have = seen.get(waveb.out_path(name, BENCH_DESIGN, c["condition"], Path(".")).name, set())
        want = planned_keys(c["condition"])
        rows.append({"judge": name, "condition": c["condition"], "planned": len(want),
                     "with_record": len(want & have)})
    return {"tier": tier, "admitted": admitted, "cells": rows,
            "complete": all(r["with_record"] == r["planned"] for r in rows)}


def close_run(raw_dir: Path, reasons: Dict[str, str], dry_dir: Path, note: str = "") -> dict:
    """Write RUN_CLOSED.json into the Wave R raw directory, one checked reason per tier."""
    assert_frozen()
    raw_dir = Path(raw_dir)
    if (raw_dir / RUN_CLOSED_FILE).exists():
        raise RuntimeError("Wave R is already closed")
    checks = {}
    for tier in TIERS:
        r = reasons.get(tier)
        if r not in STOP_REASONS:
            raise ValueError(f"{tier}: reason must be one of {STOP_REASONS}")
        if r == "stop_instant" and time.time() < STOP_EPOCH[tier]:
            raise RuntimeError(f"{tier}: the stop instant has not passed")
        if r == "quota_exhausted":
            if tier != "RK":
                raise ValueError("quota_exhausted is a Kaggle (RK) reason")
            q = quota_state([raw_dir, Path(dry_dir)])
            if not q["exhausted"]:
                raise RuntimeError(f"RK: meter at {q['hours_used']:.2f} h of {q['budget_hours']} h, not exhausted")
            checks[tier] = {"meter": q["hours_used"]}
        if r == "every_step_complete":
            tc = tier_complete(tier, raw_dir, dry_dir)
            if not tc["complete"]:
                raise RuntimeError(f"{tier}: not every planned cell is complete")
            checks[tier] = tc
    for tier in TIERS:   # precedence: the first reason that holds is the one written
        try:
            esc = bool(tier_complete(tier, raw_dir, dry_dir)["complete"])
        except Exception:   # noqa: BLE001
            esc = False
        holds = {"every_step_complete": esc,
                 "quota_exhausted": tier == "RK" and bool(quota_state([raw_dir, Path(dry_dir)])["exhausted"]),
                 "stop_instant": time.time() >= STOP_EPOCH[tier], "owner": True}
        first = next(r for r in STOP_REASONS_ORDER if holds[r])
        if STOP_REASONS_ORDER.index(reasons[tier]) > STOP_REASONS_ORDER.index(first):
            raise RuntimeError(f"{tier}: '{first}' holds and takes precedence over '{reasons[tier]}'")
    if "owner" in reasons.values() and not note.strip():
        raise RuntimeError("an 'owner' closure needs a note that states the owner's reason")
    rec = {"wave": WAVE, "closed_utc": datetime.now(timezone.utc).isoformat(), "reasons": reasons,
           "checks": checks, "note": note}
    raw_dir.mkdir(parents=True, exist_ok=True)
    (raw_dir / RUN_CLOSED_FILE).write_text(json.dumps(rec, indent=1, default=str) + "\n", encoding="utf-8")
    return rec


# --------------------------------------------------------------------------- #
# CLI (laptop tier RL; the Kaggle tier RK is driven by the Wave R notebook)   #
# --------------------------------------------------------------------------- #


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description="JudgeSense Wave R runner (exploratory results for four additional judges).")
    p.add_argument("--judge", choices=sorted(ROSTER["judges"]))
    p.add_argument("--arm", choices=ALLOWED_ARMS)
    p.add_argument("--dry-session", action="store_true", help="sampler check, DRY arms, fit check, admission")
    p.add_argument("--admission", action="store_true", help="print the admission of every judge from --dry-dir")
    p.add_argument("--out-dir", default=None)
    p.add_argument("--dry-dir", default=str(DRYRUN_DIR))
    p.add_argument("--allow-dirty", action="store_true", help="dry runs only")
    p.add_argument("--write-hashes", action="store_true", help="recompute docs/wave_r/hashes.json (before the tag)")
    p.add_argument("--import-output", nargs="+", metavar="DIR", default=None)
    p.add_argument("--tier-k-need", metavar="PROJECTION_K", default=None,
                   help="print Tier K's projected remaining hours from Wave B's PROJECTION_K.ndjson")
    p.add_argument("--not-run", metavar="JUDGE", default=None,
                   help="final not-admitted verdict for a judge that is not run (licence or refused pull); needs --note")
    p.add_argument("--merge-dry", nargs="+", metavar="DIR", default=None,
                   help="merge Kaggle DRY outputs (waver_dryrun/) into --dry-dir")
    p.add_argument("--waveb-raw", default=str(WAVEB_RAW_DEFAULT),
                   help="Wave B raw directory, read only (laptop gate: Wave B Tier L finished)")
    p.add_argument("--close-run", nargs=2, metavar=("REASON_RK", "REASON_RL"), default=None)
    p.add_argument("--note", default="")
    p.add_argument("--yes", action="store_true", help="issue calls (otherwise print the plan only)")
    a = p.parse_args(argv)
    if a.write_hashes:
        print(json.dumps(write_hashes(), indent=1))
        return 0
    if a.admission:
        print(json.dumps({j: admission(j, None, Path(a.dry_dir)) for j in sorted(ROSTER["judges"])},
                         indent=1, default=str))
        return 0
    if a.tier_k_need:
        print(tier_k_need(Path(a.tier_k_need)))
        return 0
    if a.not_run or a.merge_dry:   # both can write verdicts: only from the tagged, clean tree
        assert_frozen()
        g = git_state()
        if g["commit"] is None or g["dirty"]:
            raise RuntimeError("--not-run and --merge-dry run only from a clean git checkout of the tagged commit")
        assert_prereg_tag(g["commit"], has_git=True)
    if a.not_run:
        print(json.dumps(record_not_run(Path(a.dry_dir), (judge_spec(a.not_run), a.not_run)[1], a.note or ""),
                         indent=1))
        return 0
    if a.merge_dry:
        print(json.dumps(merge_dry_outputs(Path(a.dry_dir), [Path(d) for d in a.merge_dry]), indent=1))
        return 0
    if a.import_output:
        print(json.dumps(import_output(Path(a.out_dir) if a.out_dir else OUT_DIR,
                                       [Path(d) for d in a.import_output]), indent=1))
        return 0
    if a.close_run:
        print(json.dumps(close_run(Path(a.out_dir) if a.out_dir else OUT_DIR,
                                   {"RK": a.close_run[0], "RL": a.close_run[1]}, Path(a.dry_dir), a.note),
                         indent=1, default=str))
        return 0
    if not a.judge:
        p.error("--judge is required")
    spec = judge_spec(a.judge)
    if spec["tier"] != "RL":
        p.error(f"{a.judge} is a Kaggle (RK) judge: run it from the Wave R notebook")
    n = sum(1 for _ in waveb.iter_calls(DRY_DESIGN if a.dry_session else BENCH_DESIGN))
    print(f"{a.judge}: {'DRY session' if a.dry_session else a.arm}, {n} calls per arm")
    if not a.yes:
        print("plan only; pass --yes to issue calls (local, free; needs the owner's yes for this run).")
        return 0
    if a.dry_session:
        print(json.dumps(dry_session(a.judge, out_dir=Path(a.out_dir) if a.out_dir else None,
                                     session_id=waveb.PROCESS_SESSION, waveb_raw=Path(a.waveb_raw)),
                         indent=1, default=str))
        return 0
    if not a.arm:
        p.error("--arm is required")
    ok = laptop_run_allowed(a.judge, a.arm, Path(a.out_dir) if a.out_dir else OUT_DIR, Path(a.dry_dir))
    print("laptop run order:", ok)
    if not ok["ok"]:
        p.error(ok["reason"])
    print(run_local(a.judge, a.arm, out_dir=Path(a.out_dir) if a.out_dir else None, dry_dir=Path(a.dry_dir),
                    waveb_raw=Path(a.waveb_raw)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
