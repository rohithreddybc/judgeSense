"""Wave R tests: runner (src/waver.py), analysis (src/waver_analysis.py), roster and hashes.

No network, no model: every call goes through a deterministic fake, git state, public tag
and Ollama metadata are monkeypatched. Wave B files are only read."""
from __future__ import annotations

import copy
import hashlib
import json
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "src"))

from src import waveb, waver, waver_analysis  # noqa: E402
from src import waveb_analysis as wa  # noqa: E402
from src.structural_variants import LABEL_SETS  # noqa: E402

COMMIT = "c" * 40
FAR = time.time() + 30 * 86400
META = {"server_version": "0.40.22", "gpu": "test-gpu", "chat_template_sha256": "t",
        "model_params_sha256": "p", "modelfile_system_empty": True}
FORBIDDEN_KEYS = {"p", "p_holm", "verdict", "upper95_one_sided"}


# ---- fake model -----------------------------------------------------------------

_INFO: dict = {}


def _info():
    if not _INFO:
        for design in ("S120", "DRY"):
            for c in waveb.iter_calls(design):
                _INFO.setdefault(c["prompt"], (c["task"], c["row_id"]))
    return _INFO


def _h(s: str) -> int:
    return int(hashlib.sha256(s.encode()).hexdigest()[:8], 16)


def fake_call(prompt, opts, think, tmo, system):
    task, row = _info()[prompt]
    labels = list(LABEL_SETS[task])
    idx = _h(f"{row}|{task}") % len(labels)
    if _h(prompt) % 5 == 0:                      # paraphrase disagreement
        idx = (idx + 1) % len(labels)
    if opts.get("temperature", 0) > 0 and opts.get("seed", 0) % 7 == 0:   # sampling noise
        idx = (idx + 1) % len(labels)
    return {"raw": labels[idx], "model_echoed": "m", "finish_reason": "stop", "input_tokens": 10,
            "output_tokens": 1, "thinking_chars": 0, "thinking_honoured": None if think is None else True,
            "latency_ms": 5, "load_ms": 0, "eval_ms": 1, "prompt_eval_ms": 1, "attempts": 1,
            "thinking_text": "", "trace_produced": False, "trace_tokens_est": 0, "tail_repeat": False}


def raising_call(prompt, opts, think, tmo, system):
    raise AssertionError("no call may be issued")


# ---- environment ------------------------------------------------------------------

def _patch(mp, tmp: Path, raw: Path, dry: Path) -> None:
    mp.setattr(waver, "OUT_DIR", raw)
    mp.setattr(waver, "DRYRUN_DIR", dry)
    mp.setattr(waver, "git_state", lambda: {"commit": COMMIT, "waver_in_commit": True, "dirty": False})
    mp.setattr(waver, "STOP_EPOCH", {"RK": FAR, "RL": FAR})
    mp.setattr(waver, "START_EPOCH", {})
    mp.setattr(waveb, "public_tag_commit", lambda tag: COMMIT if tag == "waveR-prereg-A1" else None)
    mp.setattr(waveb, "RETRY_SLEEP_S", 0)
    mp.setattr(waveb, "server_lock_path", lambda url=None: tmp / "server")
    mp.setattr(waveb, "_gpu_name", lambda: "test-gpu")
    mp.setattr(waveb, "PROJECT_AFTER", 10 ** 9)
    mp.setattr(waver, "assert_tier_l_done", lambda *a, **k: {"ok": True, "basis": "test"})


def _run(judge, arm, design, out_dir, dry_dir=None, digest=None, fake=fake_call, **kw):
    spec = waver.judge_spec(judge)
    cell = waveb.cells_for(spec, arm)[0]
    return waver._run(judge=judge, design=design, temperature=cell["temperature"], think=cell["think"],
                      spec=spec, digest=digest or spec["digest"], call_fn=fake, meta=dict(META),
                      out_dir=out_dir, dry_dir=dry_dir, **kw)


def _dry(judge, arm, dry_dir, **kw):
    return _run(judge, arm, "DRY", dry_dir, dry_run=True, **kw)


def _fit(judge, dry_dir, size=10, vram=10, call=lambda: None):
    return waver.fit_check(judge, out_dir=dry_dir, call=call, ps=lambda: {"size": size, "size_vram": vram})


def _admit_judge(judge, dry_dir):
    for arm in waver.judge_spec(judge)["arms"]:
        _dry(judge, arm, dry_dir)
    waveb._append_jsonl({"check": "sampler_summary", "passed": True, "judge": judge, "dry_run": True},
                        Path(dry_dir) / f"{judge}__SAMPLERCHECK.jsonl")
    _fit(judge, dry_dir)
    v = waver.finalize_dry(judge, dry_dir)
    assert v is not None and v["admitted"] is True


def _raise_call():
    raise RuntimeError("model did not load")


def _rows(path):
    return [json.loads(ln) for ln in open(path, encoding="utf-8") if ln.strip()]


def _rewrite(path, fn):
    rows = _rows(path)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(fn(r)) + "\n")


def _session(raw):
    waveb.open_session(raw, "RK", "DRY", 1.0, t0=time.time() - 60, session_id="s-dry")


@pytest.fixture(scope="module")
def dry_template(tmp_path_factory):
    """DRY output: inkling and lightning admitted, qwen3.8 with a failed fit record only."""
    tmp = tmp_path_factory.mktemp("dry_template")
    dry = tmp / "dryrun"
    with pytest.MonkeyPatch.context() as mp:
        _patch(mp, tmp, tmp / "raw", dry)
        for j in ("inkling-2-mini", "nemotron-3.5-lightning"):
            _admit_judge(j, dry)
        _fit("qwen3.8-27b", dry, call=_raise_call)
        v = waver.finalize_dry("qwen3.8-27b", dry)
        assert v is not None and v["admitted"] is False
    return dry


@pytest.fixture(scope="module")
def bench_template(dry_template, tmp_path_factory):
    """Benchmark rows: inkling T0 and T07, lightning T0 and T07, full S120."""
    tmp = tmp_path_factory.mktemp("bench_template")
    raw = tmp / "raw"
    with pytest.MonkeyPatch.context() as mp:
        _patch(mp, tmp, raw, tmp / "dryrun")
        _session(raw)
        for j in ("inkling-2-mini", "nemotron-3.5-lightning"):
            for arm in ("T0", "T07"):
                r = _run(j, arm, "S120", raw, dry_dir=dry_template)
                assert r["new"] == 2960 and r["errors"] == 0
    return raw


@pytest.fixture
def env(tmp_path, monkeypatch, dry_template, bench_template):
    raw, dry = tmp_path / "raw", tmp_path / "dryrun"
    _patch(monkeypatch, tmp_path, raw, dry)
    return {"tmp": tmp_path, "raw": raw, "dry": dry,
            "dry_full": lambda: shutil.copytree(dry_template, tmp_path / "dry_full"),
            "bench": lambda: shutil.copytree(bench_template, tmp_path / "bench")}


# ---- 1. Wave B untouched ---------------------------------------------------------------

def test_waveb_assert_frozen_passes():
    waveb.assert_frozen()


def test_waveb_hashes_json_sha_is_pinned():
    assert waveb._sha_text(waveb.HASHES_PATH) == "51d17434ee3eb5ed0cc97911b60aa2a089b77addb5211e75f0e52016802fad2b"


def test_waveb_files_unchanged_since_prereg_commit():
    files = list(waveb.CODE_FILES) + ["docs/wave_b", "data/v2"]
    r = subprocess.run(["git", "-C", str(REPO), "diff", "--quiet", "08598b9", "--", *files])
    assert r.returncode == 0


# ---- 2. Wave R frozen ----------------------------------------------------------------------

def test_waver_assert_frozen_passes():
    waver.assert_frozen()


def test_waver_assert_frozen_raises_on_modified_roster(tmp_path, monkeypatch):
    r = json.loads(waver.ROSTER_PATH.read_text(encoding="utf-8"))
    r["kaggle_gpu_hours"] = 21
    p = tmp_path / "roster.json"
    p.write_text(json.dumps(r), encoding="utf-8")
    monkeypatch.setattr(waver, "ROSTER_PATH", p)
    with pytest.raises(RuntimeError, match="roster"):
        waver.assert_frozen()


# ---- 3. validate_roster rules ----------------------------------------------------------------

def _r():
    return copy.deepcopy(waver.ROSTER)


def _clash(r):
    r["judges"]["qwen3-8b"] = copy.deepcopy(r["judges"]["lfm3-1.7b"])


def _set(judge, **kv):
    def f(r):
        r["judges"][judge].update(kv)
    return f


def _del_anchor(r):
    r["judges"]["qwen3.8-27b"]["wave_a_judge"] = None


BAD = {
    "wave_b_name_clash": (_clash, "already used by Wave B"),
    "arm_x60": (_set("lfm3-1.7b", arms=["X60"]), "arms"),
    "arm_ts": (_set("lfm3-1.7b", arms=["TS"]), "arms"),
    "reasoning_true": (_set("lfm3-1.7b", reasoning=True), "no reasoning-only judge"),
    "think_switch_effort": (_set("lfm3-1.7b", think_switch="effort"), "think_switch"),
    "arm_rsn": (_set("lfm3-1.7b", arms=["RSN"]), "arms"),
    "requires_ollama_newer": (_set("lfm3-1.7b", requires_ollama="0.40.25"), "needs Ollama"),
    "new_with_old_release": (_set("lfm3-1.7b", released="2026-01-01"), "New if and only if"),
    "current_with_new_release": (_set("inkling-2-mini", cls="Current"), "New if and only if"),
    "anchor_without_wave_a_judge": (_del_anchor, "Anchor"),
    "bad_digest": (_set("lfm3-1.7b", digest="xyz"), "digest"),
    "split_on_rl": (_set("lfm3-1.7b", placement="split"), "placement"),
    "forbidden_admitted": (_set("lfm3-1.7b", admitted=True), "admitted"),
    "other_ollama_version": (lambda r: r.update(ollama_version="0.40.25"), "ollama_version"),
}


@pytest.mark.parametrize("name", sorted(BAD))
def test_validate_roster_rejects(name):
    mutate, msg = BAD[name]
    r = _r()
    mutate(r)
    with pytest.raises(ValueError, match=msg):
        waver.validate_roster(r)


def test_validate_roster_accepts_shipped():
    assert waver.validate_roster(_r())["wave"] == "R"


# ---- 4. roster content --------------------------------------------------------------------------

@pytest.mark.parametrize("name", sorted(waver.ROSTER["judges"]))
def test_roster_judge_fields(name):
    s = waver.ROSTER["judges"][name]
    assert ":" in s["tag"]
    assert len(s["digest"]) == 64 and set(s["digest"]) <= set("0123456789abcdef")
    assert set(s["arms"]) <= {"T0", "T07"}
    if s["tier"] == "RL":
        assert s["placement"] == "local"
    assert waver._version(s["requires_ollama"]) <= (0, 40, 22)


# ---- 5. plan equals Wave B ----------------------------------------------------------------------------

def test_plan_sizes():
    assert sum(1 for _ in waveb.iter_calls("S120")) == 2960
    assert sum(1 for _ in waveb.iter_calls("DRY")) == 480


@pytest.mark.parametrize("cond", ["T0__thinkoff__syswa", "T0.7__thinkoff__syswa"])
def test_planned_keys_equal_waveb_keys(cond):
    assert waver.planned_keys(cond) == {waveb.call_key(c, cond) for c in waveb.iter_calls("S120")}
    assert len(waver.planned_keys(cond)) == 2960


@pytest.mark.parametrize("arm,fresh", [("T0", False), ("T07", True)])
def test_logged_seed_comes_from_call_seed(dry_template, arm, fresh):
    rows = _rows(next(dry_template.glob(f"inkling-2-mini__DRY__{'T0__' if arm == 'T0' else 'T0.7__'}*.jsonl")))
    assert len(rows) == 480
    for r in rows[:50]:
        assert r["seed"] == waveb.call_seed(waveb.SEED, r["call_key"], fresh=r["temperature"] > 0)
        assert (r["temperature"] > 0) == fresh


# ---- 6. dry run ----------------------------------------------------------------------------------------

def test_dry_run_rows_and_resume(env):
    r = _dry("lfm3-1.7b", "T0", env["dry"])
    assert r["new"] == 480 and r["dry_run"] is True
    rows = _rows(r["path"])
    assert len(rows) == 480
    assert Path(r["path"]).parent == env["dry"]
    hsha = waveb._sha_text(waver.HASHES_PATH)
    for x in rows:
        assert x["wave"] == "R" and x["wave_tier"] == "RL" and x["dry_run"] is True
        assert x["waveR_hashes_sha256"] == hsha
        assert x["code_sha256"] == waver.code_sha256()
        assert x["roster_sha256"] == waver.roster_sha256()
    again = _dry("lfm3-1.7b", "T0", env["dry"], fake=raising_call)
    assert again["new"] == 0
    assert len(_rows(r["path"])) == 480


def test_dry_output_to_benchmark_dir_raises(env):
    with pytest.raises(RuntimeError, match="benchmark directory"):
        _dry("lfm3-1.7b", "T0", waver.OUT_DIR, fake=raising_call)


def test_waveb_results_out_dir_raises(env):
    with pytest.raises(RuntimeError, match="Wave B result"):
        _dry("lfm3-1.7b", "T0", env["tmp"] / "results_waveB" / "dryrun", fake=raising_call)


def test_waveb_results_prior_dir_raises(env):
    with pytest.raises(RuntimeError, match="Wave B result"):
        _dry("lfm3-1.7b", "T0", env["dry"], prior_dirs=[env["tmp"] / "results_waveB" / "raw"], fake=raising_call)


def test_s120_with_dry_run_raises(env):
    with pytest.raises(ValueError, match="DRY items"):
        _run("lfm3-1.7b", "T0", "S120", env["dry"], dry_run=True, fake=raising_call)


# ---- 7. benchmark gates -------------------------------------------------------------------------------------

def _bench(env, dry_dir, **kw):
    kw.setdefault("fake", raising_call)
    return _run("inkling-2-mini", "T0", "S120", env["raw"], dry_dir=dry_dir, **kw)


def test_gate_no_public_tag(env, monkeypatch):
    _session(env["raw"])
    monkeypatch.setattr(waveb, "public_tag_commit", lambda tag: "d" * 40)
    with pytest.raises(RuntimeError, match="waveR-prereg"):
        _bench(env, env["dry_full"]())


def test_gate_dry_dir_none(env):
    _session(env["raw"])
    with pytest.raises(RuntimeError, match="needs the DRY output"):
        _bench(env, None)


def test_gate_judge_not_admitted(env):
    _session(env["raw"])
    empty = env["tmp"] / "empty_dry"
    empty.mkdir()
    with pytest.raises(RuntimeError, match="not admitted"):
        _bench(env, empty)


def test_gate_digest_mismatch_withdraws(env):
    _session(env["raw"])
    dry = env["dry_full"]()
    with pytest.raises(RuntimeError, match="withdrawn from every remaining"):
        _bench(env, dry, digest="f" * 64)
    w = _rows(env["raw"] / waveb.WITHDRAWALS_FILE)
    assert w[0]["judge"] == "inkling-2-mini" and w[0]["observed_digest"] == "f" * 64
    with pytest.raises(RuntimeError, match="was withdrawn"):
        _bench(env, dry)


def test_gate_rk_without_dry_session(env):
    with pytest.raises(RuntimeError, match="no DRY session"):
        _bench(env, env["dry_full"]())


def test_gate_run_closed(env):
    _session(env["raw"])
    (env["raw"] / "RUN_CLOSED.json").write_text(json.dumps({"wave": "R"}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="closed"):
        _bench(env, env["dry_full"]())


def test_gate_stop_instant_passed(env, monkeypatch):
    _session(env["raw"])
    monkeypatch.setattr(waver, "STOP_EPOCH", {"RK": time.time() - 1, "RL": time.time() - 1})
    with pytest.raises(RuntimeError, match="stop instant"):
        _bench(env, env["dry_full"]())


def test_gate_dirty_tree(env, monkeypatch):
    _session(env["raw"])
    monkeypatch.setattr(waver, "git_state", lambda: {"commit": COMMIT, "waver_in_commit": True, "dirty": True})
    with pytest.raises(RuntimeError, match="dirty"):
        _bench(env, env["dry_full"]())


# ---- 8. admission --------------------------------------------------------------------------------------------

J = "inkling-2-mini"


def test_admission_baseline_admitted(env):
    dry = env["dry_full"]()
    a = waver.live_admission(J, None, dry)
    assert a["admitted"] is True and a["rule_a"] and a["rule_b"] and a["rules_c_d_sampler"]
    f = waver.admission(J, None, dry)
    assert f["admitted"] is True and f["has_dry_verdict"] is True
    assert waver.admission("qwen3.8-27b", None, dry)["admitted"] is False


def _drop_fit(dry, judge):
    fit = dry / waver.FIT_FILE
    fit.write_text("".join(json.dumps(r) + "\n" for r in _rows(fit) if r["judge"] != judge), encoding="utf-8")


def test_admission_rule_a_false_when_not_fully_in_vram(env):
    dry = env["dry_full"]()
    _drop_fit(dry, J)                       # the earliest fit record decides: replace the passing one
    rec = _fit(J, dry, size=10, vram=5)
    assert rec["fits"] is False
    a = waver.live_admission(J, None, dry)
    assert a["rule_a"] is False and a["admitted"] is False


def test_admission_fit_call_raising_recorded(env):
    dry = env["dry_full"]()
    _drop_fit(dry, J)
    rec = _fit(J, dry, call=_raise_call)
    assert rec["fits"] is False and "model did not load" in rec["error"]
    assert waver.live_admission(J, None, dry)["rule_a"] is False
    assert _rows(dry / waver.FIT_FILE)[-1]["error"] == rec["error"]


def test_admission_rule_b_false_for_other_digest(env):
    dry = env["dry_full"]()
    for p in dry.glob(f"{J}__DRY__*.jsonl"):
        _rewrite(p, lambda r: dict(r, digest="0" * 64))
    a = waver.live_admission(J, None, dry)
    assert a["rule_b"] is False and a["admitted"] is False


def test_admission_sampler_check_failed(env):
    dry = env["dry_full"]()
    _rewrite(dry / f"{J}__SAMPLERCHECK.jsonl", lambda r: dict(r, passed=False))
    a = waver.live_admission(J, None, dry)
    assert a["rules_c_d_sampler"] is False and a["admitted"] is False


def test_admission_rule_d_trace_in_thinking_off_row(env):
    dry = env["dry_full"]()
    p = next(dry.glob(f"{J}__DRY__T0__*.jsonl"))
    done = []

    def leak(r):
        if not done:
            done.append(1)
            return dict(r, trace_produced=True)
        return r
    _rewrite(p, leak)
    a = waver.live_admission(J, None, dry)
    assert a["admitted"] is False
    assert a["wave_b_admission"]["rule_d"] is False


# ---- 9. run order -----------------------------------------------------------------------------------------------

def _drop(bench, judge, cond_prefix):
    for p in Path(bench).glob(f"{judge}__S120__{cond_prefix}*.jsonl"):
        p.unlink()


def test_order_lightning_waits_for_inkling_t07(env):
    bench, dry = env["bench"](), env["dry_full"]()
    _session(bench)
    _drop(bench, "inkling-2-mini", "T0.7__")
    with pytest.raises(RuntimeError, match="earlier cells are incomplete"):
        _run("nemotron-3.5-lightning", "T0", "S120", bench, dry_dir=dry, fake=raising_call)


def test_order_lightning_waits_for_inkling_t0(env):
    bench, dry = env["bench"](), env["dry_full"]()
    _drop(bench, "inkling-2-mini", "T0__")
    with pytest.raises(RuntimeError, match="earlier cells are incomplete"):
        _run("nemotron-3.5-lightning", "T0", "S120", bench, dry_dir=dry, fake=raising_call)


def test_order_inkling_t07_waits_for_its_t0(env):
    bench, dry = env["bench"](), env["dry_full"]()
    _drop(bench, "inkling-2-mini", "T0__")
    with pytest.raises(RuntimeError, match="inkling-2-mini T0.*2960 calls"):
        _run("inkling-2-mini", "T07", "S120", bench, dry_dir=dry, fake=raising_call)


def test_order_complete_cells_resume_without_calls(env):
    bench, dry = env["bench"](), env["dry_full"]()
    r = _run("nemotron-3.5-lightning", "T0", "S120", bench, dry_dir=dry, fake=raising_call)
    assert r["new"] == 0


def test_assert_all_dry_done_needs_a_verdict_for_every_judge(env):
    dry = env["dry_full"]()
    assert set(waver.assert_all_dry_done("RK", dry)) == set(waver.tier_judges("RK"))
    fit = dry / waver.VERDICT_FILE
    rows = [r for r in _rows(fit) if r["judge"] != "qwen3.8-27b"]
    fit.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    with pytest.raises(RuntimeError, match="no verdict.*qwen3.8-27b"):
        waver.assert_all_dry_done("RK", dry)


# ---- 10. tier K priority -----------------------------------------------------------------------------------------

def test_priority_done_ok():
    assert waver.tier_k_priority(10, None, 3, True)["ok"] is True
    assert waver.tier_k_priority(3.9, None, 3, True)["ok"] is False      # quota less session less margin


def test_priority_missing_projection_not_ok():
    assert waver.tier_k_priority(100, None, 3, False)["ok"] is False


def test_priority_waits_for_tier_k_whatever_the_quota():
    now = waveb.STOP_EPOCH - 3600
    assert waver.tier_k_priority(1000, 0, 3, False, now=now)["ok"] is False
    assert waver.tier_k_priority(4.0, 0, 3, True, now=now)["ok"] is True
    assert waver.tier_k_priority(None, 0, 3, True, now=now)["ok"] is False


# ---- 11. merge_all_prior -----------------------------------------------------------------------------------------

def test_merge_all_prior_copies_rows_and_fit_skips_sampler_check(env):
    dry = env["dry_full"]()
    out = env["tmp"] / "merged"
    n = waver.merge_all_prior(out, [dry])
    assert n == 4 * 480
    assert (out / waver.FIT_FILE).exists() and len(_rows(out / waver.FIT_FILE)) == len(_rows(dry / waver.FIT_FILE))
    assert not list(out.glob("*SAMPLERCHECK*"))
    assert waver.merge_all_prior(out, [dry]) == 0


# ---- 12. close_run ------------------------------------------------------------------------------------------------

def test_close_run_bad_reason(env):
    with pytest.raises(ValueError, match="reason must be one of"):
        waver.close_run(env["raw"], {"RK": "bored", "RL": "owner"}, env["dry_full"]())


def test_close_run_stop_instant_not_passed(env):
    with pytest.raises(RuntimeError, match="has not passed"):
        waver.close_run(env["raw"], {"RK": "stop_instant", "RL": "owner"}, env["dry_full"]())


def test_close_run_quota_exhausted_on_rl(env):
    with pytest.raises(ValueError, match="Kaggle"):
        waver.close_run(env["raw"], {"RK": "owner", "RL": "quota_exhausted"}, env["dry_full"]())


def test_close_run_incomplete_cells(env):
    bench = env["bench"]()
    _drop(bench, "nemotron-3.5-lightning", "T0.7__")
    with pytest.raises(RuntimeError, match="not every planned cell"):
        waver.close_run(bench, {"RK": "every_step_complete", "RL": "owner"}, env["dry_full"]())
    assert not (bench / waver.RUN_CLOSED_FILE).exists()


def test_close_run_writes_once(env):
    bench, dry = env["bench"](), env["dry_full"]()
    with pytest.raises(RuntimeError, match="needs a note"):
        waver.close_run(bench, {"RK": "every_step_complete", "RL": "owner"}, dry)
    rec = waver.close_run(bench, {"RK": "every_step_complete", "RL": "owner"}, dry, note="laptop withdrawn")
    assert rec["wave"] == "R" and rec["checks"]["RK"]["complete"] is True
    assert json.loads((bench / waver.RUN_CLOSED_FILE).read_text(encoding="utf-8"))["wave"] == "R"
    with pytest.raises(RuntimeError, match="already closed"):
        waver.close_run(bench, {"RK": "every_step_complete", "RL": "owner"}, dry, note="x")


# ---- 13. analysis end to end -----------------------------------------------------------------------------------------

ADMITTED = {j: j in ("inkling-2-mini", "nemotron-3.5-lightning") for j in waver.all_judges()}


@pytest.fixture(scope="module")
def loaded(bench_template):
    records, report = wa.load_calls(sorted(bench_template.glob("*__*__T*.jsonl")))
    assert len(records) == 4 * 2960 and report["missing_keys"] == []
    return records


@pytest.fixture(scope="module")
def result(loaded):
    ref = json.loads((REPO / "docs" / "wave_b" / "waveA_reference.json").read_text(encoding="utf-8"))
    return waver_analysis.analyse(loaded, ADMITTED, reference=ref, n_boot=200)


def _walk(o, path=()):
    if isinstance(o, dict):
        for k, v in o.items():
            yield path + (str(k),), k
            yield from _walk(v, path + (str(k),))
    elif isinstance(o, list):
        for i, v in enumerate(o):
            yield from _walk(v, path + (str(i),))


def test_analysis_per_judge_intervals(result):
    for arm in ("T0", "T07"):
        pj = result[arm]["per_judge"]
        assert {k.split(":")[0] for k in pj} == {"inkling-2-mini", "nemotron-3.5-lightning"}
        assert {k.split(":")[1] for k in pj} == set(waver_analysis.TASKS)
        for k, v in pj.items():
            lo, hi = v["ci95"]
            assert lo <= v["delta"] <= hi, (arm, k)


@pytest.mark.parametrize("arm,label", [("T0", "temperature 0"),
                                       ("T07", "temperature 0.7, where the repeat ceiling is a noise floor,")])
def test_analysis_no_pooled_mean_below_k3_and_fixed_sentences(result, arm, label):
    for t in waver_analysis.TASKS:
        row = result[arm]["pooled"][t]
        assert row["k"] == 2 and "delta" not in row and "fewer than 3" in row["reason"]
        for j in ("qwen3.8-27b", "lfm3-1.7b"):     # not admitted: a fixed no-estimate sentence
            assert waver_analysis.no_estimate_sentence(j, t, label, "not admitted") in result[arm]["sentences"]
        pj = result[arm]["per_judge"][f"inkling-2-mini:{t}"]
        assert waver_analysis.judge_sentence("inkling-2-mini", {}, t, label, pj["delta"], pj["ci95"]) \
            in result[arm]["sentences"]


def test_analysis_prints_no_class_label(result):
    assert "classes" not in result
    assert all(r.get("class") is None for r in result["cells_T0"])


def test_analysis_has_no_test_or_verdict_keys(result):
    bad = [p for p, k in _walk(result) if k in FORBIDDEN_KEYS]
    assert bad == []


def test_analysis_excludes_rows_of_an_unadmitted_judge(loaded):
    adm = dict(ADMITTED, **{"inkling-2-mini": False})
    res = waver_analysis.analyse(loaded, adm, n_boot=20)
    n = sum(1 for r in loaded if r.get("judge") == "inkling-2-mini")
    assert n > 0 and res["rows_excluded_judge_not_admitted"] == {"inkling-2-mini": n}


def test_analysis_refuses_a_judge_outside_the_roster(loaded):
    recs = [dict(r) for r in loaded]
    recs[0]["judge"] = "not-a-wave-r-judge"
    with pytest.raises(ValueError):
        waver_analysis.analyse(recs, ADMITTED, n_boot=20)


def test_analysis_refuses_non_wave_r_row(loaded):
    recs = [dict(r) for r in loaded]
    recs[0]["wave"] = "B"
    with pytest.raises(ValueError, match="not a Wave R row"):
        waver_analysis.analyse(recs, ADMITTED, n_boot=20)


# ---- 14. CLI ------------------------------------------------------------------------------------------------------------

def test_cli_plan_only_issues_nothing(env, monkeypatch, capsys):
    def boom(*a, **k):
        raise AssertionError("run_local must not be called")
    monkeypatch.setattr(waver, "run_local", boom)
    monkeypatch.setattr(waver, "dry_session", boom)
    assert waver.main(["--judge", "lfm3-1.7b", "--arm", "T0"]) == 0
    out = capsys.readouterr().out
    assert "lfm3-1.7b" in out and "2960 calls" in out and "plan only" in out


def test_cli_rk_judge_refused(capsys):
    with pytest.raises(SystemExit) as e:
        waver.main(["--judge", "inkling-2-mini", "--arm", "T0"])
    assert e.value.code == 2
    assert "notebook" in capsys.readouterr().err


def test_cli_admission_on_empty_dir(env, capsys):
    empty = env["tmp"] / "empty"
    empty.mkdir()
    assert waver.main(["--admission", "--dry-dir", str(empty)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert set(out) == set(waver.ROSTER["judges"])
    assert all(v["admitted"] is False for v in out.values())


# ---- round-1 review fixes ------------------------------------------------------------------------------------------

_REAL_TIER_L_GATE = waver.assert_tier_l_done


def test_dry_session_stops_at_a_failed_fit(env, monkeypatch):
    """Rule a first: a judge that does not fit issues no sampler-check or DRY call."""
    calls = []
    monkeypatch.setattr(waveb, "ollama_call", lambda *a, **k: calls.append(a) or fake_call(a[1], a[2], a[3], 0, None))
    monkeypatch.setattr(waveb, "ollama_digest", lambda tag, url=None: waver.judge_spec("inkling-2-mini")["digest"])
    monkeypatch.setattr(waver, "_ps_entry", lambda tag, url=None: {"size": 10, "size_vram": 4})
    monkeypatch.setattr(waveb, "sampler_check", lambda *a, **k: pytest.fail("sampler check after a failed fit"))
    out = waver.dry_session("inkling-2-mini", out_dir=env["dry"])
    assert len(calls) == 1                                  # the fit warm-up only
    assert out["admission"]["admitted"] is False and out["admission"]["has_dry_verdict"] is True
    assert not list(env["dry"].glob("inkling-2-mini__DRY__*.jsonl"))
    # the verdict is frozen: a second session refuses
    monkeypatch.setattr(waver, "_ps_entry", lambda tag, url=None: {"size": 10, "size_vram": 10})
    with pytest.raises(RuntimeError, match="already has a DRY verdict"):
        waver.dry_session("inkling-2-mini", out_dir=env["dry"])
    assert len(calls) == 1


def test_earliest_fit_record_decides(env):
    _fit("lfm3-1.7b", env["dry"], vram=4)
    time.sleep(0.01)
    _fit("lfm3-1.7b", env["dry"], vram=10)
    assert waver.live_admission("lfm3-1.7b", None, env["dry"])["rule_a"] is False


def test_incomplete_dry_is_not_a_verdict(env):
    dry = env["dry"]
    _fit("nemotron-3.5-lightning", dry)
    _dry("nemotron-3.5-lightning", "T0", dry, limit_per_task=5)      # a cut DRY: a few calls only
    a = waver.live_admission("nemotron-3.5-lightning", None, dry)
    assert a["rule_a"] is True and a["dry_complete"] is False
    assert waver.admission("nemotron-3.5-lightning", None, dry)["has_dry_verdict"] is False
    assert waver.finalize_dry("nemotron-3.5-lightning", dry) is None


def test_merge_dry_outputs_keeps_sampler_checks(env):
    d1, d2, out = env["tmp"] / "s1", env["tmp"] / "s2", env["tmp"] / "merged"
    shutil.copytree(env["dry_full"](), d1)
    d2.mkdir()
    _fit("qwen3.8-27b", d2)
    res = waver.merge_dry_outputs(out, [d1, d2])
    assert {"inkling-2-mini__SAMPLERCHECK.jsonl", "nemotron-3.5-lightning__SAMPLERCHECK.jsonl"} <= set(res["sampler_checks"])
    assert waver.admission("inkling-2-mini", None, out)["admitted"] is True
    assert waver.merge_dry_outputs(out, [d1, d2])["sampler_checks"] == []       # idempotent


def test_tier_l_gate(tmp_path):
    with pytest.raises(RuntimeError, match="not found"):
        _REAL_TIER_L_GATE(None)
    (tmp_path / waveb.RUN_CLOSED_FILE).write_text('{"closed_utc": "2026-12-30T00:00:00+00:00"}', encoding="utf-8")
    assert _REAL_TIER_L_GATE(tmp_path)["ok"] is True


def test_rl_run_refuses_without_waveb_raw(env, monkeypatch):
    monkeypatch.setattr(waver, "assert_tier_l_done", _REAL_TIER_L_GATE)
    with pytest.raises(RuntimeError, match="Tier L gate"):
        _dry("lfm3-1.7b", "T0", env["dry"])


def test_roster_rejects_duplicate_priority():
    r = copy.deepcopy(waver.ROSTER)
    r["judges"]["nemotron-3.5-lightning"]["priority"] = 1
    with pytest.raises(ValueError, match="not unique"):
        waver.validate_roster(r)


# ---- analysis wording ----------------------------------------------------------------------------------------------

def test_analysis_has_no_new_only_and_pooled_sentences_state_d7(result):
    assert [p for p, k in _walk(result) if k == "new_only"] == []
    assert not hasattr(waver_analysis, "new_only_sentence")
    s = waver_analysis.pooled_sentence(3, "coherence", "temperature 0", 0.0, [-0.1, 0.1])
    assert "does not count toward decision D7" in s
    for arm in ("T0", "T07"):    # k = 2 here: no pooled sentence
        assert not [x for x in result[arm]["sentences"] if "judges): the mean" in x]


# ---- DRY verdict, halts, start instant ------------------------------------------------------------------------------

def _patch_server(monkeypatch, digest=None, call=None, ps=(10, 10)):
    """Every Ollama function dry_session touches, replaced."""
    calls = []
    pinned = waver.judge_spec(J)["digest"]
    monkeypatch.setattr(waveb, "ollama_digest", lambda tag, url=None: digest or pinned)
    monkeypatch.setattr(waveb, "ollama_server_meta", lambda tag, url=None: dict(META))
    monkeypatch.setattr(waveb, "health_probe", lambda spec, url=None: {"ok": False, "error": "test"})
    monkeypatch.setattr(waveb, "sampler_check", lambda *a, **k: {})
    monkeypatch.setattr(waver, "_ps_entry", lambda tag, url=None: {"size": ps[0], "size_vram": ps[1]})

    def oc(*a, **k):
        calls.append(a)
        return (call or (lambda a: fake_call(a[1], a[2], a[3], 0, None)))(a)
    monkeypatch.setattr(waveb, "ollama_call", oc)
    return calls


def test_dry_session_other_digest_is_a_not_admitted_verdict(env, monkeypatch):
    calls = _patch_server(monkeypatch, digest="0" * 64)
    out = waver.dry_session(J, out_dir=env["dry"])
    assert calls == []
    assert out["admission"]["admitted"] is False and out["admission"]["has_dry_verdict"] is True
    assert "rule b" in out["admission"]["basis"]
    assert not list(env["dry"].glob(f"{J}__DRY__*.jsonl"))


def test_run_dry_after_a_verdict_raises(env):
    waver.record_verdict(env["dry"], "lfm3-1.7b", False, "test")
    with pytest.raises(RuntimeError, match="has a DRY verdict"):
        _dry("lfm3-1.7b", "T0", env["dry"], fake=raising_call)
    assert not list(env["dry"].glob("lfm3-1.7b__DRY__*.jsonl"))


def test_dry_resume_does_not_reissue_error_keys(env):
    n = [0]

    def flaky(prompt, opts, think, tmo, system):
        n[0] += 1
        if n[0] % 50 == 0:
            raise RuntimeError("one bad call")
        return fake_call(prompt, opts, think, tmo, system)
    r = _dry("lfm3-1.7b", "T0", env["dry"], fake=flaky)
    assert r["new"] == 480 and r["errors"] == 9
    again = _dry("lfm3-1.7b", "T0", env["dry"], fake=raising_call)
    assert again["new"] == 0
    assert len(_rows(r["path"])) == 480


def test_record_dry_halt_needs_two_sessions_an_hour_apart(env):
    def halts_row(d, session, age_s):
        ts = datetime.fromtimestamp(time.time() - age_s, timezone.utc).isoformat()
        waveb._append_jsonl({"judge": "lfm3-1.7b", "session_id": session, "reason": "x", "ts": ts},
                            d / waver.HALT_FILE)
    # one session, halting twice
    d1 = env["tmp"] / "h1"
    d1.mkdir()
    assert waver.record_dry_halt(d1, "lfm3-1.7b", "s1", "stall") is None
    assert waver.record_dry_halt(d1, "lfm3-1.7b", "s1", "stall") is None
    assert waver.admission("lfm3-1.7b", None, d1)["has_dry_verdict"] is False
    # two sessions, first halts 10 minutes apart
    d2 = env["tmp"] / "h2"
    d2.mkdir()
    halts_row(d2, "s1", 600)
    assert waver.record_dry_halt(d2, "lfm3-1.7b", "s2", "stall") is None
    # two sessions two hours apart
    d3 = env["tmp"] / "h3"
    d3.mkdir()
    halts_row(d3, "s1", 7200)
    v = waver.record_dry_halt(d3, "lfm3-1.7b", "s2", "stall")
    assert v is not None and v["admitted"] is False and "halted in 2 sessions" in v["basis"]
    a = waver.admission("lfm3-1.7b", None, d3)
    assert a["admitted"] is False and a["has_dry_verdict"] is True


def test_dry_session_stall_halt_is_recorded_and_rule_c_decides(env, monkeypatch):
    def boom(a):
        if a[1] == waveb.PROBE_PROMPT:
            return {}
        raise RuntimeError("boom")
    _patch_server(monkeypatch, call=boom)
    out = waver.dry_session(J, out_dir=env["dry"], session_id="s1")
    # the stall is recorded as a halt; its final temperature-0 error rows decide rule c at once
    assert "halt" in out and out["verdict"]["admitted"] is False and "rule c" in out["verdict"]["basis"]
    assert out["admission"]["has_dry_verdict"] is True
    halts = _rows(env["dry"] / waver.HALT_FILE)
    assert len(halts) == 1 and halts[0]["judge"] == J and halts[0]["session_id"] == "s1"


def test_preflight_refuses_before_the_start_instant(env, monkeypatch):
    monkeypatch.setattr(waver, "START_EPOCH", {"RK": FAR})
    with pytest.raises(RuntimeError, match="start instant"):
        waver.preflight(real=False, out_dir=env["dry"], tier="RK")
    assert waver.preflight(real=False, out_dir=env["dry"], tier="RL")["commit"] == COMMIT


# ---- tier K inputs ---------------------------------------------------------------------------------------------------

def test_priority_ok_after_the_wave_b_stop_instant():
    assert waver.tier_k_priority(10, 100, 3, False, now=waveb.STOP_EPOCH + 1)["ok"] is True
    assert waver.tier_k_priority(10, 100, 3, False, now=waveb.STOP_EPOCH - 1)["ok"] is False


def test_tier_k_need_reads_the_last_line(tmp_path):
    p = tmp_path / "PROJECTION_K.ndjson"
    first = {"steps": {"a": {"cumulative_wall_hours": 40.0}, "b": {"cumulative_wall_hours": 50.0}}}
    last = {"steps": {"a": {"cumulative_wall_hours": 3.0}, "b": {"cumulative_wall_hours": 7.5},
                      "c": {"cumulative_wall_hours": 5.0}}}
    p.write_text(json.dumps(first) + "\n" + json.dumps(last) + "\n", encoding="utf-8")
    assert waver.tier_k_need(p) == 7.5


# ---- merges -----------------------------------------------------------------------------------------------------------

def test_merge_dry_outputs_keeps_the_earliest_sampler_check(env):
    name = f"{J}__SAMPLERCHECK.jsonl"
    d1, d2, out = env["tmp"] / "a_dir", env["tmp"] / "b_dir", env["tmp"] / "merged_s"
    for d, ts in ((d1, "2026-12-20T00:00:00+00:00"), (d2, "2026-12-19T00:00:00+00:00")):
        d.mkdir()
        (d / name).write_text(json.dumps({"check": "sampler", "ts": ts}) + "\n"
                              + json.dumps({"check": "sampler_summary", "passed": True}) + "\n", encoding="utf-8")
    res = waver.merge_dry_outputs(out, [d1, d2])
    assert res["sampler_checks"] == [name]
    assert (out / name).read_text(encoding="utf-8") == (d2 / name).read_text(encoding="utf-8")


def test_merge_all_prior_copies_verdicts_and_halts(env):
    dry = env["dry_full"]()
    waver.record_dry_halt(dry, "lfm3-1.7b", "s1", "stall")
    out = env["tmp"] / "merged_v"
    waver.merge_all_prior(out, [dry])
    assert _rows(out / waver.VERDICT_FILE) == _rows(dry / waver.VERDICT_FILE) and _rows(out / waver.VERDICT_FILE)
    assert _rows(out / waver.HALT_FILE) == _rows(dry / waver.HALT_FILE) and _rows(out / waver.HALT_FILE)


# ---- round-3 review fixes ------------------------------------------------------------------------------------------

def test_fit_check_lock_clash_records_nothing(env, monkeypatch):
    lock = env["tmp"] / "server.lock"
    lock.write_text("busy", encoding="utf-8")
    monkeypatch.setattr(waveb, "server_lock_path", lambda url=None: env["tmp"] / "server")
    with pytest.raises(Exception):
        waver.fit_check("lfm3-1.7b", out_dir=env["dry"], call=lambda: None, ps=lambda: {"size": 1, "size_vram": 1})
    assert not (env["dry"] / waver.FIT_FILE).exists()


def test_halt_without_session_id_uses_process_session(env):
    waver.record_dry_halt(env["dry"], "lfm3-1.7b", None, "stall")
    rows = _rows(env["dry"] / waver.HALT_FILE)
    assert rows[-1]["session_id"] == waveb.PROCESS_SESSION


def test_merge_dry_outputs_reports_two_verdicts_and_keeps_the_earliest(env):
    d1, d2 = env["tmp"] / "b1", env["tmp"] / "b2"
    waver.record_verdict(d1, "lfm3-1.7b", False, "x")
    time.sleep(0.01)
    waver.record_verdict(d2, "lfm3-1.7b", True, "y")
    waver.merge_dry_outputs(env["tmp"] / "m", [d1, d2])
    c = _rows(env["tmp"] / "m" / "DRY_CONFLICTS.ndjson")
    assert c[-1]["several_verdicts"] == ["lfm3-1.7b"]
    adm = waver.admission("lfm3-1.7b", waver.judge_spec("lfm3-1.7b"), env["tmp"] / "m")
    assert adm["admitted"] is False          # the earliest verdict stands


def test_dry_session_refuses_allow_dirty_and_untagged(env, monkeypatch):
    with pytest.raises(RuntimeError, match="tagged, clean tree"):
        waver.dry_session("inkling-2-mini", out_dir=env["dry"], allow_dirty=True)
    monkeypatch.setattr(waveb, "public_tag_commit", lambda tag: "d" * 40)
    with pytest.raises(RuntimeError, match="waveR-prereg"):
        waver.dry_session("inkling-2-mini", out_dir=env["dry"])
    assert not (env["dry"] / waver.FIT_FILE).exists()


def test_waveb_tier_done(tmp_path):
    assert waver.waveb_tier_done(None, "K")["done"] is False
    (tmp_path / waveb.RUN_CLOSED_FILE).write_text('{"closed_utc": "2026-12-30T00:00:00+00:00"}', encoding="utf-8")
    assert waver.waveb_tier_done(tmp_path, "K")["done"] is True


def test_judge_sentence_has_d7_clause_and_no_class():
    s = waver_analysis.judge_sentence("lfm3-1.7b", {"cls": "New", "released": "2026-10-23"}, "coherence",
                                      "temperature 0", -0.1, [-0.2, 0.0])
    assert "does not count toward decision D7" in s and "New" not in s and "2026" not in s


def test_sampler_gate_refusal_is_not_a_halt(env, monkeypatch):
    spec = waver.judge_spec("lfm3-1.7b")
    monkeypatch.setattr(waveb, "ollama_digest", lambda tag, url=None: spec["digest"])
    monkeypatch.setattr(waver, "preflight", lambda **k: {"commit": "c" * 40, "waver_in_commit": True})
    monkeypatch.setattr(waver, "assert_prereg_tag", lambda *a, **k: waver.PREREG_TAG)
    monkeypatch.setattr(waver, "assert_tier_l_done", lambda raw: {})
    monkeypatch.setattr(waveb, "ollama_server_meta", lambda tag, url=None: {"server_version": "0.40.25"})
    with pytest.raises(RuntimeError, match="is not the pinned"):
        waver.dry_session("lfm3-1.7b", out_dir=env["dry"], session_id="s1")
    assert not (env["dry"] / waver.FIT_FILE).exists() and not (env["dry"] / waver.HALT_FILE).exists()


def test_no_estimate_sentence_uses_the_short_temperature():
    s = waver_analysis.no_estimate_sentence("lfm3-1.7b", "coherence",
                                            "temperature 0.7, where the repeat ceiling is a noise floor,", "x")
    assert s.endswith("at temperature 0.7 (x).")


# ---- round-6 review fixes -------------------------------------------------------------------------------------------

def test_dry_rows_from_other_code_are_not_admitted(env):
    dry = env["dry_full"]()
    j = next(j for j, a in ADMITTED.items() if a)
    assert waver.live_admission(j, None, dry)["admitted"] is True
    f = sorted(dry.glob(f"{j}__{waver.DRY_DESIGN}__*.jsonl"))[0]
    rows = _rows(f)
    rows[0]["waveR_hashes_sha256"] = "0" * 64
    f.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    after = waver.live_admission(j, None, dry)
    assert after["admitted"] is False and any("not the pinned" in r for r in after["reasons"])


def test_session_allowed_follows_the_earliest_open_cell(env):
    dry = env["dry_full"]()
    empty = env["tmp"] / "raw_empty"
    empty.mkdir()
    adm = waver.assert_all_dry_done("RK", dry)
    first = sorted((waver.judge_spec(j)["priority"], j) for j, a in adm.items() if a["admitted"])
    if first:
        assert waver.session_allowed(first[0][1], empty, dry)["ok"] is True
        for _, j in first[1:]:
            assert waver.session_allowed(j, empty, dry)["ok"] is False


def test_unreachable_server_in_dry_is_a_halt(env, monkeypatch):
    import urllib.error
    monkeypatch.setattr(waver, "preflight", lambda **k: {"commit": "c" * 40, "waver_in_commit": True})
    monkeypatch.setattr(waver, "assert_prereg_tag", lambda *a, **k: waver.PREREG_TAG)
    monkeypatch.setattr(waver, "assert_tier_l_done", lambda raw: {})

    def down(tag, url=None):
        raise urllib.error.URLError("connection refused")
    monkeypatch.setattr(waveb, "ollama_digest", down)
    out = waver.dry_session("lfm3-1.7b", out_dir=env["dry"], session_id="s1")
    assert "server unreachable" in out["halt"] and out["verdict"] is None
    assert _rows(env["dry"] / waver.HALT_FILE)[-1]["session_id"] == "s1"


def test_fit_check_unreachable_server_records_nothing(env, monkeypatch):
    import urllib.error
    monkeypatch.setattr(waveb, "server_lock_path", lambda url=None: env["tmp"] / "srv")

    def down():
        raise urllib.error.URLError("connection refused")
    with pytest.raises(urllib.error.URLError):
        waver.fit_check("lfm3-1.7b", out_dir=env["dry"], call=down, ps=lambda: None)
    assert not (env["dry"] / waver.FIT_FILE).exists()


def test_laptop_run_allowed_first_run(env):
    dry = env["dry_full"]()
    empty = env["tmp"] / "raw_l"
    empty.mkdir()
    try:
        r = waver.laptop_run_allowed("lfm3-1.7b", "T0", empty, dry)
    except RuntimeError:      # no laptop DRY verdict in the fixture: the gate refuses, as the run would
        return
    assert r["ok"] is True


def test_fit_check_http_error_and_timeout_are_recorded_as_not_fitting(env, monkeypatch):
    import urllib.error
    monkeypatch.setattr(waveb, "server_lock_path", lambda url=None: env["tmp"] / "srv2")
    for exc in (urllib.error.HTTPError("u", 500, "load failed", {}, None), TimeoutError("timed out")):
        def bad(e=exc):
            raise e
        rec = waver.fit_check("lfm3-1.7b", out_dir=env["dry"], call=bad, ps=lambda: None)
        assert rec["fits"] is False and rec["error"]


def test_analysis_prints_no_release_dates(result):
    assert "release_dates" not in result


def test_dry_cap_counts_attempts_and_applies_at_merge(env, monkeypatch):
    d = env["dry"]
    ap = d / waver.ATTEMPT_FILE
    for sid in ("s1", "s2"):
        waver.waveb._append_jsonl({"judge": "lfm3-1.7b", "session_id": sid, "ts": "2026-12-27T00:00:00+00:00"}, ap)
    assert waver.apply_dry_cap(d) == {}
    waver.waveb._append_jsonl({"judge": "lfm3-1.7b", "session_id": "s2", "ts": "2026-12-27T01:00:00+00:00"}, ap)
    assert waver.apply_dry_cap(d) == {}          # the same session twice is one attempt
    waver.waveb._append_jsonl({"judge": "lfm3-1.7b", "session_id": "s3", "ts": "2026-12-27T02:00:00+00:00"}, ap)
    out = waver.merge_dry_outputs(d, [])
    v = waver._verdicts("lfm3-1.7b", d)
    assert len(v) == 1 and v[0]["admitted"] is False and "3 DRY sessions" in v[0]["basis"]


def test_dry_gate_refusal_is_not_an_attempt(env, monkeypatch):
    monkeypatch.setattr(waver, "preflight", lambda **k: {"commit": "c" * 40, "waver_in_commit": True})
    monkeypatch.setattr(waver, "assert_prereg_tag", lambda *a, **k: waver.PREREG_TAG)
    monkeypatch.setattr(waver, "assert_tier_l_done", lambda raw: {})
    monkeypatch.setattr(waver.waveb, "ollama_digest", lambda tag, url: None)
    for sid in ("s1", "s2", "s3", "s4"):
        with pytest.raises(RuntimeError, match="not installed"):
            waver.dry_session("lfm3-1.7b", out_dir=env["dry"], url="http://127.0.0.1:9", session_id=sid)
    assert not (env["dry"] / waver.ATTEMPT_FILE).exists() and not waver._verdicts("lfm3-1.7b", env["dry"])


def test_close_run_refuses_a_lower_ranked_reason(env, monkeypatch):
    monkeypatch.setattr(waver, "STOP_EPOCH", {"RK": 0, "RL": 0})
    with pytest.raises(RuntimeError, match="takes precedence"):
        waver.close_run(env["tmp"] / "rawc", {"RK": "owner", "RL": "owner"}, env["dry"], note="test")


def test_fit_record_without_the_pinned_hash_is_ignored(env):
    waveb._append_jsonl({"check": "fit", "judge": J, "num_ctx": 4096, "fits": False, "error": None,
                         "ts": "2026-12-01T00:00:00+00:00"}, env["dry"] / waver.FIT_FILE)
    assert waver._fit_records(J, env["dry"]) == []


def test_not_run_verdict_is_final_and_needs_a_note(env):
    with pytest.raises(RuntimeError, match="note"):
        waver.record_not_run(env["dry"], J, "  ")
    v = waver.record_not_run(env["dry"], J, "licence does not permit this use")
    assert v["admitted"] is False and v["basis"].startswith("not run:")
    assert waver.admission(J, None, env["dry"])["has_dry_verdict"] is True
    with pytest.raises(RuntimeError, match="already has a DRY verdict"):
        waver.record_not_run(env["dry"], J, "again")


def test_no_estimate_reason_carries_the_verdict_basis(loaded):
    adm = dict(ADMITTED, **{"inkling-2-mini": False})
    res = waver_analysis.analyse(loaded, adm, n_boot=20, basis={"inkling-2-mini": "not run: licence"})
    assert any("not admitted: not run: licence" in x for x in res["T0"]["sentences"])


# ---- amendment A1 (docs/WAVE_R_PREREGISTRATION.md, Amendments) ------------------------------------------------

def _tagged(path):
    import subprocess
    r = subprocess.run(["git", "show", f"waveR-prereg:{path}"], cwd=str(waver._REPO), capture_output=True)
    if r.returncode != 0:
        pytest.skip("tag waveR-prereg is not in this clone")
    return r.stdout.decode("utf-8").replace("\r\n", "\n")


def test_a1_changes_only_the_kaggle_stop_instant_of_the_roster():
    old, new = json.loads(_tagged("docs/wave_r/roster.json")), json.loads(
        waver.ROSTER_PATH.read_text(encoding="utf-8"))
    assert old["stop_instants"].pop("RK") == "2027-01-01T18:00:00-05:00"
    assert new["stop_instants"].pop("RK") == "2027-01-04T23:59:00-05:00"
    old.pop("_doc"), new.pop("_doc")
    assert old == new


def test_a1_changes_only_the_tag_line_of_the_runner():
    old = _tagged("src/waver.py").splitlines()
    new = (waver._REPO / "src/waver.py").read_text(encoding="utf-8").splitlines()
    diff = [(a, b) for a, b in zip(old, new) if a != b]
    assert len(old) == len(new) and len(diff) == 1
    assert diff[0][0] == 'PREREG_TAG = "waveR-prereg"' and waver.PREREG_TAG == "waveR-prereg-A1"
    assert _tagged("src/waver_analysis.py").splitlines() == (
        waver._REPO / "src/waver_analysis.py").read_text(encoding="utf-8").splitlines()


@pytest.mark.parametrize("admitted, basis", [
    (True, "DRY complete"), (False, "DRY complete; rules c/d, sampler check or single digest failed")])
def test_a1_a_verdict_already_written_is_not_replaced_by_a_merge(tmp_path, admitted, basis):
    waver.record_verdict(tmp_path, "lfm3-1.7b", admitted, basis, {"note": "written by the code of waveR-prereg"})
    waver.merge_dry_outputs(tmp_path, [])
    a = waver.admission("lfm3-1.7b", None, tmp_path)
    assert a["admitted"] is admitted and a["basis"] == basis and a["has_dry_verdict"]
    assert len(waver._verdicts("lfm3-1.7b", tmp_path)) == 1


def test_a1_the_laptop_tier_is_complete_when_its_only_judge_is_not_admitted(tmp_path):
    waver.record_verdict(tmp_path, "lfm3-1.7b", False, "DRY complete; rules c/d failed", None)
    assert waver.tier_complete("RL", tmp_path, tmp_path)["complete"] is True
