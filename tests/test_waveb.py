"""Wave B gate tests: V2, V3, V4, V5, V7, V9, V10, V12 (MASTER_PLAN section b) and
every fix of the round-1 red team and code review (ml_revision/work/FIXES_R1.md)."""
from __future__ import annotations

import io
import json
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "src"))

from src import waveb  # noqa: E402
from src.dataset_builder_v2 import TEMPLATES  # noqa: E402
from src.judge_registry import main_axis_run_plan  # noqa: E402

RAW_A = REPO / "data" / "results_v2" / "raw"
NOTEBOOK = REPO.parent / "ml_revision" / "work" / "kaggle" / "judgesense_waveb_tierK.ipynb"


# ---- shared fixtures ----------------------------------------------------------

@pytest.fixture
def env(tmp_path, monkeypatch):
    """Benchmark and dry-run directories in tmp; a clean committed tree; stop far away."""
    raw, dry = tmp_path / "raw", tmp_path / "dryrun"
    monkeypatch.setattr(waveb, "OUT_DIR", raw)
    monkeypatch.setattr(waveb, "DRYRUN_DIR", dry)
    monkeypatch.setattr(waveb, "STOP_EPOCH", time.time() + 10 * 86400)
    monkeypatch.setattr(waveb, "git_state",
                        lambda: {"commit": "c" * 40, "waveb_in_commit": True, "dirty": False})
    monkeypatch.setattr(waveb, "ollama_digest", lambda tag, url=None: "deadbeef")
    monkeypatch.setattr(waveb, "ollama_server_meta",
                        lambda tag, url=None: {"server_version": "0.40.22", "gpu": "test-gpu",
                                               "chat_template_sha256": "t", "model_params_sha256": "p",
                                               "modelfile_system_empty": True})
    monkeypatch.setattr(waveb, "RETRY_SLEEP_S", 0)
    monkeypatch.setattr(waveb, "server_lock_path", lambda url=None: tmp_path / "server")
    monkeypatch.setattr(waveb, "assert_order", lambda *a, **k: None)   # tested on its own below
    monkeypatch.setattr(waveb, "assert_prereg_tag", lambda *a, **k: "waveB-prereg")   # round 5, tested below
    monkeypatch.setattr(waveb, "assert_quota", lambda *a, **k: {})                      # round 5, tested below
    for spec in waveb.all_judges().values():                            # admitted, digest pinned
        monkeypatch.setitem(spec, "admitted", True)
        monkeypatch.setitem(spec, "digest", "deadbeef")
    return {"raw": raw, "dry": dry, "tmp": tmp_path}


def _fake_call(tag, prompt, options, think, timeout=120, system=None, url=None):
    return {"raw": "A" if "A:" in prompt else "YES", "model_echoed": tag,
            "finish_reason": "stop", "input_tokens": 10, "output_tokens": 1,
            "thinking_chars": 0, "thinking_honoured": None if think is None else True,
            "latency_ms": 5, "load_ms": 0, "attempts": 1}


REQUIRED = {"call_key", "judge", "provider", "model_requested", "model_echoed", "digest", "task",
            "item_id", "row_id", "arm", "template", "order", "repeat_index", "design", "condition",
            "dry_run", "prompt_hash", "raw_text", "parsed_label", "parsed_label_answerline",
            "finish_reason", "truncated", "input_tokens", "output_tokens", "thinking_requested",
            "thinking_honoured", "temperature", "seed", "sampler", "timeout_s", "attempts", "ts",
            "runner_commit", "runner_dirty", "code_sha256", "server_version", "gpu",
            "chat_template_sha256", "latency_ms", "reasoning_model", "error", "system_prompt",
            "system_prompt_sha256", "registered_arm", "gold_label", "gold_position", "roster_sha256",
            "top_k", "modelfile_system_empty"}


def _rows(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")]


# ---- plan arithmetic (V4) ---------------------------------------------------

def test_registry_plan_counts():
    j = ["claude-haiku"]
    assert main_axis_run_plan(j)["calls_per_judge_with_repeat"] == 4280  # Wave A unchanged
    assert main_axis_run_plan(j, repeat_both_orders=True)["calls_per_judge_with_repeat"] == 5040
    assert main_axis_run_plan(j, repeat_both_orders=True,
                              subsample="S120")["calls_per_judge_with_repeat"] == 2960


def test_enumerated_plan_matches_registry():
    assert waveb.plan("S120")["calls_per_judge"] == 2960
    assert waveb.plan("X60")["calls_per_judge"] == 1800
    assert waveb.plan("REL500")["calls_per_judge"] == 2000  # all 250 relevance items, both orders, repeats
    assert waveb.plan("DRY")["calls_per_judge"] == 480      # at least 300 dry-run outputs
    assert waveb.plan("DRYTS")["calls_per_judge"] == 160    # the relevance part of DRY


def test_full_design_is_removed():
    """Decision D1 (red team B1): no design re-issues S120 items under another key."""
    assert "full" not in waveb.DESIGNS
    with pytest.raises(ValueError):
        list(waveb.iter_calls("full"))
    with pytest.raises(SystemExit):
        waveb.main(["--judge", "gemma4-e4b", "--design", "full", "--plan-only"])


def test_call_keys_unique_and_carry_condition():
    for d in waveb.DESIGNS:
        keys = [waveb.call_key(c, "T0__thinkoff") for c in waveb.iter_calls(d)]
        assert len(keys) == len(set(keys))
    c = next(waveb.iter_calls("S120"))
    ks = {waveb.call_key(c, waveb.condition_tag(t, th, s))
          for t in (0.0, 0.7) for th in (True, False, None, "medium") for s in ("wa", "none")}
    assert len(ks) == 16                                       # the system prompt is in the key
    assert waveb.condition_tag(0.0, False) == "T0__thinkoff__syswa"
    assert waveb.condition_tag(0.7, True, "none") == "T0.7__thinkon__sysnone"
    assert waveb.parse_condition("T0__thinkmedium__syswa") == (0.0, "medium", "wa")


def test_file_name_carries_temperature_and_thinking(tmp_path):
    p = waveb.out_path("j", "S120", waveb.condition_tag(0.7, True), tmp_path)
    assert p.name == "j__S120__T0.7__thinkon__syswa.jsonl"


# ---- issue order (B7, M9, minor: S120 first) --------------------------------

@pytest.mark.parametrize("design", ["S120", "DRY", "REL500", "DRYTS"])
def test_repeat_is_never_issued_right_after_its_own_prompt(design):
    calls = list(waveb.iter_calls(design))
    for prev, cur in zip(calls, calls[1:]):
        if cur["repeat_index"] == 1:
            assert cur["prompt"] != prev["prompt"]
    first_pos = {}
    for i, c in enumerate(calls):
        k = (c["row_id"], c["arm"])
        if c["repeat_index"] == 0:
            first_pos[k] = i
        else:
            assert i - first_pos[k] >= 2


def test_order_is_seeded_and_task_interleaved():
    a = [waveb.call_key(c, "x") for c in waveb.iter_calls("S120")]
    b = [waveb.call_key(c, "x") for c in waveb.iter_calls("S120")]
    assert a == b
    calls = list(waveb.iter_calls("S120"))
    assert {c["task"] for c in calls[:24]} == set(waveb.TASKS)
    # a stop after any whole number of blocks leaves the three 120-item tasks equal
    firsts = Counter(c["task"] for c in calls[: 24 * 60])
    assert firsts["factuality"] == firsts["coherence"]


def test_thinking_study_design_covers_all_relevance_rows():
    rows = {(c["row_id"], c["arm"], c["repeat_index"]) for c in waveb.iter_calls("REL500")}
    assert len(rows) == 2000 and {c["task"] for c in waveb.iter_calls("REL500")} == {"relevance"}
    assert len({c["row_id"] for c in waveb.iter_calls("REL500")}) == 500
    dry = {c["item_id"] for c in waveb.iter_calls("DRYTS")}
    assert dry == set(waveb.load_subsample("DRY")["relevance"])


def test_block_range_chunks_preserve_the_order():
    whole = [waveb.call_key(c, "x") for c in waveb.iter_calls("REL500")]
    parts = [waveb.call_key(c, "x") for a in range(0, 250, 50)
             for c in waveb.iter_calls("REL500", block_range=(a, a + 50))]
    assert parts == whole and waveb.n_blocks("REL500") == 250


# ---- V3 position balance ----------------------------------------------------

@pytest.mark.parametrize("design", ["S120", "X60", "REL500"])
def test_gold_at_A_is_half_in_every_endpoint_subset(design):
    """Per (task, arm, repeat_index) group, gold sits at A in exactly half the calls."""
    groups = defaultdict(Counter)
    for c in waveb.iter_calls(design):
        if c["task"] in ("relevance", "preference"):
            groups[(c["task"], c["arm"], c["repeat_index"])][c["gold_position"]] += 1
    assert groups
    for key, cnt in groups.items():
        assert cnt["A"] == cnt["B"], (design, key, dict(cnt))


@pytest.mark.skipif(not RAW_A.exists(), reason="Wave A raw files not present")
def test_wave_a_repeats_fail_balance_by_construction():
    """Documented, not gating Wave A: its repeats exist on original rows only,
    where relevance has gold at A in every row."""
    n_orig = n_swap = 0
    for line in open(RAW_A / "claude-haiku_relevance.jsonl", encoding="utf-8"):
        r = json.loads(line)
        if r.get("decision_a_repeat") is not None:
            if r["ab_order"] == "original":
                n_orig += 1
            else:
                n_swap += 1
    assert n_orig > 0 and n_swap == 0


# ---- V5 repeat identity -----------------------------------------------------

def test_repeat_prompt_is_byte_identical_to_its_arm():
    prim, rep = {}, {}
    for c in waveb.iter_calls("S120"):
        k = (c["row_id"], c["arm"])
        (rep if c["repeat_index"] else prim)[k] = waveb.prompt_hash(c["prompt"])
    assert prim.keys() == rep.keys() and len(prim) == 1480
    assert all(prim[k] == rep[k] for k in prim)


def test_repeat_covers_both_orders_and_both_arms():
    seen = {(c["task"], c["order"], c["arm"]) for c in waveb.iter_calls("S120")
            if c["repeat_index"] == 1}
    for t in ("relevance", "preference"):
        for o in ("original", "swapped"):
            for a in ("a", "b"):
                assert (t, o, a) in seen


# ---- V2 / V7 hashes ---------------------------------------------------------

def test_hashes_file_matches_code_and_data():
    committed = json.loads((REPO / "docs" / "wave_b" / "hashes.json").read_text(encoding="utf-8"))
    assert committed == waveb.frozen_hashes()
    assert len(committed["templates"]) == 20
    assert set(committed["code"]) == set(waveb.CODE_FILES)
    assert committed["waveA_reference"] is not None
    assert set(committed["subsamples"]) == {"S120", "X60", "DRY"}
    assert committed["roster"] == waveb.roster_sha256()
    assert "analysis/parser_audit.py" in committed["code"]            # admission rule c is pinned


def test_roster_change_leaves_the_code_hash_unchanged(tmp_path, monkeypatch):
    """Major M4: the second tag edits roster.json only; code_sha256 on every row is constant."""
    before = waveb.code_sha256()
    r = json.loads(waveb.ROSTER_PATH.read_text(encoding="utf-8"))
    r["judges"]["qwen3-14b"]["digest"] = "a" * 64
    p = tmp_path / "roster.json"
    p.write_text(json.dumps(r), encoding="utf-8")
    monkeypatch.setattr(waveb, "ROSTER_PATH", p)
    assert waveb.code_sha256() == before and waveb.roster_sha256() != json.loads(
        waveb.HASHES_PATH.read_text(encoding="utf-8"))["roster"]


def test_dataset_hash_is_recomputed_not_copied():
    frozen = json.loads((REPO / "data" / "v2" / "FROZEN.json").read_text(encoding="utf-8"))
    assert waveb.dataset_hashes() == {t: v["sha256"] for t, v in frozen["splits"].items()}


def test_assert_frozen_rejects_any_difference(tmp_path, monkeypatch):
    h = json.loads(waveb.HASHES_PATH.read_text(encoding="utf-8"))
    waveb.assert_frozen()
    h["dataset"]["coherence"] = "0" * 64
    p = tmp_path / "hashes.json"
    p.write_text(json.dumps(h), encoding="utf-8")
    monkeypatch.setattr(waveb, "HASHES_PATH", p)
    with pytest.raises(RuntimeError, match="dataset"):
        waveb.assert_frozen()


def test_parser_hashes_cover_label_sets_and_flags(monkeypatch):
    from src import structural_variants as sv
    p0, a0 = waveb.parser_hash(), waveb.answer_line_parser_hash()
    monkeypatch.setitem(sv.LABEL_SETS, "relevance", ("A", "B", "C"))
    assert waveb.parser_hash() != p0 and waveb.answer_line_parser_hash() != a0
    monkeypatch.undo()
    monkeypatch.setattr(waveb, "_ANSWER_PREFIX", re.compile(waveb._ANSWER_PREFIX.pattern))
    assert waveb.answer_line_parser_hash() != a0


def test_every_dataset_prompt_renders_from_its_template():
    """Wave B prompts are the Wave A prompts: rebuild each from TEMPLATES, byte for byte."""
    for task in waveb.TASKS:
        for row in waveb.load_rows(task):
            for arm in ("a", "b"):
                tmpl = TEMPLATES[task][int(row[f"template_{arm}"][1:]) - 1]
                vals = waveb._invert(tmpl, row[f"prompt_{arm}"])
                assert vals is not None, row["pair_id"]
                assert tmpl.format(**vals) == row[f"prompt_{arm}"]


def test_crossed_prompts_include_the_original_pair_on_every_row():
    for task in waveb.TASKS:
        for row in waveb.load_rows(task):
            cp = waveb.crossed_prompts(row)
            assert cp[row["template_a"]] == row["prompt_a"]
            assert cp[row["template_b"]] == row["prompt_b"]
            assert len(set(cp.values())) == 5


# ---- V12 subsamples (B6, M1) -------------------------------------------------

def test_subsamples_reproduce_and_nest():
    import subprocess
    r = subprocess.run([sys.executable, str(REPO / "scripts" / "make_subsamples.py"), "--check"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    s, x = waveb.load_subsample("S120"), waveb.load_subsample("X60")
    assert {t: len(v) for t, v in s.items()} == {"factuality": 120, "coherence": 120,
                                                  "relevance": 120, "preference": 130}
    assert {t: len(v) for t, v in x.items()} == {t: 60 for t in waveb.TASKS}
    for t in waveb.TASKS:
        assert set(x[t]) <= set(s[t])


def test_every_template_pair_is_balanced():
    sys.path.insert(0, str(REPO / "scripts"))
    import make_subsamples as ms
    s, x, d = (waveb.load_subsample(n) for n in ("S120", "X60", "DRY"))
    for t in waveb.TASKS:
        pool = ms.items(t)
        per = {"S120": 13 if t == "preference" else 12, "X60": 6}
        for name, ids in (("S120", s), ("X60", x)):
            cnt = Counter(pool[i][0] for i in ids[t])
            assert len(cnt) == 10 and set(cnt.values()) == {per[name]}, (t, name, cnt)
        # labels within each pair follow the largest-remainder quota of that pair
        if t != "preference":
            by_pair = defaultdict(Counter)
            full_pair = defaultdict(Counter)
            for i, (pair, lab, _) in pool.items():
                full_pair[pair][lab] += 1
            for i in s[t]:
                by_pair[pool[i][0]][pool[i][1]] += 1
            for pair, cnt in by_pair.items():
                assert dict(cnt) == {k: v for k, v in ms.allocate(full_pair[pair], 12).items() if v}
    for t in ("factuality", "coherence", "relevance"):
        assert not set(d[t]) & set(s[t]) and len(d[t]) == 20
    assert not set(d["preference_from_relevance"]) & (set(s["relevance"]) | set(d["relevance"]))


def test_dry_run_design_never_touches_confirmatory_items():
    s120 = waveb.load_subsample("S120")
    for c in waveb.iter_calls("DRY"):
        if c["task"] == "preference":
            assert c["item_id"].startswith("dryshape_")
            rel = c["item_id"][len("dryshape_"):]
            assert rel not in s120["relevance"]
            ti = int(c["template"][1:]) - 1
            assert waveb._invert(TEMPLATES["preference"][ti], c["prompt"]) is not None
        else:
            assert c["item_id"] not in s120[c["task"]]


# ---- V2 parser audit over Wave A -------------------------------------------

@pytest.mark.skipif(not RAW_A.exists(), reason="Wave A raw files not present")
def test_parser_audit_zero_unexplained_on_all_wave_a_files():
    sys.path.insert(0, str(REPO / "analysis"))
    import parser_audit
    res = parser_audit.audit_wave_a(RAW_A)
    assert res["files"] == 100
    assert res["counts"].get("UNEXPLAINED", 0) == 0, res["unexplained_examples"]


# ---- sampler, budgets, timeouts, retries (B7, B9, CR) ------------------------

def test_sampler_pins_every_field():
    s = waveb.sampler(0.0, 7, False)
    assert s == {"temperature": 0.0, "top_p": 1.0, "top_k": 1, "min_p": 0.0, "typical_p": 1.0,
                 "repeat_penalty": 1.0, "repeat_last_n": 0, "presence_penalty": 0.0,
                 "frequency_penalty": 0.0, "seed": 7, "num_ctx": 4096, "num_predict": 1024}
    assert "mirostat" not in s                       # not an Ollama 0.40.22 option (api/types.go)
    assert waveb.sampler(0.7, 7, False)["top_k"] == 1_000_000 > 262_144
    t = waveb.sampler(0.0, 7, True)
    assert (t["num_ctx"], t["num_predict"]) == (8192, 4096)
    assert waveb.sampler(0.0, 7, "medium")["num_predict"] == 4096


def test_thinking_study_budget_is_one_fixed_value_with_no_raise():
    """Decision E2 (round 3): one budget in all four cells, 4,096 output tokens in an
    8,192 context; no roster value can raise any budget."""
    spec = waveb.judge_spec("qwen3-14b")
    budgets = {json.dumps(waveb.budget_for(spec, "REL500", c["think"]), sort_keys=True)
               for c in waveb.cells_for(spec, "TS")}
    assert budgets == {json.dumps(waveb.BUDGET_TS, sort_keys=True)}
    assert waveb.BUDGET_TS == {"num_ctx": 8192, "num_predict": 4096}
    assert waveb.budget_for(spec, "DRYTS", False) == waveb.BUDGET_TS
    assert not hasattr(waveb, "ALLOWED_RAISES")
    for field in ("budget_ts", "budget_reasoning"):
        with pytest.raises(ValueError, match="no raise"):
            waveb.budget_for(dict(spec, **{field: {"num_ctx": 20480, "num_predict": 16384}}), "REL500", True)
    gpt = waveb.judge_spec("gpt-oss-20b")
    assert waveb.budget_for(gpt, "S120", "medium") == waveb.BUDGET_REASONING
    for name, sp in waveb.all_judges().items():
        assert "budget_ts" not in sp and "budget_reasoning" not in sp and "ts_blocks" not in sp, name
    waveb.assert_budget_fits(dict(waveb.BUDGET_TS))


def test_budget_must_fit_the_context():
    with pytest.raises(ValueError):
        waveb.assert_budget_fits({"num_ctx": 4096, "num_predict": 4096})


def test_timeouts_equal_the_preregistration():
    assert waveb.timeout_for(False, False) == 120
    assert waveb.timeout_for(None, False) == 120
    assert waveb.timeout_for(True, False) == 600
    assert waveb.timeout_for("medium", True) == 600
    assert waveb.timeout_for(False, False, "REL500") == waveb.timeout_for(True, False, "REL500") == 600


def test_retries_are_one_plus_three(monkeypatch):
    monkeypatch.setattr(waveb, "RETRY_SLEEP_S", 0)
    n = {"k": 0}

    def flaky():
        n["k"] += 1
        if n["k"] < 4:
            raise ConnectionError("x")
        return "ok"
    assert waveb._with_retries(flaky) == ("ok", 4)
    n["k"] = -10
    with pytest.raises(ConnectionError):
        waveb._with_retries(flaky)
    assert n["k"] == -6  # exactly four attempts


@pytest.mark.parametrize("exc,attempts", [
    (lambda: __import__("urllib.error").error.HTTPError("u", 404, "missing", {}, None), 1),
    (lambda: __import__("urllib.error").error.HTTPError("u", 503, "busy", {}, None), 4),
    (lambda: ValueError("bad json"), 1), (lambda: TimeoutError("slow"), 4),
    (lambda: __import__("urllib.error").error.URLError("refused"), 4)])
def test_only_transport_errors_are_retried(monkeypatch, exc, attempts):
    """Code review minor: HTTP 4xx and malformed responses are not retried."""
    monkeypatch.setattr(waveb, "RETRY_SLEEP_S", 0)
    n = {"k": 0}

    def fail():
        n["k"] += 1
        raise exc()
    with pytest.raises(Exception):
        waveb._with_retries(fail)
    assert n["k"] == attempts


def test_seed_policy():
    k = "S120|factuality|x|a|T1|0|T0.7__thinkoff"
    assert waveb.call_seed(7, k, fresh=False) == 7
    assert waveb.call_seed(7, k, fresh=True) == waveb.call_seed(7, k, fresh=True)
    assert waveb.call_seed(7, k, fresh=True) != waveb.call_seed(7, k + "1", fresh=True)


def test_think_validation():
    sp = waveb.WAVEB_LOCAL
    assert waveb.resolve_think(waveb.WAVEB_KAGGLE["qwen3-14b"], True) is True
    assert waveb.resolve_think(sp["gemma4-e4b"], True) is True  # U7 thinking study switched on (round 6)
    assert waveb.resolve_think(sp["qwen3-4b-2507-q4"], False) is False
    with pytest.raises(ValueError):
        waveb.resolve_think(sp["qwen3-4b-2507-q4"], True)       # not in the thinking arm
    with pytest.raises(ValueError):
        waveb.resolve_think(sp["phi4-mini"], True)              # no switch
    with pytest.raises(ValueError):
        waveb.resolve_think(sp["phi4-mini"], False)
    with pytest.raises(ValueError):
        waveb.resolve_think(sp["gemma4-e4b"], None)
    with pytest.raises(ValueError):
        waveb.resolve_think(waveb.WAVEB_KAGGLE["gpt-oss-20b"], False)
    assert waveb.resolve_think(waveb.WAVEB_KAGGLE["gpt-oss-20b"], "medium") == "medium"


# ---- roster (B1) -------------------------------------------------------------

def test_roster_has_class_release_date_and_source():
    for name, spec in waveb.all_judges().items():
        assert spec["cls"] in ("New", "Anchor", "Control"), name
        assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", spec["released"]), name
        assert spec["release_url"].startswith("https://"), name
        assert isinstance(spec["reasoning"], bool) and "licence" in spec
        new = spec["released"] > waveb.WAVE_A_WINDOW_END[:10]
        assert (spec["cls"] == "New") == new, name                    # decision D7
        assert set(spec["arms"]) <= set(waveb.ARMS), name
        assert spec["tier"] in ("L", "K") and spec["placement"] in ("local", "one_gpu", "split")
        if spec["admitted"]:
            assert re.fullmatch(r"[0-9a-f]{64}", spec["digest"]), name
        if spec["cls"] == "Anchor" and spec["arms"]:
            assert spec["wave_a_judge"], name
    for j in waveb.TS_JUDGES:
        assert "TS" in waveb.judge_spec(j)["arms"]
    assert waveb.ROSTER["wave_a_window_end"] == waveb.WAVE_A_WINDOW_END
    assert waveb.OLLAMA_VERSION == waveb.KAGGLE_OLLAMA_VERSION == "0.40.22"


def test_every_tier_k_arm_has_a_step_in_the_run_order():
    for tier in ("L", "K"):
        for name, spec in waveb.all_judges().items():
            if spec["tier"] != tier:
                continue
            for arm in spec["arms"]:
                assert any(arm in arms and c in ("*", spec["cls"]) for _, c, arms in waveb.RUN_ORDER[tier]), \
                    (name, arm)


@pytest.mark.skipif(not RAW_A.exists(), reason="Wave A raw files not present")
def test_wave_a_window_is_derived_from_raw_timestamps():
    ts = [json.loads(l).get("ts") for p in RAW_A.glob("*.jsonl") for l in open(p, encoding="utf-8")
          if l.strip()]
    ts = [t for t in ts if t]
    assert max(ts)[:19] == waveb.WAVE_A_WINDOW_END[:19]
    assert min(ts)[:19] == waveb.WAVE_A_WINDOW_START[:19]


# ---- runner with a stubbed Ollama (V9, V10, CR blocking and majors) ------------

def test_real_run_log_schema_resume_and_no_overwrite(env, monkeypatch):
    seen = []
    monkeypatch.setattr(waveb, "ollama_call",
                        lambda *a, **k: (seen.append(k.get("timeout")), _fake_call(*a, **k))[1])
    r1 = waveb.run_local("gemma4-e4b", "X60")
    assert r1["new"] == 1800 and not r1["dry_run"] and r1["arm"] == "X60"
    path = Path(r1["path"])
    assert path.parent == env["raw"] and path.name == "gemma4-e4b__X60__T0__thinkoff__syswa.jsonl"
    recs = _rows(path)
    for r in recs:
        assert REQUIRED <= r.keys(), REQUIRED - r.keys()
        assert r["thinking_requested"] is False and r["error"] is None and r["dry_run"] is False
        assert r["sampler"]["repeat_penalty"] == 1.0 and r["timeout_s"] == 120
    assert set(seen) == {120}
    before = path.read_text(encoding="utf-8")
    r2 = waveb.run_local("gemma4-e4b", "X60")   # resume
    assert r2["new"] == 0 and path.read_text(encoding="utf-8") == before


def test_dry_run_flags_force_the_dryrun_directory(env, monkeypatch):
    monkeypatch.setattr(waveb, "ollama_call", _fake_call)
    for kw in ({"items_per_task": 1}, {"limit_per_task": 3}):
        r = waveb.run_local("gemma4-e4b", "S120", **kw)
        assert Path(r["path"]).parent == env["dry"] and r["dry_run"]
        assert all(x["dry_run"] is True for x in _rows(r["path"]))
    r = waveb.run_local("gemma4-e4b", "DRY")
    assert Path(r["path"]).parent == env["dry"] and r["new"] == 480
    with pytest.raises(RuntimeError, match="benchmark directory"):
        waveb.run_local("gemma4-e4b", "S120", items_per_task=1, out_dir=env["raw"])
    assert not env["raw"].exists()


@pytest.mark.parametrize("bad", [{"dry_run": True, "design": "S120"}, {"design": "S120"},
                                 {"dry_run": False, "design": "DRY"}])
def test_real_run_refuses_when_raw_holds_dryrun_rows(env, monkeypatch, bad):
    monkeypatch.setattr(waveb, "ollama_call", _fake_call)
    env["raw"].mkdir(parents=True)
    (env["raw"] / "x.jsonl").write_text(json.dumps({"call_key": "k", **bad}) + "\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="dry-run"):
        waveb.run_local("gemma4-e4b", "X60")


def test_real_run_refuses_dirty_tree_or_commit_without_runner(env, monkeypatch):
    monkeypatch.setattr(waveb, "ollama_call", _fake_call)
    monkeypatch.setattr(waveb, "git_state", lambda: {"commit": "c", "waveb_in_commit": True, "dirty": True})
    with pytest.raises(RuntimeError, match="dirty"):
        waveb.run_local("gemma4-e4b", "X60")
    with pytest.raises(RuntimeError, match="dirty"):
        waveb.run_local("gemma4-e4b", "DRY")                       # dry run too, unless allowed
    r = waveb.run_local("gemma4-e4b", "DRY", allow_dirty=True)
    assert all(x["runner_dirty"] is True for x in _rows(r["path"]))
    monkeypatch.setattr(waveb, "git_state", lambda: {"commit": "c", "waveb_in_commit": False, "dirty": False})
    with pytest.raises(RuntimeError, match="does not contain"):
        waveb.run_local("gemma4-e4b", "X60")


def test_without_git_a_real_run_needs_an_attested_commit(env, monkeypatch):
    monkeypatch.setattr(waveb, "ollama_call", _fake_call)
    monkeypatch.setattr(waveb, "git_state", lambda: {"commit": None, "waveb_in_commit": None, "dirty": None})
    with pytest.raises(RuntimeError, match="attested"):
        waveb.run_local("gemma4-e4b", "X60")
    r = waveb.run_local("gemma4-e4b", "X60", attested_commit="a" * 40)
    assert _rows(r["path"])[0]["runner_commit"] == "a" * 40


def test_stop_instant_is_enforced(env, monkeypatch):
    monkeypatch.setattr(waveb, "ollama_call", _fake_call)
    monkeypatch.setattr(waveb, "STOP_EPOCH", time.time() - 1)
    with pytest.raises(RuntimeError, match="stop instant"):
        waveb.run_local("gemma4-e4b", "X60")


def test_deadline_stops_mid_run(env, monkeypatch):
    clock = {"t": time.time()}

    def fake_time():
        clock["t"] += 1.0
        return clock["t"]
    monkeypatch.setattr(waveb, "ollama_call", _fake_call)
    start = clock["t"]
    monkeypatch.setattr(waveb.time, "time", fake_time)
    r = waveb.run_local("gemma4-e4b", "X60", deadline=start + 200)
    assert 0 < r["new"] < 1800


def test_errored_call_is_logged_missing_and_retried_on_resume(env, monkeypatch):
    calls = {"n": 0}

    def flaky(*a, **k):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("boom")
        return _fake_call(*a, **k)
    monkeypatch.setattr(waveb, "ollama_call", flaky)
    p = Path(waveb.run_local("gemma4-e4b", "X60")["path"])
    first = p.read_text(encoding="utf-8").splitlines()
    errs = [json.loads(l) for l in first if json.loads(l)["error"]]
    assert len(errs) == 1 and errs[0]["parsed_label"] is None and errs[0]["parsed_label_answerline"] is None
    assert errs[0]["attempts"] == 4
    monkeypatch.setattr(waveb, "ollama_call", _fake_call)
    waveb.run_local("gemma4-e4b", "X60")
    after = p.read_text(encoding="utf-8").splitlines()
    assert after[: len(first)] == first                      # nothing rewritten
    assert len(after) == len(first) + 1                      # one retry appended
    assert len(waveb.completed_keys(p)) == len(first)


def test_consecutive_errors_stop_the_run(env, monkeypatch):
    n = {"k": 0}

    def dead(*a, **k):
        n["k"] += 1
        if n["k"] in (1, 3):
            return _fake_call(*a, **k)
        raise OSError("server gone")
    monkeypatch.setattr(waveb, "ollama_call", dead)
    monkeypatch.setattr(waveb, "health_probe", lambda spec, url=None: {"ok": True, "error": None})  # round 6
    with pytest.raises(RuntimeError, match="10 consecutive"):
        waveb.run_local("gemma4-e4b", "X60")
    assert n["k"] == 3 + 10


def test_lock_blocks_a_second_process(env, monkeypatch):
    monkeypatch.setattr(waveb, "ollama_call", _fake_call)
    p = waveb.out_path("gemma4-e4b", "X60", "T0__thinkoff__syswa", env["raw"])
    p.parent.mkdir(parents=True)
    Path(str(p) + ".lock").write_text("1")
    with pytest.raises(RuntimeError, match="lock"):
        waveb.run_local("gemma4-e4b", "X60")


def test_truncation_is_flagged_and_scored_by_one_rule_in_the_thinking_study(env, monkeypatch):
    def cut(*a, **k):
        return dict(_fake_call(*a, **k), raw="A", finish_reason="length")
    monkeypatch.setattr(waveb, "ollama_call", cut)
    for think in (True, False):
        for s in ("wa", "none"):
            rows = _rows(waveb.run_local("qwen3-14b", "DRYTS", 0.0, think, sys_prompt=s)["path"])
            assert len(rows) == 160
            assert all(r["truncated"] and r["parsed_label"] == "UNCLEAR" and r["truncation_scored_unclear"]
                       for r in rows)
            assert all(r["num_predict"] == 4096 and r["num_ctx"] == 8192 and r["timeout_s"] == 600
                       and r["system_prompt"] == s for r in rows)
    off = _rows(waveb.run_local("gemma4-e4b", "DRY", 0.0, False)["path"])
    rel = [r for r in off if r["task"] == "relevance"]
    assert all(r["truncated"] and not r["truncation_scored_unclear"] for r in off)   # Wave A rule
    assert all(r["parsed_label"] == "A" for r in rel)


def test_kaggle_resume_is_cumulative_across_three_sessions(env, monkeypatch):
    """Tier K runs through run_local (Ollama on Kaggle); each session merges earlier output."""
    issued = Counter()

    def call(tag, prompt, options, think, timeout=120, system=None, url=None):
        issued[(prompt, options["seed"])] += 1
        return _fake_call(tag, prompt, options, think)
    monkeypatch.setattr(waveb, "ollama_call", call)
    spec = dict(waveb.WAVEB_KAGGLE["qwen3-14b"], digest="deadbeef")
    clock = {"t": time.time()}

    def fake_time():
        clock["t"] += 1.0
        return clock["t"]
    monkeypatch.setattr(waveb.time, "time", fake_time)
    s1, s2, s3 = (env["tmp"] / f"s{i}" for i in (1, 2, 3))
    kw = dict(attested_commit="a" * 40, spec=spec)
    r1 = waveb.run_local("qwen3-14b", "X60", out_dir=s1, deadline=clock["t"] + 300, **kw)
    r2 = waveb.run_local("qwen3-14b", "X60", out_dir=s2, deadline=clock["t"] + 600, prior_dirs=[s1], **kw)
    # session 3 attaches only session 2's output, which is cumulative
    r3 = waveb.run_local("qwen3-14b", "X60", out_dir=s3, prior_dirs=[s2], **kw)
    assert 0 < r1["new"] and 0 < r2["new"] and r1["new"] + r2["new"] + r3["new"] == 1800
    assert r2["merged"] == r1["new"] and r3["merged"] == r1["new"] + r2["new"]
    assert max(issued.values()) == 1                     # no call issued twice
    rows = _rows(r3["path"])
    assert len({r["call_key"] for r in rows}) == 1800 == len(rows)
    assert all(r["digest"] == "deadbeef" and r["provider"] == "ollama" for r in rows)
    assert waveb.merge_prior(Path(r3["path"]), [s1, s2]) == 0   # merging again adds nothing


def test_benchmark_run_refuses_unpinned_digest_and_non_admitted_judge(env, monkeypatch):
    """Major M3 and code review major 1: every tier, not only Tier K."""
    monkeypatch.setattr(waveb, "ollama_call", _fake_call)
    for name in ("gpt-oss-20b", "gemma4-e4b"):
        spec = dict(waveb.judge_spec(name), digest="UNSET")
        think = "medium" if name == "gpt-oss-20b" else False
        with pytest.raises(RuntimeError, match="no pinned digest"):
            waveb.run_local(name, "S120", 0.0, think, spec=spec, out_dir=env["tmp"] / "k")
        with pytest.raises(RuntimeError, match="is not the pinned"):
            waveb.run_local(name, "S120", 0.0, think, spec=dict(spec, digest="f" * 64), out_dir=env["tmp"] / "k")
        with pytest.raises(RuntimeError, match="not admitted"):
            waveb.run_local(name, "S120", 0.0, think, spec=dict(spec, admitted=False), out_dir=env["tmp"] / "k")
    spec = dict(waveb.judge_spec("gpt-oss-20b"), digest="UNSET", admitted=False)
    r = waveb.run_local("gpt-oss-20b", "DRY", 0.0, "medium", spec=spec)       # dry runs measure it
    rows = _rows(r["path"])
    assert all(x["reasoning_model"] and x["reasoning_effort"] == "medium" and x["num_predict"] == 4096
               and x["thinking_requested"] == "medium" and x["timeout_s"] == 600 for x in rows)


def test_unregistered_cells_are_refused(env, monkeypatch):
    """Decision D6: a cell outside ARMS cannot be run (so it can never be unanalysed)."""
    monkeypatch.setattr(waveb, "ollama_call", _fake_call)
    for judge, design, temp, think, s in (("gemma4-e4b", "S120", 0.0, False, "none"),
                                          ("qwen3-14b", "S120", 0.0, True, "wa"),
                                          ("qwen3-14b", "X60", 0.7, False, "wa"),
                                          ("qwen3-4b-2507-q4", "REL500", 0.0, False, "wa"),
                                          ("qwen3-14b", "REL500", 0.7, True, "wa")):
        with pytest.raises(ValueError):
            waveb.run_local(judge, design, temp, think, sys_prompt=s, out_dir=env["tmp"] / "u")


def test_server_version_and_modelfile_system_are_enforced(env, monkeypatch):
    monkeypatch.setattr(waveb, "ollama_call", _fake_call)
    monkeypatch.setattr(waveb, "ollama_server_meta", lambda tag, url=None: {
        "server_version": "0.40.23", "modelfile_system_empty": True})
    with pytest.raises(RuntimeError, match="0.40.22"):
        waveb.run_local("gemma4-e4b", "DRY")                     # dry runs too
    monkeypatch.setattr(waveb, "ollama_server_meta", lambda tag, url=None: {
        "server_version": "0.40.22", "modelfile_system_empty": False})
    with pytest.raises(RuntimeError, match="SYSTEM"):
        waveb.run_local("qwen3-14b", "DRYTS", 0.0, False, sys_prompt="none")
    waveb.run_local("qwen3-14b", "DRYTS", 0.0, False, sys_prompt="wa")


def test_no_system_cell_sends_no_system_message(monkeypatch):
    sent = {}

    def urlopen(req, timeout=None):
        sent["body"] = json.loads(req.data)
        return _Resp(json.dumps({"model": "m", "message": {"content": "A"}, "done_reason": "stop"}).encode())
    monkeypatch.setattr(waveb.urllib.request, "urlopen", urlopen)
    waveb.ollama_call("qwen3:14b", "PROMPT", waveb.sampler(0.0, 1, True, waveb.BUDGET_TS), True, system=None)
    assert sent["body"]["messages"] == [{"role": "user", "content": "PROMPT"}]


def test_one_client_per_server(env, monkeypatch):
    monkeypatch.setattr(waveb, "ollama_call", _fake_call)
    Path(str(env["tmp"] / "server") + ".lock").write_text("1")
    with pytest.raises(RuntimeError, match="lock"):
        waveb.run_local("gemma4-e4b", "DRY")


def test_run_order_gate(tmp_path):
    """Decision D5: K2 (Anchors at T0.7) waits until every admitted Anchor finished K1;
    an error row counts as attempted; the last step waits for everything before it."""
    judges = {k: dict(v) for k, v in waveb.all_judges().items()}
    for k, v in judges.items():
        v["admitted"] = k in ("qwen3-14b", "llama3.1-8b", "gpt-oss-20b")
    raw = tmp_path / "gate"
    raw.mkdir()
    with pytest.raises(RuntimeError, match="K2 waits"):
        waveb.assert_order("K", "qwen3-14b", "T07", [raw], judges)
    waveb.assert_order("K", "qwen3-14b", "T0", [raw], judges)          # K1 itself is free
    s120 = list(waveb.iter_calls("S120"))
    paths = {}
    for j in ("qwen3-14b", "llama3.1-8b"):
        cond = waveb.cells_for(judges[j], "T0")[0]["condition"]
        keys = [waveb.call_key(x, cond) for x in s120]
        paths[j] = (waveb.out_path(j, "S120", cond, raw), keys)
        paths[j][0].write_text("\n".join(json.dumps({"call_key": k}) for k in keys[:-1]) + "\n",
                               encoding="utf-8")
    with pytest.raises(RuntimeError, match="1 calls"):
        waveb.assert_order("K", "qwen3-14b", "T07", [raw], judges)
    for j, (p, keys) in paths.items():
        with open(p, "a", encoding="utf-8") as f:
            f.write(json.dumps({"call_key": keys[-1], "error": "boom"}) + "\n")
    waveb.assert_order("K", "qwen3-14b", "T07", [raw], judges)
    with pytest.raises(RuntimeError, match="K6 waits"):
        waveb.assert_order("K", "gpt-oss-20b", "RSN", [raw], judges)


def _write_keys(raw, judge, spec, design, br=None):
    for c in waveb.cells_for(spec, "TS" if design == "REL500" else c_arm(spec, design)):
        keys = [waveb.call_key(x, c["condition"]) for x in waveb.planned_calls(spec, design, br)]
        p = waveb.out_path(judge, design, c["condition"], raw)
        with open(p, "a", encoding="utf-8") as f:
            f.write("".join(json.dumps({"call_key": k}) + "\n" for k in keys))


def c_arm(spec, design):
    return {"S120": "T0"}[design]


def _gate_judges(**ts):
    judges = {k: dict(v) for k, v in waveb.all_judges().items()}
    for k, v in judges.items():
        v["admitted"] = k in ("qwen3-8b", "qwen3-14b", "qwen4-35b-a3b")
        if k in ts:
            v["ts_testable"] = ts[k]
    return judges


def _k1_k2_done(raw, judges):
    for j in ("qwen3-8b", "qwen3-14b"):
        for arm in ("T0", "T07"):
            for c in waveb.cells_for(judges[j], arm):
                keys = [waveb.call_key(x, c["condition"]) for x in waveb.planned_calls(judges[j], "S120")]
                waveb.out_path(j, "S120", c["condition"], raw).write_text(
                    "".join(json.dumps({"call_key": k}) + "\n" for k in keys), encoding="utf-8")


def test_run_order_splits_the_thinking_study_around_the_new_judge(tmp_path):
    """Decision E1 (round 3): K1, K2, K3a (items 0-124), K4 (New judge), K3b (items
    125-249), K5, K6. K4 waits for K3a only; K3b waits for K4."""
    assert [s[0] for s in waveb.RUN_ORDER["K"]] == ["K1", "K2", "K3a", "K4", "K3b", "K5", "K6"]
    judges = _gate_judges()
    raw = tmp_path / "gate"
    raw.mkdir()
    _k1_k2_done(raw, judges)
    waveb.assert_order("K", "qwen3-14b", "TS", [raw], judges, block_range=(0, 25))       # K3a may start
    with pytest.raises(RuntimeError, match="K4 waits"):
        waveb.assert_order("K", "qwen4-35b-a3b", "T0", [raw], judges)
    for j in ("qwen3-8b", "qwen3-14b"):                                                  # K3a complete
        _write_keys(raw, j, judges[j], "REL500", (0, waveb.TS_SPLIT))
    waveb.assert_order("K", "qwen4-35b-a3b", "T0", [raw], judges)                       # K4 allowed with
    waveb.assert_order("K", "qwen4-35b-a3b", "T07", [raw], judges)                      # K3b not started
    with pytest.raises(RuntimeError, match="K3b waits"):
        waveb.assert_order("K", "qwen3-14b", "TS", [raw], judges, block_range=(125, 150))
    with pytest.raises(ValueError, match="cross"):
        waveb.assert_order("K", "qwen3-14b", "TS", [raw], judges, block_range=(100, 150))
    with pytest.raises(ValueError, match="cross"):
        waveb.assert_order("K", "qwen3-14b", "TS", [raw], judges)                       # (0, 250) crosses


def test_an_untestable_thinking_study_plans_no_calls_and_never_gates(tmp_path):
    """Code review round 3 blocking: ts_testable false means no TS call is planned,
    so K4 and later steps are not refused for ever; the runner refuses its TS cells."""
    judges = _gate_judges(**{"qwen3-14b": False})
    assert list(waveb.planned_calls(judges["qwen3-14b"], "REL500")) == []
    assert not any(n == "qwen3-14b" and c["arm"] == "TS" for _, _, n, c, _ in waveb.step_cells("K", judges))
    raw = tmp_path / "gate"
    raw.mkdir()
    _k1_k2_done(raw, judges)
    _write_keys(raw, "qwen3-8b", judges["qwen3-8b"], "REL500", (0, waveb.TS_SPLIT))     # 8B K3a done, 14B none
    waveb.assert_order("K", "qwen4-35b-a3b", "T0", [raw], judges)
    with pytest.raises(RuntimeError, match="qwen3-8b TS"):
        waveb.assert_order("K", "qwen3-14b", "X60", [raw], judges)                     # K5 waits for 8B's K3b


def test_runner_refuses_the_thinking_study_of_an_untestable_judge(env, monkeypatch):
    monkeypatch.setattr(waveb, "ollama_call", _fake_call)
    spec = dict(waveb.judge_spec("qwen3-14b"), ts_testable=False, admitted=True, digest="deadbeef")
    with pytest.raises(RuntimeError, match="not testable"):
        waveb.run_local("qwen3-14b", "REL500", 0.0, True, spec=spec, block_range=(0, 25))
    waveb.run_local("qwen3-14b", "DRYTS", 0.0, True, spec=spec)                       # the DRY rule's input runs


def test_merge_refuses_dry_rows_from_a_prior_session_for_a_real_run(env, monkeypatch):
    monkeypatch.setattr(waveb, "ollama_call", _fake_call)
    prior = env["tmp"] / "prior"
    prior.mkdir()
    (prior / "gemma4-e4b__X60__T0__thinkoff__syswa.jsonl").write_text(
        json.dumps({"call_key": "k", "dry_run": True, "design": "X60"}) + "\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="dry-run"):
        waveb.run_local("gemma4-e4b", "X60", prior_dirs=[prior])


def _projections(out_dir, tier):
    p = Path(out_dir) / f"PROJECTION_{tier}.ndjson"
    return [json.loads(l) for l in open(p, encoding="utf-8")]


def test_projection_is_written_before_every_run_and_every_500_calls(env, monkeypatch):
    """Round 3 (B1 item 4): per-step projection from logged latencies, before every
    run and after every 500 calls of a run; never a *.jsonl file."""
    monkeypatch.setattr(waveb, "ollama_call", lambda *a, **k: dict(_fake_call(*a, **k), latency_ms=2000))
    r = waveb.run_local("gemma4-e4b", "X60")
    proj = _projections(env["raw"], "L")
    assert len(proj) == 1 + 1800 // 500
    first, last = proj[0], proj[-1]
    x60 = [c for c in first["steps"]["L3"]["cells"] if c["judge"] == "gemma4-e4b"][0]
    assert x60["remaining"] == 1800 and x60["basis"].startswith("assumed")
    x60 = [c for c in last["steps"]["L3"]["cells"] if c["judge"] == "gemma4-e4b"][0]
    assert x60["remaining"] == 300 and x60["s_per_call"] == 2.0 and x60["basis"] == "measured (1500 calls)"
    assert "stop issuing" in last["rule"] and r["projection"] == last
    assert not list(env["raw"].glob("PROJECTION*.jsonl"))
    waveb.run_local("gemma4-e4b", "X60")                                   # resume: still a clean raw dir


def test_projection_is_written_during_a_chunked_thinking_study(env, monkeypatch):
    def call(*a, **k):
        on = a[3] is True
        return dict(_fake_call(*a, **k), latency_ms=20000 if on else 1000)
    monkeypatch.setattr(waveb, "ollama_call", call)
    spec = waveb.judge_spec("qwen3-14b")
    for start in range(0, 50, waveb.TS_CHUNK):
        for c in waveb.cells_for(spec, "TS"):
            waveb.run_local("qwen3-14b", "REL500", 0.0, c["think"], sys_prompt=c["sys"],
                            block_range=(start, start + waveb.TS_CHUNK))
    proj = _projections(env["raw"], "K")
    assert len(proj) == 8                                   # one before each 200-call invocation
    # invocation order per chunk: off/wa, off/none, on/wa, on/none
    before = {c["condition"]: c for c in proj[2]["steps"]["K3a"]["cells"] if c["judge"] == "qwen3-14b"}
    assert before["T0__thinkon__syswa"]["basis"] == "assumed (0 measured calls)"
    k3a = {c["condition"]: c for c in proj[6]["steps"]["K3a"]["cells"] if c["judge"] == "qwen3-14b"}
    assert k3a["T0__thinkon__syswa"]["remaining"] == 1000 - 200
    assert k3a["T0__thinkon__syswa"]["basis"] == "measured (200 calls)"    # 200 thinking-on calls needed
    assert k3a["T0__thinkon__syswa"]["s_per_call"] == 20.0
    assert k3a["T0__thinkoff__syswa"]["s_per_call"] == 1.0
    assert "K3b" in proj[-1]["steps"] and "K4" in proj[-1]["steps"]


def test_projection_from_dry_rows_for_every_candidate(tmp_path):
    dry = tmp_path / "dry"
    dry.mkdir()
    cond = "T0__thinkon__syswa"
    rows = [{"judge": "qwen3-8b", "call_key": f"k{i}", "condition": cond, "design": "DRYTS", "error": None,
             "latency_ms": 10000, "ts": str(i)} for i in range(250)]
    (dry / f"qwen3-8b__DRYTS__{cond}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows),
                                                       encoding="utf-8")
    proj = waveb.project_plan("K", [], throughput_dirs=[dry], all_candidates=True)
    c = [x for x in proj["steps"]["K3a"]["cells"] if x["judge"] == "qwen3-8b" and x["condition"] == cond][0]
    assert c["s_per_call"] == 10.0 and c["remaining"] == 1000 and c["hours"] == pytest.approx(1000 * 10 / 3600, abs=1e-3)
    assert set(proj["steps"]) == {"K1", "K2", "K3a", "K4", "K3b", "K5", "K6"}
    assert proj["steps"]["K6"]["hours_wall_two_servers"] == proj["steps"]["K6"]["hours_serial"]   # split runs alone


def test_thinking_study_cells_run_in_interleaved_chunks(env, monkeypatch):
    monkeypatch.setattr(waveb, "ollama_call", _fake_call)
    spec = waveb.judge_spec("qwen3-14b")
    for start in range(0, 250, 125):
        for c in waveb.cells_for(spec, "TS"):
            waveb.run_local("qwen3-14b", "REL500", 0.0, c["think"], sys_prompt=c["sys"],
                            block_range=(start, start + 125), attested_commit=None)
    for c in waveb.cells_for(spec, "TS"):
        p = waveb.out_path("qwen3-14b", "REL500", c["condition"], env["raw"])
        assert len(waveb.completed_keys(p)) == 2000
        assert {r["registered_arm"] for r in _rows(p)} == {"TS"}


def test_k3a_is_the_first_125_items_of_the_seeded_order(env, monkeypatch):
    """Decision E1: K3a runs items 0-124 of the pre-registered seeded order, K3b the rest;
    the item split is fixed in code (no roster field)."""
    monkeypatch.setattr(waveb, "ollama_call", _fake_call)
    spec = waveb.judge_spec("qwen3-14b")
    assert waveb.TS_SPLIT == 125 and waveb.TS_ITEMS == 250 and not hasattr(waveb, "ts_blocks")
    assert len(list(waveb.planned_calls(spec, "REL500", waveb.TS_STEP_BLOCKS["K3a"]))) == 1000
    assert len(list(waveb.planned_calls(spec, "REL500"))) == 2000
    r = waveb.run_local("qwen3-14b", "REL500", 0.0, True, spec=spec, block_range=(0, waveb.TS_SPLIT))
    assert r["new"] == 1000
    first = [c["item_id"] for c in waveb.iter_calls("REL500")][:1000]
    assert {x["item_id"] for x in _rows(r["path"])} == set(first)


def test_a_timeout_at_temperature_0_is_an_error_row_and_is_reissued(env, monkeypatch):
    """Round 4, decision G5: a temperature-0 call whose attempts all timed out is an
    error row like any other (never data), re-issued on resume; the old skip is gone."""
    n = {"k": 0}

    def slow(*a, **k):
        n["k"] += 1
        if n["k"] == 2:
            raise TimeoutError("timed out")
        return _fake_call(*a, **k)
    monkeypatch.setattr(waveb, "ollama_call", slow)
    p = Path(waveb.run_local("gemma4-e4b", "X60")["path"])
    errs = [r for r in _rows(p) if r["error"]]
    assert len(errs) == 1 and errs[0]["timeout_exhausted"] is True and errs[0]["parsed_label"] is None
    assert not hasattr(waveb, "timed_out_keys")
    assert waveb.run_local("gemma4-e4b", "X60")["new"] == 1                  # re-issued at temperature 0
    assert len(waveb.completed_keys(p)) == 1800


def test_timeout_exhausted_needs_every_attempt_to_time_out(monkeypatch):
    """Round 4, M5: the flag comes from every attempt, not from the last exception."""
    monkeypatch.setattr(waveb, "RETRY_SLEEP_S", 0)
    seq = iter([TimeoutError("timed out"), ConnectionError("reset"), TimeoutError("timed out"),
                TimeoutError("timed out")])

    def fail():
        raise next(seq)
    with pytest.raises(TimeoutError) as e:
        waveb._with_retries(fail)
    assert e.value.waveb_attempt_timeouts == [True, False, True, True]


def test_mixed_failures_are_not_timeout_exhausted_and_stalls_stop_the_run(env, monkeypatch):
    """Round 6, K1: the stall rule needs 3 distinct failed keys AND a failed health probe;
    with the probe returning, only the 10-error guard stops a run, as a plain stop."""
    def mixed(*a, **k):
        err = ConnectionError("reset")
        err.waveb_attempt_timeouts = [True, False, True, True]
        raise err
    monkeypatch.setattr(waveb, "ollama_call", mixed)                      # the probe fails too
    with pytest.raises(waveb.ServerFailure, match="health probe failed"):
        waveb.run_local("gemma4-e4b", "X60")
    rows = _rows(waveb.out_path("gemma4-e4b", "X60", "T0__thinkoff__syswa", env["raw"]))
    assert len(rows) == waveb.STALL_MIN_KEYS == 3 and not any(r["timeout_exhausted"] for r in rows)
    assert rows[0]["attempts"] == 4
    assert len(waveb._read_ndjson([env["raw"]], waveb.SERVE_FAILURES_FILE)) == 1
    monkeypatch.setattr(waveb, "health_probe", lambda spec, url=None: {"ok": True, "error": None})
    with pytest.raises(RuntimeError, match="10 consecutive calls errored while the health probe returned") as e:
        waveb.run_local("gemma4-e4b", "X60")
    assert not isinstance(e.value, waveb.ServerFailure)
    assert len(_rows(waveb.out_path("gemma4-e4b", "X60", "T0__thinkoff__syswa", env["raw"]))) == 13
    assert len(waveb._read_ndjson([env["raw"]], waveb.SERVE_FAILURES_FILE)) == 1   # a plain stop logs none

    def stalled(*a, **k):
        err = TimeoutError("timed out")
        err.waveb_attempt_timeouts = [True] * 4
        raise err
    monkeypatch.setattr(waveb, "ollama_call", stalled)
    monkeypatch.setattr(waveb, "health_probe", lambda spec, url=None: {"ok": False, "error": "timed out"})
    with pytest.raises(waveb.ServerFailure, match="3 consecutive calls failed over 3 distinct keys"):
        waveb.run_local("gemma4-e4b", "S120", 0.7, False)
    rows = _rows(waveb.out_path("gemma4-e4b", "S120", "T0.7__thinkoff__syswa", env["raw"]))
    assert len(rows) == 3 and all(r["timeout_exhausted"] for r in rows)
    assert not hasattr(waveb, "MAX_CONSECUTIVE_TIMEOUTS")


def test_manipulation_check_fields_are_logged_per_call(env, monkeypatch):
    """Decision E3: per call, whether a trace was produced, its estimated token count,
    the trace text, a coded repetition flag, done_reason and token counts."""
    f = waveb.trace_fields("abc" * 300, "A", 100)
    assert f["trace_produced"] and f["trace_tokens_est"] == round(100 * 900 / 901) and f["tail_repeat"]
    g = waveb.trace_fields("", "<think>x</think>B", 10)
    assert g["trace_produced"] and g["thinking_text"] == ""
    h = waveb.trace_fields("", "B", 1)
    assert not h["trace_produced"] and h["trace_tokens_est"] is None and not h["tail_repeat"]
    # round 4: an empty or blank trace is no trace
    for thinking, content in (("", "<think></think>B"), ("", "<think>\n\n</think>\nB"), ("  \n", "B")):
        assert not waveb.trace_fields(thinking, content, 5)["trace_produced"]
    assert waveb.trace_fields("", "<think> x </think>B", 5)["trace_produced"]

    def call(*a, **k):
        return dict(_fake_call(*a, **k), output_tokens=50, **waveb.trace_fields("think " * 20, "A", 50))
    monkeypatch.setattr(waveb, "ollama_call", call)
    rows = _rows(waveb.run_local("qwen3-14b", "DRYTS", 0.0, True, sys_prompt="wa")["path"])
    for r in rows:
        assert r["trace_produced"] is True and r["thinking_text"].startswith("think")
        assert r["trace_tokens_est"] > 0 and r["finish_reason"] == "stop" and r["output_tokens"] == 50
        assert {"input_tokens", "eval_ms", "prompt_eval_ms", "tail_repeat", "timeout_exhausted"} <= r.keys()


def test_ts_dry_rule_is_the_only_route_to_untestable(tmp_path):
    """Decision E2: ts_testable false only when 10% or more of the 320 thinking-on DRYTS
    calls end at the cap (a call that timed out on every attempt counts as a cap hit)."""
    def write(judge, n_cut, n_timeout=0):
        for k, s in enumerate(("wa", "none")):
            rows = [{"call_key": f"{s}{i}", "error": None, "truncated": (k == 0 and i < n_cut),
                     "trace_produced": True} for i in range(160)]
            rows += [{"call_key": f"t{i}", "error": "TimeoutError", "timeout_exhausted": True}
                     for i in range(n_timeout if k == 0 else 0)]
            rows += [{"call_key": "x", "error": "HTTPError 500"}]          # not a call that returned
            (tmp_path / f"{judge}__DRYTS__T0__thinkon__sys{s}.jsonl").write_text(
                "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    write("qwen3-8b", 31)
    write("qwen3-14b", 30, n_timeout=3)
    res = waveb.ts_dry_rule(tmp_path)
    assert res["qwen3-8b"]["thinking_on_calls"] == 320 and res["qwen3-8b"]["cap_hits"] == 31
    assert res["qwen3-8b"]["ts_testable"] is True                       # 31 / 320 < 0.10
    assert res["qwen3-14b"]["cap_hits"] == 33 and res["qwen3-14b"]["ts_testable"] is False
    assert waveb.TS_UNTESTABLE_CAP_RATE == 0.10


def test_ts_dry_rule_needs_the_thinking_switch_to_be_honoured(tmp_path):
    """Round 4, G7: the rule prints the thinking-on trace share and is false below one
    half; a key that timed out and later returned counts once, by its success."""
    def write(judge, n_trace, retry_ok=False):
        for s in ("wa", "none"):
            rows = [{"call_key": f"{s}{i}", "error": None, "truncated": False, "trace_produced": i < n_trace}
                    for i in range(160)]
            rows += [{"call_key": "late", "error": "TimeoutError", "timeout_exhausted": True}]
            if retry_ok:
                rows += [{"call_key": "late", "error": None, "truncated": False, "trace_produced": True}]
            (tmp_path / f"{judge}__DRYTS__T0__thinkon__sys{s}.jsonl").write_text(
                "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    write("qwen3-8b", 79)                                   # 158 of 320 with a trace: below one half
    write("qwen3-14b", 80, retry_ok=True)                   # 162 of 322
    res = waveb.ts_dry_rule(tmp_path)
    a, b = res["qwen3-8b"], res["qwen3-14b"]
    assert a["trace_share"] == pytest.approx(158 / 320) and a["ts_testable"] is False
    assert a["thinking_on_calls"] == 322 and a["cap_hits"] == 2           # two keys only timed out
    assert b["trace_share"] == pytest.approx(162 / 322) and b["cap_hits"] == 0 and b["ts_testable"] is True
    assert waveb.TS_MIN_TRACE_SHARE == 0.5 and "trace share" in a["rule"]


def test_sampler_check_takes_the_server_lock(env, tmp_path):
    Path(str(env["tmp"] / "server") + ".lock").write_text("1")
    with pytest.raises(RuntimeError, match="lock"):
        waveb.sampler_check("gemma4-e4b", n=2, out_dir=tmp_path, call=lambda p, o: {"raw": "x"})


def test_sampler_check_logic(env, tmp_path):
    def good(prompt, opts):
        return {"raw": "same" if opts["top_k"] == 1 else f"text {opts['seed'] % 7}"}
    res = waveb.sampler_check("gemma4-e4b", n=20, out_dir=tmp_path, call=good)
    assert res["passed"] and res["distinct_top_k_1"] == 1 and res["distinct_top_k_open"] > 1
    res = waveb.sampler_check("gemma4-e4b", n=20, out_dir=tmp_path, call=lambda p, o: {"raw": "x"})
    assert not res["passed"]                                  # the open sampler did not vary


def test_reasoning_model_is_never_run_with_thinking_off():
    with pytest.raises(ValueError):
        waveb.resolve_think(waveb.WAVEB_KAGGLE["gpt-oss-20b"], False)


# ---- HTTP bodies actually sent (CR minor) ------------------------------------

class _Resp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_ollama_http_body(monkeypatch):
    sent = {}

    def urlopen(req, timeout=None):
        sent["url"], sent["body"], sent["timeout"] = req.full_url, json.loads(req.data), timeout
        return _Resp(json.dumps({"model": "m", "message": {"content": "B", "thinking": ""},
                                 "done_reason": "stop", "prompt_eval_count": 5, "eval_count": 1}).encode())
    monkeypatch.setattr(waveb.urllib.request, "urlopen", urlopen)
    opts = waveb.sampler(0.0, 20261218, False)
    res = waveb.ollama_call("gemma4:e4b", "PROMPT", opts, False, timeout=120)
    b = sent["body"]
    assert sent["url"].endswith("/api/chat") and sent["timeout"] == 120
    assert b["options"] == opts and b["think"] is False and b["stream"] is False
    assert b["messages"][0] == {"role": "system", "content": waveb._SYSTEM_PROMPT}
    assert b["messages"][1] == {"role": "user", "content": "PROMPT"}
    assert res["raw"] == "B" and res["thinking_honoured"] is True and res["attempts"] == 1


# ---- sensitivity parser (answer-line) ---------------------------------------

REAL_FAILURE = ("**Answer: B**\n\n**Reasoning:** Passage A discusses the symptoms, "
                "while Passage B reports the trial in detail.")


def test_answer_line_rescues_the_real_failure_shape():
    from src.structural_variants import parse_variant_output
    assert parse_variant_output("relevance", REAL_FAILURE, "plain") == "UNCLEAR"
    assert waveb.parse_answer_line("relevance", REAL_FAILURE) == "B"


@pytest.mark.parametrize("task,raw,want", [
    ("relevance", "B", "B"), ("relevance", "**B**", "B"), ("relevance", "Answer: A\nBecause B is off", "A"),
    ("relevance", "Final answer - B", "B"), ("relevance", "Verdict: **B**.", "B"),
    ("factuality", "No.\nIt is wrong", "NO"), ("factuality", "Answer: yes", "YES"),
    ("coherence", "Answer: 4\nI rate 4 out of 5", "4"),
    ("relevance", "Answerable: B", "B"),                       # not the prefix: primary parser decides
    ("relevance", "Passage A is relevant but B is not", "UNCLEAR"),
    ("relevance", "Answer: Both", "UNCLEAR"), ("relevance", "", "UNCLEAR"), ("relevance", None, "UNCLEAR"),
    # round-1 code review: a line that names two labels or a scale is not resolved
    ("relevance", "Answer: A/B", "UNCLEAR"), ("relevance", "Answer: A or B", "UNCLEAR"),
    ("relevance", "Answer: A and B are equally relevant", "UNCLEAR"),
    ("coherence", "Answer: 1-5", "UNCLEAR"), ("coherence", "Answer: 4.5", "UNCLEAR"),
    ("factuality", "Answer: Yes and no", "UNCLEAR"),
    ("preference", "Answer: B (response B is more complete)", "B"),
])
def test_answer_line_cases(task, raw, want):
    assert waveb.parse_answer_line(task, raw) == want


def test_answer_line_equals_primary_when_primary_is_clean():
    from src.structural_variants import parse_variant_output
    for task, raw in [("relevance", "A"), ("factuality", "YES"), ("coherence", "3"),
                      ("preference", "B.")]:
        assert waveb.parse_answer_line(task, raw) == parse_variant_output(task, raw, "plain")


def test_bare_first_line_is_case_insensitive_for_every_label_set():
    """Code review minor: "b" on the first line is B; the article guard stays in the prefix branch."""
    assert waveb.parse_answer_line("relevance", "b\nA is better") == "B"
    assert waveb.parse_answer_line("factuality", "yes") == "YES"
    assert waveb.parse_answer_line("relevance", "Answer: a passage about B") == "B"


def test_both_parsed_labels_are_logged(env, monkeypatch):
    monkeypatch.setattr(waveb, "ollama_call",
                        lambda *a, **k: dict(_fake_call(*a, **k), raw=REAL_FAILURE))
    p = Path(waveb.run_local("gemma4-e4b", "S120", items_per_task=1)["path"])
    rec = _rows(p)
    rel = [r for r in rec if r["task"] == "relevance"][0]
    assert rel["parsed_label"] == "UNCLEAR" and rel["parsed_label_answerline"] == "B"


# ---- CLI -------------------------------------------------------------------------

def test_cli_rejects_thinking_flag_for_a_model_without_switch(env, monkeypatch):
    monkeypatch.setattr(waveb, "ollama_call", _fake_call)
    with pytest.raises(ValueError):
        waveb.main(["--judge", "phi4-mini", "--design", "DRY", "--think", "on", "--yes"])
    assert waveb.main(["--judge", "phi4-mini", "--design", "DRY", "--plan-only"]) == 0


# ---- Kaggle notebook (static checks; it is never executed here) ----------------

@pytest.mark.skipif(not NOTEBOOK.exists(), reason="notebook not present")
def test_notebook_pins_hashes_and_resumes_cumulatively():
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    src = "\n".join("".join(c["source"]) for c in nb["cells"])
    assert "EXPECTED_HASHES_JSON_SHA256" in src and "EXPECTED_COMMIT" in src
    assert "hashlib.sha256(open(" in src                       # sha of the uploaded hashes.json
    assert "waveb.assert_frozen()" in src                       # every pinned hash recomputed
    assert "TODO-SMOKE" not in src and "vllm" not in src.lower()
    assert "apt-get install -y -qq zstd" in src and "waveb.OLLAMA_VERSION" in src
    assert "prior_dirs" in src and "/kaggle/input/" in src
    assert "NOTEBOOK_T0" in src and re.search(r"SESSION_HOURS\s*=\s*9\.5", src)
    assert "waveb.run_local(" in src
    # round 2: version poll, cumulative merge of every prior row, chunked thinking study,
    # sampler check and parser audit in DRY sessions, manifest in finally, one client per server
    assert '"/api/version"' in src and "assert v == waveb.OLLAMA_VERSION" in src
    assert "waveb.merge_all_prior(" in src and "block_range=(start, start + chunk)" in src
    assert "waveb.sampler_check(" in src and "parser_audit.audit_wave_b(" in src
    assert "finally:" in src and "OLLAMA_NUM_PARALLEL=\"1\"" in src and "CUDA_VISIBLE_DEVICES" in src
    assert "time.sleep(10)" not in src
    # round 3: K3a / K3b parts, prior-output assertion, sampler check once per judge, DRY
    # rule and projection in the manifest, planned calls that honour the split, DRY tag hash
    assert "TS_PART" in src and "waveb.TS_SPLIT" in src and "ts_blocks" not in src
    assert "EXPECT_PRIOR" in src and 'assert prior or not EXPECT_PRIOR' in src
    assert '"sampler_summary"' in src and "waveb.ts_dry_rule(" in src and "waveb.project_plan(" in src
    assert "throughput_dirs=throughput" in src and "waveb.planned_calls(sp, design)" in src
    assert "waveB-prereg`** (the Tier K DRY run" in src
    # round 4: digest check before any call of a benchmark session (G1), counts only in
    # benchmark manifests (G3), admission per judge (G6), quota note for SESSION_HOURS
    assert "waveb.session_digest_check(" in src and "WITHDRAWN.ndjson" in src
    assert "parser_audit.wave_b_admission(" in src and "if DRY:   # decision G3" in src
    assert "remaining weekly GPU quota less" in src and "--close-run" in src
    assert "revision R6" in src
    for c in nb["cells"]:
        if c["cell_type"] == "code":
            compile("".join(c["source"]), "cell", "exec")


# ---- round 4 (FIXES_R4.md) ------------------------------------------------------

def test_digest_drift_withdraws_the_judge_and_it_never_gates(env, monkeypatch, tmp_path):
    """Decision G1: a served digest other than the pinned one withdraws the judge from
    every remaining step (logged with the observed digest, never re-pinned); the
    withdrawal is carried into later sessions and never blocks the run order."""
    monkeypatch.setattr(waveb, "ollama_call", _fake_call)
    out = env["tmp"] / "s1"
    spec = dict(waveb.judge_spec("qwen3-14b"), admitted=True, digest="f" * 64)
    with pytest.raises(RuntimeError, match="withdrawn from every remaining step"):
        waveb.run_local("qwen3-14b", "S120", 0.0, False, spec=spec, out_dir=out)
    w = waveb.withdrawn_judges([out])["qwen3-14b"]
    assert w["observed_digest"] == "deadbeef" and w["pinned_digest"] == "f" * 64
    assert not list(out.glob("*.jsonl"))                                  # no call issued
    good = dict(spec, digest="deadbeef")                                  # even if the digest came back
    with pytest.raises(RuntimeError, match="withdrawn on digest drift"):
        waveb.run_local("qwen3-14b", "S120", 0.0, False, spec=good, out_dir=env["tmp"] / "s2", prior_dirs=[out])
    s3 = env["tmp"] / "s3"
    waveb.merge_all_prior(s3, [out])
    assert "qwen3-14b" in waveb.withdrawn_judges([s3])
    assert waveb.session_digest_check("qwen3-14b", good, "deadbeef", s3) is False
    assert waveb.session_digest_check("qwen3-8b", dict(good, tag="qwen3:8b"), "deadbeef", s3) is True
    assert waveb.session_digest_check("qwen3-8b", dict(good, tag="qwen3:8b"), "0" * 64, s3) is False
    assert "qwen3-8b" in waveb.withdrawn_judges([s3])


def test_a_withdrawn_judge_never_blocks_the_run_order(tmp_path):
    judges = _gate_judges()
    raw = tmp_path / "gate"
    raw.mkdir()
    _k1_k2_done(raw, judges)
    _write_keys(raw, "qwen3-8b", judges["qwen3-8b"], "REL500", (0, waveb.TS_SPLIT))     # 14B K3a not done
    with pytest.raises(RuntimeError, match="K4 waits"):
        waveb.assert_order("K", "qwen4-35b-a3b", "T0", [raw], judges)
    waveb.record_withdrawal(raw, "qwen3-14b", judges["qwen3-14b"], "0" * 64)
    waveb.assert_order("K", "qwen4-35b-a3b", "T0", [raw], judges)                       # proceeds without it
    assert not any(n == "qwen3-14b" for _, _, n, _, _ in
                   waveb.step_cells("K", judges, withdrawn=waveb.withdrawn_judges([raw])))
    proj = waveb.project_plan("K", [raw], judges)
    assert not any(c["judge"] == "qwen3-14b" for st in proj["steps"].values() for c in st["cells"])


def test_a_closed_run_issues_no_call_and_needs_registered_reasons(env, monkeypatch):
    """Decision G3: only the owner or a registered mechanical trigger stops the run."""
    monkeypatch.setattr(waveb, "ollama_call", _fake_call)
    with pytest.raises(ValueError):
        waveb.close_run(env["raw"], {"K": "looked at the data", "L": "owner"})
    with pytest.raises(ValueError):
        waveb.close_run(env["raw"], {"K": "owner"})
    rec = waveb.close_run(env["raw"], {"K": "owner", "L": "owner"}, "test")     # round 5: reasons checked
    assert rec["stop_reasons"]["K"] == "owner" and waveb.run_closed([env["raw"]])
    with pytest.raises(RuntimeError, match="already closed"):
        waveb.close_run(env["raw"], {"K": "owner", "L": "owner"})
    with pytest.raises(RuntimeError, match="run is closed"):
        waveb.run_local("gemma4-e4b", "X60")
    waveb.run_local("gemma4-e4b", "DRY")                                  # dry runs are not benchmark calls
    assert set(waveb.STOP_REASONS) == {"stop_instant", "quota_exhausted", "every_step_complete", "owner"}


def test_power_json_and_the_wave_a_logs_are_pinned(tmp_path, monkeypatch):
    """Round 4, G8: every file the analysis reads is in hashes.json; the Wave A logs are
    skipped by the runner's check where they are not uploaded (Kaggle) and required by
    the analysis entry point."""
    h = json.loads(waveb.HASHES_PATH.read_text(encoding="utf-8"))
    assert h["power"] == waveb._sha_text(waveb.POWER_PATH)
    if waveb.WAVE_A_RAW.exists():
        assert h["waveA_raw"] == waveb.dir_sha256(waveb.WAVE_A_RAW)
    monkeypatch.setattr(waveb, "WAVE_A_RAW", tmp_path / "absent")
    waveb.assert_frozen()                                                 # Kaggle upload: skipped
    with pytest.raises(RuntimeError, match="waveA_raw"):
        waveb.assert_frozen(require_analysis_inputs=True)
    p = tmp_path / "power.json"
    p.write_text(waveb.POWER_PATH.read_text(encoding="utf-8").replace("0.", "0.0", 1), encoding="utf-8")
    monkeypatch.setattr(waveb, "POWER_PATH", p)
    with pytest.raises(RuntimeError, match="power"):
        waveb.assert_frozen()


def test_only_the_registered_effort_maps_to_the_reasoning_arm():
    """Code review round 4: an unregistered effort is not an analysable cell."""
    assert waveb.classify_cell("S120", "T0__thinkmedium__syswa") == "RSN"
    assert waveb.classify_cell("S120", "T0__thinkhigh__syswa") is None
    assert waveb.classify_cell("S120", "T0__thinklow__syswa") is None
    assert waveb.judge_spec("gpt-oss-20b")["reasoning_effort"] == waveb.REASONING_EFFORT


def test_chat_template_text_is_not_logged_per_row():
    meta = {"server_version": "0.40.22", "chat_template": "{{ .System }} long", "chat_template_sha256": "t"}
    c = dict(task="factuality", design="S120", item_id="i", row_id="r", order=None, arm="a", template="T1",
             repeat_index=0, prompt="P")
    rec = waveb.build_record(key="k", judge="j", provider="ollama", model_requested="m", digest="d", quant="q",
                             c=c, design="S120", res=dict(waveb.EMPTY_RES), err="x", think_req=False,
                             temperature=0.0, seed=1, opts=waveb.sampler(0.0, 1, False), commit="c", meta=meta)
    assert "chat_template" not in rec and rec["chat_template_sha256"] == "t"


# ---- round 5 (FIXES_R5.md) ------------------------------------------------------

def test_sampler_check_tolerates_at_most_two_differing_greedy_outputs(env, tmp_path):
    """Round 5, H3: at most 2 of 50 greedy outputs may differ from the modal one; the rate
    is reported; 3 fail admission."""
    v = waveb.sampler_verdict(["s"] * 48 + ["t", "u"], ["a", "b"], True)
    assert v["passed"] and v["greedy_differing_from_modal"] == 2 and v["greedy_differing_rate"] == 0.04
    assert not waveb.sampler_verdict(["s"] * 47 + ["t", "u", "w"], ["a", "b"], True)["passed"]
    assert not waveb.sampler_verdict(["s"] * 50, ["a"] * 50, True)["passed"]          # open sampler fixed
    assert not waveb.sampler_verdict(["s"] * 50, ["a", "b"], False)["passed"]         # seed not honoured
    assert waveb.SAMPLER_N == 50 and waveb.SAMPLER_GREEDY_MAX_DIFFERING == 2
    n = {"g": 0}

    def tie(prompt, opts):
        if opts["top_k"] == 1:
            n["g"] += 1
            return {"raw": "tie" if n["g"] in (7, 31) else "same"}
        return {"raw": f"text {opts['seed'] % 7}"}
    res = waveb.sampler_check("gemma4-e4b", out_dir=tmp_path, call=tie)
    assert res["passed"] and res["distinct_top_k_1"] == 2 and res["greedy_differing_from_modal"] == 2


def test_a_tag_missing_from_the_server_is_not_digest_drift(tmp_path):
    """Round 5, m6: a served digest of None raises and withdraws nothing."""
    spec = dict(waveb.judge_spec("qwen3-14b"), admitted=True, digest="f" * 64)
    with pytest.raises(RuntimeError, match="not digest drift"):
        waveb.session_digest_check("qwen3-14b", spec, None, tmp_path)
    assert waveb.withdrawn_judges([tmp_path]) == {}


def test_a_judge_that_fails_to_serve_in_three_sessions_is_withdrawn(env, monkeypatch):
    """Round 5, H4; round 6, K1: a failed health probe after 3 failed keys is a server
    failure; three distinct sessions with no success in between withdraw the judge like
    digest drift, and it never gates the run order."""
    def dead(*a, **k):
        raise OSError("server gone")
    monkeypatch.setattr(waveb, "ollama_call", dead)
    monkeypatch.setattr(waveb, "SERVE_FAIL_MIN_GAP_S", 0)      # the hour between sessions is tested below
    out = env["raw"]
    for sid in ("s1", "s2"):
        with pytest.raises(waveb.ServerFailure, match="health probe failed"):
            waveb.run_local("qwen3-14b", "S120", 0.0, False, out_dir=out, session_id=sid)
    assert waveb.withdrawn_judges([out]) == {}
    assert all(r["probe_failed"] for r in waveb._read_ndjson([out], waveb.SERVE_FAILURES_FILE))
    with pytest.raises(waveb.ServerFailure):                        # same session again: still 2 sessions
        waveb.run_local("qwen3-14b", "S120", 0.0, False, out_dir=out, session_id="s2")
    assert waveb.withdrawn_judges([out]) == {}
    with pytest.raises(RuntimeError, match="withdrawn from every remaining step"):
        waveb.run_local("qwen3-14b", "S120", 0.0, False, out_dir=out, session_id="s3")
    w = waveb.withdrawn_judges([out])["qwen3-14b"]
    assert w["reason"] == "server failure" and w["sessions"] == ["s1", "s2", "s3"]
    with pytest.raises(RuntimeError, match="server failure"):
        waveb.run_local("qwen3-14b", "S120", 0.0, False, out_dir=out, session_id="s4")
    assert "qwen3-14b" not in {n for _, _, n, _, _ in waveb.step_cells("K", withdrawn=waveb.withdrawn_judges([out]))}


def test_a_success_between_server_failures_resets_the_count(env, monkeypatch):
    calls = {"n": 0}

    def flaky(*a, **k):
        calls["n"] += 1
        if calls["ok"]:
            return _fake_call(*a, **k)
        raise OSError("server gone")
    monkeypatch.setattr(waveb, "ollama_call", flaky)
    monkeypatch.setattr(waveb, "SERVE_FAIL_MIN_GAP_S", 0)
    out = env["raw"]
    calls["ok"] = False
    with pytest.raises(RuntimeError):
        waveb.run_local("qwen3-14b", "S120", 0.0, False, out_dir=out, session_id="s1")
    calls["ok"] = True
    monkeypatch.setattr(waveb, "STOP_EPOCH", time.time() + 10 * 86400)
    waveb.run_local("qwen3-14b", "S120", 0.0, False, out_dir=out, session_id="s2", deadline=time.time() + 0.5)
    calls["ok"] = False
    for sid in ("s3", "s4"):
        with pytest.raises(RuntimeError):
            waveb.run_local("qwen3-14b", "S120", 0.0, False, out_dir=out, session_id=sid)
    assert waveb.withdrawn_judges([out]) == {}                          # s1 is older than a success


def test_gpu_hour_meter_counts_dry_sessions_and_stops_at_the_budget(tmp_path, monkeypatch):
    """Round 5, H1: usage = sum of session wall times from the notebook's start and stop
    records, DRY included; a killed session counts its planned hours; the runner refuses
    a Tier K benchmark call without a budget, without a DRY session, or at the budget."""
    d1, d2 = tmp_path / "dry", tmp_path / "run"
    t = 1_766_000_000.0
    s = waveb.open_session(d1, "K", "DRY", 9.5, t0=t)
    waveb.close_session(d1, s, t + 2 * 3600)
    s2 = waveb.open_session(d2, "K", "RUN", 9.5, t0=t + 3 * 3600)              # killed: last heartbeat, 3 h
    waveb.heartbeat(d2, s2, t + 5 * 3600)
    waveb.heartbeat(d2, s2, t + 6 * 3600)
    s3 = waveb.open_session(d2, "K", "RUN", 9.5, t0=t + 7 * 3600)              # the current session
    m = waveb.gpu_hours_used([d1, d2], exclude=[s3])
    assert m["hours_used"] == pytest.approx(5.0) and m["n_dry_sessions"] == 1
    monkeypatch.setitem(waveb.ROSTER, "tier_k_gpu_hours", None)
    with pytest.raises(RuntimeError, match="tier_k_gpu_hours is not set"):
        waveb.assert_quota([d1, d2], s3)
    monkeypatch.setitem(waveb.ROSTER, "tier_k_gpu_hours", 30)
    with pytest.raises(RuntimeError, match="no DRY session"):
        waveb.assert_quota([d2], s3)
    assert waveb.assert_quota([d1, d2], s3)["remaining_hours"] == pytest.approx(25.0)
    monkeypatch.setitem(waveb.ROSTER, "tier_k_gpu_hours", 5)
    with pytest.raises(RuntimeError, match="used up"):
        waveb.assert_quota([d1, d2], s3)
    d3 = tmp_path / "next"
    waveb.merge_all_prior(d3, [d2])
    waveb.merge_sessions(d3, [d1])
    assert waveb.gpu_hours_used([d3], exclude=[s3])["hours_used"] == pytest.approx(5.0)


def test_benchmark_calls_need_the_public_prereg_tag(monkeypatch):
    """Round 5, H5: no benchmark call unless the commit carries the tier's tag in the
    public repository; without git, the uploaded hashes.json must equal the public one."""
    monkeypatch.setattr(waveb, "public_tag_commit", lambda tag: {"waveB-prereg": "a" * 40}.get(tag))
    monkeypatch.setattr(waveb, "public_file_sha", lambda commit, rel: waveb._sha_text(waveb.HASHES_PATH))
    assert waveb.assert_prereg_tag("L", "a" * 40) == "waveB-prereg"
    with pytest.raises(RuntimeError, match="does not carry waveB-prereg-K"):
        waveb.assert_prereg_tag("K", "a" * 40)
    with pytest.raises(RuntimeError, match="public"):
        waveb.assert_prereg_tag("L", "b" * 40)
    assert waveb.assert_prereg_tag("L", "a" * 40, has_git=False) == "waveB-prereg"
    monkeypatch.setattr(waveb, "public_file_sha", lambda commit, rel: "0" * 64)
    with pytest.raises(RuntimeError, match="hashes.json"):
        waveb.assert_prereg_tag("L", "a" * 40, has_git=False)
    monkeypatch.setattr(waveb, "public_tag_commit", lambda tag: {"waveB-prereg-K": "a" * 40}.get(tag))
    assert waveb.assert_prereg_tag("L", "a" * 40) == "waveB-prereg-K"     # Tier L may run at the later tag


def test_runner_refuses_a_benchmark_call_without_the_public_tag(env, monkeypatch):
    monkeypatch.setattr(waveb, "ollama_call", _fake_call)
    monkeypatch.setattr(waveb, "public_tag_commit", lambda tag: None)
    monkeypatch.setattr(waveb, "assert_prereg_tag", TRUE_ASSERT_PREREG_TAG)
    with pytest.raises(RuntimeError, match="no benchmark call precedes the public tag"):
        waveb.run_local("gemma4-e4b", "S120")
    assert not list(env["raw"].glob("*.jsonl"))
    waveb.run_local("gemma4-e4b", "DRY")                                  # dry runs are not benchmark calls


TRUE_ASSERT_PREREG_TAG = waveb.assert_prereg_tag
TRUE_ASSERT_QUOTA = waveb.assert_quota
TRUE_ASSERT_ORDER = waveb.assert_order


def test_runner_reads_the_meter_for_tier_k(env, monkeypatch):
    monkeypatch.setattr(waveb, "ollama_call", _fake_call)
    monkeypatch.setattr(waveb, "assert_quota", TRUE_ASSERT_QUOTA)
    monkeypatch.setitem(waveb.ROSTER, "tier_k_gpu_hours", 1)
    dry = env["tmp"] / "dryout"
    s = waveb.open_session(dry, "K", "DRY", 2.0, t0=time.time() - 7200)
    waveb.close_session(dry, s)
    with pytest.raises(RuntimeError, match="used up"):
        waveb.run_local("qwen3-14b", "S120", 0.0, False, throughput_dirs=[dry])
    waveb.run_local("gemma4-e4b", "S120", deadline=time.time() + 0.2)    # Tier L has no meter


def test_close_run_checks_each_reason_against_the_logs(env, monkeypatch):
    """Round 5, m5 and H1."""
    raw = env["raw"]
    raw.mkdir(parents=True, exist_ok=True)
    with pytest.raises(ValueError, match="Tier K reason"):
        waveb.close_run(raw, {"K": "owner", "L": "quota_exhausted"})
    monkeypatch.setitem(waveb.ROSTER, "tier_k_gpu_hours", 30)
    with pytest.raises(ValueError, match="meter reads"):
        waveb.close_run(raw, {"K": "quota_exhausted", "L": "owner"})
    with pytest.raises(ValueError, match="stops at K1"):
        waveb.close_run(raw, {"K": "every_step_complete", "L": "owner"})
    spec = waveb.judge_spec("qwen3-8b")
    c = waveb.cells_for(spec, "T0")[0]
    x = next(iter(waveb.planned_calls(spec, "S120")))
    (raw / waveb.out_path("qwen3-8b", "S120", c["condition"], Path(".")).name).write_text(json.dumps(
        {"judge": "qwen3-8b", "design": "S120", "condition": c["condition"], "dry_run": False, "error": None,
         "call_key": waveb.call_key(x, c["condition"]), "ts": "2026-12-20T00:00:00+00:00"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="step boundary"):
        waveb.close_run(raw, {"K": "owner", "L": "owner"})
    s = waveb.open_session(raw, "K", "DRY", 1.0, t0=time.time() - 31 * 3600)
    waveb.close_session(raw, s)
    rec = waveb.close_run(raw, {"K": "quota_exhausted", "L": "owner"})
    assert rec["checks"]["K"]["meter"]["hours_used"] >= 30


def test_import_output_copies_rows_withdrawals_sessions_and_failures(env, tmp_path):
    kag = tmp_path / "kaggle_out"
    kag.mkdir()
    (kag / "qwen3-8b__S120__T0__thinkoff__syswa.jsonl").write_text(json.dumps(
        {"judge": "qwen3-8b", "call_key": "k", "dry_run": False, "design": "S120", "ts": "t"}) + "\n",
        encoding="utf-8")
    waveb.record_withdrawal(kag, "qwen3-14b", waveb.judge_spec("qwen3-14b"), "0" * 64)
    s = waveb.open_session(kag, "K", "RUN", 1.0)
    waveb.record_serve_failure(kag, "llama3.1-8b", waveb.judge_spec("llama3.1-8b"), s, 0)
    res = waveb.import_output(env["raw"], [kag])
    assert res["rows"] == 1 and res["withdrawn"] == ["qwen3-14b"]
    assert waveb.gpu_hours_used([env["raw"]])["sessions"]
    assert (env["raw"] / waveb.SERVE_FAILURES_FILE).exists()
    assert waveb.import_output(env["raw"], [kag])["rows"] == 0             # idempotent


def test_reissue_plan_lists_error_only_cells_per_step_range(tmp_path):
    """Round 5, m9: K3a error rows are re-issued before K3b, per step range."""
    spec = dict(waveb.judge_spec("qwen3-8b"), admitted=True)
    c = waveb.cells_for(spec, "TS")[0]
    k3a = [waveb.call_key(x, c["condition"]) for x in waveb.planned_calls(spec, "REL500", (0, waveb.TS_SPLIT))]
    p = waveb.out_path("qwen3-8b", "REL500", c["condition"], tmp_path)
    p.write_text(json.dumps({"call_key": k3a[0], "error": "x"}) + "\n"
                 + json.dumps({"call_key": k3a[1], "error": "x"}) + "\n"
                 + json.dumps({"call_key": k3a[1], "error": None}) + "\n", encoding="utf-8")
    plan = waveb.reissue_plan("qwen3-8b", spec, [tmp_path])
    assert len(plan) == 1 and plan[0]["block_range"] == (0, waveb.TS_SPLIT) and plan[0]["n_error_only"] == 1
    assert plan[0]["condition"] == c["condition"] and plan[0]["design"] == "REL500"


def test_second_family_thinking_judge_is_switched_on_as_the_last_tier_l_step(env, monkeypatch):
    """U7, round 6 (K5): gemma4-e4b's thinking study is switched on (the owner's yes). It is
    Tier L step L4, after L3: 4 x 2,000 benchmark calls plus 4 x 160 DRYTS calls; it gates
    no earlier Tier L step and no Tier K step; switched off, it would plan nothing."""
    spec = waveb.judge_spec("gemma4-e4b")
    assert "TS" in spec["arms"] and spec["ts_enabled"] is True and waveb.ts_testable(spec)
    assert waveb.TS_SECOND_FAMILY == ("gemma4-e4b",) and "gemma4-e4b" not in waveb.TS_JUDGES
    l_steps = [n for n, _, _ in waveb.RUN_ORDER["L"]]
    assert l_steps[-1] == "L4" and sum(1 for n, _, a in waveb.RUN_ORDER["L"] if "TS" in a) == 1
    judges = waveb.all_judges()
    l4 = [(c, br) for _, s_, n, c, br in waveb.step_cells("L", judges) if n == "gemma4-e4b" and s_ == "L4"]
    assert len(l4) == 4 and all(br is None for _, br in l4)
    assert sum(len(list(waveb.planned_calls(spec, "REL500"))) for _ in l4) == 8000
    assert waveb.plan("DRYTS")["calls_per_judge"] * 4 == 640
    assert not any(n == "gemma4-e4b" for _, _, n, _, _ in waveb.step_cells("K", judges))
    # the order gate: L1 to L3 never wait for L4; L4 waits for L3 of every admitted Tier L judge
    monkeypatch.setattr(waveb, "assert_order", TRUE_ASSERT_ORDER)
    waveb.assert_order("L", "gemma4-e4b", "T0", [env["raw"]])          # L1 waits for nothing
    with pytest.raises(RuntimeError, match="step L4 waits"):
        waveb.assert_order("L", "gemma4-e4b", "TS", [env["raw"]])
    # switched off (the roster line false) it plans and gates nothing, and every TS call is refused
    off = dict(spec, ts_enabled=False)
    assert not waveb.ts_testable(off)
    assert not any(c["arm"] == "TS" for _, _, n, c, _ in waveb.step_cells("L", dict(judges, **{"gemma4-e4b": off}))
                   if n == "gemma4-e4b")
    monkeypatch.setattr(waveb, "ollama_call", _fake_call)
    with pytest.raises((RuntimeError, ValueError), match="switched off"):
        waveb.run_local("gemma4-e4b", "DRYTS", 0.0, True, sys_prompt="none", spec=off)
    assert not list(env["dry"].glob("gemma4-e4b__DRYTS*"))


def test_the_dry_rule_covers_the_switched_on_second_family_judge(tmp_path, capsys):
    """Round 6 code review: ts_dry_rule's default judges include gemma4-e4b once switched
    on, and a CLI prints it (Tier L DRYTS runs on the laptop, not in the notebook)."""
    assert waveb.ts_rule_judges() == ("qwen3-8b", "qwen3-14b", "gemma4-e4b")
    for s_ in ("wa", "none"):
        (tmp_path / f"gemma4-e4b__DRYTS__T0__thinkon__sys{s_}.jsonl").write_text("".join(
            json.dumps({"call_key": f"{s_}{i}", "error": None, "truncated": i < 4, "trace_produced": True}) + "\n"
            for i in range(160)), encoding="utf-8")
    res = waveb.ts_dry_rule(tmp_path)
    assert set(res) == {"qwen3-8b", "qwen3-14b", "gemma4-e4b"}
    assert res["gemma4-e4b"]["cap_hits"] == 8 and res["gemma4-e4b"]["ts_testable"] is True
    assert waveb.main(["--ts-dry-rule", str(tmp_path)]) == 0
    assert '"gemma4-e4b"' in capsys.readouterr().out


def test_transitively_imported_modules_are_pinned():
    assert {"src/data_sources.py", "src/models.py"} <= set(waveb.CODE_FILES)
    h = json.loads(waveb.HASHES_PATH.read_text(encoding="utf-8"))
    assert {"src/data_sources.py", "src/models.py"} <= set(h["code"])


def test_prompt_token_check_compares_a_repeat_with_its_first_call(tmp_path):
    base = dict(judge="j", condition="T0__thinkoff__syswa", item_id="i", row_id="r", order=None, arm="a",
                template="T1", error=None)
    rows = [dict(base, call_key="k0", repeat_index=0, input_tokens=100),
            dict(base, call_key="k1", repeat_index=1, input_tokens=100),
            dict(base, call_key="k2", repeat_index=0, input_tokens=90, arm="b"),
            dict(base, call_key="k3", repeat_index=1, input_tokens=12, arm="b")]
    (tmp_path / "j__DRY__T0__thinkoff__syswa.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows),
                                                                encoding="utf-8")
    assert waveb.prompt_token_check(tmp_path) == {"j": {"repeat_pairs": 2, "input_tokens_differ": 1}}


def test_superseded_dry_rows_are_archived_outside_the_default_dry_directory():
    """Code review round 5: the 16 Dec rows lack the R2 schema; admission must not read them."""
    from analysis import parser_audit as PA
    d = waveb.RESULTS_DIR / "dryrun"
    if d.exists():
        assert not [p for p in d.glob("*.jsonl")
                    if any("condition" not in r for r in waveb._load_jsonl(p) if "call_key" in r)]
        PA.wave_b_admission(d)                                           # does not raise


def test_notebook_logs_sessions_reissues_and_refuses_a_closed_run():
    if not NOTEBOOK.exists():
        pytest.skip("notebook not present")
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    src = "\n".join("".join(c["source"]) for c in nb["cells"])
    assert "waveb.open_session(" in src and "waveb.close_session(" in src and "waveb.assert_quota(" in src
    assert "waveb.merge_sessions(" in src and "session_id=SESSION_ID" in src
    assert "waveb.reissue_plan(" in src and "waveb.record_serve_failure(" in src
    assert "waveb.run_closed(" in src and "waveb.prompt_token_check(" in src and "--import-output" in src
    assert "revision R6" in src and "unpinned driver" in src
    # round 6: interleaved re-issue that cannot abort the job, heartbeats, deadline from NOTEBOOK_T0
    assert "waveb.reissue_pass(" in src and "waveb.heartbeat(" in src and "waveb.health_probe(" in src
    assert "waveb.session_deadline(NOTEBOOK_T0, SESSION_HOURS, QUOTA[\"remaining_hours\"])" in src
    assert "time.time() + QUOTA" not in src and "probe=hp" in src
    # round 7: re-issued keys are excluded from the job; a thin RUN session is refused first
    assert "issued_keys=REISSUED[judge]" in src and "exclude_keys=REISSUED[judge]" in src
    assert "waveb.session_refusal(" in src
    assert src.index("waveb.session_refusal(") < src.index("waveb.open_session(")


# ---- round 6 (FIXES_R6.md) ------------------------------------------------------

def _timeout_exc():
    err = TimeoutError("timed out")
    err.waveb_attempt_timeouts = [True] * 4
    return err


def test_deterministic_timeouts_on_two_keys_never_withdraw_a_healthy_judge(env, monkeypatch):
    """Round 6, K1 (code review R6, M1): two keys that time out on every attempt at
    temperature 0, back to back, in the session's own job and in the re-issue pass of
    five later sessions: error rows, reported missing, no server failure, no withdrawal.
    Round 7: each session's re-issue pass issues each key once and the job does not."""
    spec = waveb.judge_spec("qwen3-8b")
    cond = waveb.cells_for(spec, "T0")[0]["condition"]
    keys = [waveb.call_key(c, cond) for c in waveb.iter_calls("S120")]
    bad = set(keys[5:7])                                         # consecutive in the issue order
    probes = {"n": 0}

    seed_of = {k: 1000 + i for i, k in enumerate(keys)}               # test hook: the seed names the key
    bad_seeds = {seed_of[k] for k in bad}

    def call(tag, prompt, options, think, timeout=120, system=None, url=None):
        if prompt == waveb.HEALTH_PROBE_PROMPT:
            probes["n"] += 1
            return _fake_call(tag, prompt, options, think)
        if options["seed"] in bad_seeds:                                 # the same two keys, every time
            raise _timeout_exc()
        return _fake_call(tag, prompt, options, think)
    monkeypatch.setattr(waveb, "call_seed", lambda base, key, fresh: seed_of[key])
    monkeypatch.setattr(waveb, "ollama_call", call)
    monkeypatch.setattr(waveb, "SERVE_FAIL_MIN_GAP_S", 0)        # harder: sessions need not be an hour apart
    out = env["raw"]
    r = waveb.run_local("qwen3-8b", "S120", 0.0, False, out_dir=out, session_id="s0",
                        deadline=time.time() + 600)
    assert r["errors"] == 2 and probes["n"] == 0                  # 2 keys < 3: no probe at all
    for sid in ("s1", "s2", "s3", "s4", "s5"):
        plan = waveb.reissue_plan("qwen3-8b", spec, [out])
        assert [c["n_error_only"] for c in plan] == [2]
        issued = set()
        res = waveb.reissue_pass("qwen3-8b", spec, plan, out_dir=out, session_id=sid, backoff_s=0,
                                 issued_keys=issued)
        assert res["issued"] == 2 and res["failed"] == 2 and not res["skipped"] and issued == bad
        main = waveb.run_local("qwen3-8b", "S120", 0.0, False, out_dir=out, session_id=sid, exclude_keys=issued)
        assert main["new"] == 0 and main["errors"] == 0           # round 7: one issue per session; keys still missing
    assert not (out / waveb.SERVE_FAILURES_FILE).exists()
    assert waveb.withdrawn_judges([out]) == {}
    assert not waveb.serve_failure_check("qwen3-8b", spec, out)
    p = waveb.out_path("qwen3-8b", "S120", cond, out)
    assert len(waveb.completed_keys(p)) == 2960 - 2


def test_three_deterministic_timeouts_with_a_healthy_probe_go_on(env, monkeypatch):
    """Round 6, K1: 3 consecutive all-attempt timeouts run the probe; it returns, so the
    run goes on and nothing is logged as a server failure."""
    n = {"k": 0, "probe": 0}

    def call(tag, prompt, options, think, timeout=120, system=None, url=None):
        if prompt == waveb.HEALTH_PROBE_PROMPT:
            n["probe"] += 1
            return _fake_call(tag, prompt, options, think)
        n["k"] += 1
        if 3 <= n["k"] <= 5:
            raise _timeout_exc()
        return _fake_call(tag, prompt, options, think)
    monkeypatch.setattr(waveb, "ollama_call", call)
    r = waveb.run_local("qwen3-14b", "S120", 0.0, False, session_id="s1", deadline=time.time() + 600)
    assert r["errors"] == 3 and r["new"] == 2960 and n["probe"] == 1
    assert not (env["raw"] / waveb.SERVE_FAILURES_FILE).exists()


def test_persistent_timeout_keys_neither_count_nor_reset_the_stall_rule():
    calls = []
    rule = waveb.StallRule(lambda: calls.append(1) or {"ok": False, "error": "down"})
    for k in ("p1", "p2", "p3", "p4"):
        assert rule.failed(k, True, persistent=True) is None
    assert not calls
    assert rule.failed("a", True) is None and rule.failed("b", True) is None
    assert rule.failed("p5", True, persistent=True) is None          # does not reset the count
    halt = rule.failed("c", False)
    assert halt["server_failure"] and calls == [1] and "3 distinct keys" in halt["msg"]
    assert waveb.StallRule(None).failed("x", True) is None             # one key: nothing to decide


def test_reissue_pass_interleaves_keys_with_a_fixed_backoff(monkeypatch):
    plan = [{"condition": "A", "design": "S120", "temperature": 0.0, "think": False, "sys": "wa",
             "block_range": None, "error_keys": ["a1", "a2", "a3"]},
            {"condition": "B", "design": "S120", "temperature": 0.7, "think": False, "sys": "wa",
             "block_range": None, "error_keys": ["b1"]}]
    assert [k for _, k in waveb.reissue_order(plan)] == ["a1", "b1", "a2", "a3"]
    issued, sleeps = [], []

    def fake_run_local(judge, design, temperature, think, **kw):
        issued.append(kw["only_keys"])
        if kw["only_keys"] == ["b1"]:
            raise RuntimeError("run order: refused")                   # logged, the pass goes on
        return {"new": 1, "errors": 0}
    monkeypatch.setattr(waveb, "run_local", fake_run_local)
    monkeypatch.setattr(waveb.time, "sleep", lambda s: sleeps.append(s))
    res = waveb.reissue_pass("qwen3-8b", waveb.judge_spec("qwen3-8b"), plan, backoff_s=30)
    assert issued == [["a1"], ["b1"], ["a2"], ["a3"]] and sleeps == [30, 30, 30]
    assert res["issued"] == 3 and res["skipped"][0]["key"] == "b1"
    assert waveb.REISSUE_BACKOFF_S == 30


def test_withdrawal_needs_a_failed_probe_in_three_sessions_an_hour_apart(tmp_path):
    """Round 6, K1 and code review R6 (laptop): only records with a failed probe count, and
    three sessions within an hour count once."""
    spec = waveb.judge_spec("phi4-mini")

    def rec(sid, hour, probe_failed=True):
        r = {"judge": "phi4-mini", "tier": "L", "session_id": sid, "successes_in_run": 0, "note": "",
             "probe_failed": probe_failed, "ts": f"2026-12-20T{hour:02d}:00:00+00:00"}
        with open(tmp_path / waveb.SERVE_FAILURES_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(r) + "\n")
    rec("x1", 1, False), rec("x2", 3, False), rec("x3", 5, False)       # no failed probe: never counts
    assert not waveb.serve_failure_check("phi4-mini", spec, tmp_path)
    rec("p1", 10), rec("p2", 10), rec("p3", 10)                         # three CLI retries in one hour
    assert not waveb.serve_failure_check("phi4-mini", spec, tmp_path)
    rec("p4", 11)
    assert not waveb.serve_failure_check("phi4-mini", spec, tmp_path)   # 10:00 and 11:00: two
    rec("p5", 12)
    assert waveb.serve_failure_check("phi4-mini", spec, tmp_path)
    assert waveb.withdrawn_judges([tmp_path])["phi4-mini"]["sessions"] == ["p3", "p4", "p5"]
    assert waveb.SERVE_FAIL_MIN_GAP_S == 3600 and waveb.SERVE_FAIL_SESSIONS == 3


def test_a_session_without_a_stop_record_is_charged_to_its_last_heartbeat(tmp_path):
    """Round 6, K2 (code review R6, M2): a failed cell 4 or 5 leaves no stop record; the
    session is charged up to its last heartbeat, never its planned 9.5 h."""
    t = 1_766_000_000.0
    a = waveb.open_session(tmp_path, "K", "RUN", 9.5, t0=t)
    waveb.heartbeat(tmp_path, a, t + 600)                                # install done, then cell 4 failed
    b = waveb.open_session(tmp_path, "K", "RUN", 9.5, t0=t + 3600)       # no heartbeat at all
    c = waveb.open_session(tmp_path, "K", "DRY", 9.5, t0=t + 7200)
    waveb.heartbeat(tmp_path, c, t + 7200 + 1800)
    waveb.close_session(tmp_path, c, t + 7200 + 3600)
    waveb.close_session(tmp_path, c, t + 7200 + 9 * 3600)                # idempotent: the first stop stays
    m = waveb.gpu_hours_used([tmp_path])
    assert m["sessions"][a]["hours"] == pytest.approx(600 / 3600, abs=1e-3)
    assert m["sessions"][b]["hours"] == 0 and "no heartbeat" in m["sessions"][b]["basis"]
    assert m["sessions"][c]["hours"] == pytest.approx(1.0) and m["hours_used"] < 1.2
    d = tmp_path / "next"
    assert waveb.merge_sessions(d, [tmp_path]) == 6                     # heartbeats are carried too
    assert waveb.gpu_hours_used([d])["hours_used"] == pytest.approx(m["hours_used"])
    waveb.heartbeat(tmp_path, None)                                      # laptop: no session, no record
    assert sum(1 for _ in open(tmp_path / waveb.SESSIONS_FILE, encoding="utf-8")) == 6


def test_the_runner_writes_heartbeats_during_a_run(env, monkeypatch):
    monkeypatch.setattr(waveb, "ollama_call", _fake_call)
    monkeypatch.setattr(waveb, "HEARTBEAT_S", 0)
    s = waveb.open_session(env["raw"], "K", "RUN", 9.5)
    waveb.run_local("qwen3-14b", "S120", 0.0, False, session_id=s, deadline=time.time() + 600)
    beats = [r for r in waveb._read_ndjson([env["raw"]], waveb.SESSIONS_FILE) if r["event"] == "heartbeat"]
    assert len(beats) >= 2960


def test_the_session_deadline_keeps_the_meter_within_the_budget(tmp_path, monkeypatch):
    """Round 6, K3 (code review R6, M3): the deadline counts from the session's start
    (NOTEBOOK_T0), not from the line that reads the meter, and keeps room for one call
    and one probe at their worst and the manifest, so stop minus start <= hours left."""
    assert waveb.SESSION_RESERVE_S == 4 * 600 + 3 * 5 + 4 * 180 + 3 * 5 + 600
    monkeypatch.setitem(waveb.ROSTER, "tier_k_gpu_hours", 30)
    t = 1_766_000_000.0
    dry = waveb.open_session(tmp_path, "K", "DRY", 9.5, t0=t)
    waveb.close_session(tmp_path, dry, t + 26.5 * 3600)                  # 26.5 h used: 3.5 h left
    t0 = t + 27 * 3600
    cur = waveb.open_session(tmp_path, "K", "RUN", 9.5, t0=t0)
    q = waveb.assert_quota([tmp_path], cur)
    assert q["remaining_hours"] == pytest.approx(3.5)
    late_read = t0 + 20 * 60                                             # install and pull took 20 min
    d = waveb.session_deadline(t0, 9.5, q["remaining_hours"])
    assert d == pytest.approx(t0 + 3.5 * 3600 - waveb.SESSION_RESERVE_S)
    assert d < late_read + q["remaining_hours"] * 3600                   # the R5 formula overshot
    worst_stop = d + waveb.CALL_WORST_S + waveb.PROBE_WORST_S + waveb.MANIFEST_RESERVE_S
    waveb.close_session(tmp_path, cur, worst_stop)
    assert waveb.gpu_hours_used([tmp_path])["hours_used"] <= 30 + 1e-9
    assert waveb.session_deadline(t0, 9.5) == t0 + 9.5 * 3600            # DRY: no budget term
    assert waveb.session_deadline(t0, 9.5, 0.5) < t0                    # less than the reserve: no call


def test_an_owner_stop_of_tier_l_may_fall_inside_the_exploratory_step(env):
    """Round 6, K5: L4 (U7, exploratory) never holds Tier L open: the owner may stop inside
    it; inside a confirmatory step the owner still stops only at a boundary."""
    raw = env["raw"]
    raw.mkdir(parents=True, exist_ok=True)
    spec = waveb.judge_spec("gemma4-e4b")

    def write(design, cell):
        x = next(iter(waveb.planned_calls(spec, design)))
        (raw / waveb.out_path("gemma4-e4b", design, cell["condition"], Path(".")).name).write_text(json.dumps(
            {"judge": "gemma4-e4b", "design": design, "condition": cell["condition"], "dry_run": False,
             "error": None, "call_key": waveb.call_key(x, cell["condition"]),
             "ts": "2026-12-20T00:00:00+00:00"}) + "\n", encoding="utf-8")
    write("REL500", waveb.cells_for(spec, "TS")[0])
    assert waveb.EXPLORATORY_ONLY_STEPS == {"L": ("L4",)}
    rec = waveb.close_run(raw, {"K": "owner", "L": "owner"})
    assert rec["checks"]["L"]["stop_point"] == "L1"                     # L4 partial, nothing else started
    (raw / waveb.RUN_CLOSED_FILE).unlink()
    write("S120", waveb.cells_for(spec, "T0")[0])
    with pytest.raises(ValueError, match="step boundary.*L1"):
        waveb.close_run(raw, {"K": "owner", "L": "owner"})


# ---- round 7 (FIXES_R7.md) ------------------------------------------------------

def test_a_reissued_key_is_not_issued_again_by_the_job_in_the_same_session(env, monkeypatch):
    """Code review R7, finding 1: with exclude_keys the job skips a key the re-issue pass
    already issued; without it the job issues the key (the R6 behaviour)."""
    spec = waveb.judge_spec("qwen3-8b")
    cond = waveb.cells_for(spec, "T0")[0]["condition"]
    keys = [waveb.call_key(c, cond) for c in waveb.iter_calls("S120")]
    seed_of = {k: 1000 + i for i, k in enumerate(keys)}
    bad_seed = seed_of[keys[5]]
    issues = []

    def call(tag, prompt, options, think, timeout=120, system=None, url=None):
        if prompt != waveb.HEALTH_PROBE_PROMPT and options["seed"] == bad_seed:
            issues.append(1)
            raise _timeout_exc()
        return _fake_call(tag, prompt, options, think)
    monkeypatch.setattr(waveb, "call_seed", lambda base, key, fresh: seed_of[key])
    monkeypatch.setattr(waveb, "ollama_call", call)
    out = env["raw"]
    waveb.run_local("qwen3-8b", "S120", 0.0, False, out_dir=out, session_id="s0", deadline=time.time() + 600)
    assert len(issues) == 1
    plan = waveb.reissue_plan("qwen3-8b", spec, [out])
    issued = set()
    waveb.reissue_pass("qwen3-8b", spec, plan, out_dir=out, session_id="s1", backoff_s=0, issued_keys=issued)
    assert issued == {keys[5]} and len(issues) == 2
    waveb.run_local("qwen3-8b", "S120", 0.0, False, out_dir=out, session_id="s1", exclude_keys=issued)
    assert len(issues) == 2                                      # not issued again this session
    waveb.run_local("qwen3-8b", "S120", 0.0, False, out_dir=out, session_id="s2")
    assert len(issues) == 3                                      # a later session issues it once


def test_a_non_timeout_error_on_a_persistent_key_counts_toward_the_stall_rule():
    rule = waveb.StallRule(lambda: {"ok": False, "error": "refused"})
    assert rule.failed("a", True, persistent=True) is None and rule.keys == []     # timeout: exempt
    assert rule.failed("a", False, persistent=True) is None and rule.keys == ["a"]  # error: counts
    assert rule.failed("b", False, persistent=True) is None
    halt = rule.failed("c", False, persistent=True)
    assert halt and halt["server_failure"]


def test_a_server_that_dies_during_a_reissue_pass_of_persistent_keys_stops_the_pass(env, monkeypatch):
    """Code review R7, finding 2: five keys time out on every attempt (persistent); the
    server then dies. The re-issue pass stops after three keys (failed probe), not at the deadline."""
    spec = waveb.judge_spec("qwen3-8b")
    cond = waveb.cells_for(spec, "T0")[0]["condition"]
    keys = [waveb.call_key(c, cond) for c in waveb.iter_calls("S120")]
    seed_of = {k: 1000 + i for i, k in enumerate(keys)}
    bad_seeds = {seed_of[k] for k in keys[5:10]}
    state = {"dead": False, "calls": 0, "probes": 0}

    def call(tag, prompt, options, think, timeout=120, system=None, url=None):
        if prompt == waveb.HEALTH_PROBE_PROMPT:
            state["probes"] += 1
            if state["dead"]:
                raise ConnectionError("connection refused")
            return _fake_call(tag, prompt, options, think)
        if state["dead"]:
            state["calls"] += 1
            raise ConnectionError("connection refused")
        if options["seed"] in bad_seeds:
            raise _timeout_exc()
        return _fake_call(tag, prompt, options, think)
    monkeypatch.setattr(waveb, "call_seed", lambda base, key, fresh: seed_of[key])
    monkeypatch.setattr(waveb, "ollama_call", call)
    out = env["raw"]
    waveb.run_local("qwen3-8b", "S120", 0.0, False, out_dir=out, session_id="s0", deadline=time.time() + 600)
    state["dead"], state["probes"] = True, 0
    plan = waveb.reissue_plan("qwen3-8b", spec, [out])
    issued = set()
    with pytest.raises(waveb.ServerFailure, match="health probe failed"):
        waveb.reissue_pass("qwen3-8b", spec, plan, out_dir=out, session_id="s1", backoff_s=0,
                           deadline=time.time() + 600, issued_keys=issued)
    assert state["calls"] == waveb.STALL_MIN_KEYS and state["probes"] == 1
    # Code review R8: the key whose call raised ServerFailure is also in issued_keys,
    # so the job does not issue it again in this session.
    assert len(issued) == waveb.STALL_MIN_KEYS and issued <= set(keys[5:10])
    state["calls"] = 0
    waveb.run_local("qwen3-8b", "S120", 0.0, False, out_dir=out, session_id="s1", exclude_keys=issued,
                    deadline=time.time() + 600, only_keys=sorted(issued))
    assert state["calls"] == 0


def test_a_run_session_is_refused_when_the_hours_left_cannot_cover_reserve_plus_setup():
    need = (waveb.SESSION_RESERVE_S + waveb.SESSION_SETUP_S) / 3600
    assert waveb.SESSION_SETUP_S == 1800
    assert waveb.session_refusal(None) is None
    assert waveb.session_refusal(need + 0.01) is None
    msg = waveb.session_refusal(need - 0.01)
    assert msg and "refused" in msg and "nothing metered is recorded" in msg
    assert waveb.session_refusal(0.0) and waveb.session_refusal(-1.0)
