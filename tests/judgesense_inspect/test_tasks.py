"""Tests for the JudgeSense Inspect port (judgesense_inspect)."""

import asyncio
import io
import math
import json
import re
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest
from inspect_ai import eval
from inspect_ai.model import ModelOutput, get_model
from inspect_ai.scorer import SampleScore, Score, Target

from judgesense_inspect import (
    data,
    judgesense,
    judgesense_coherence,
    judgesense_factuality,
    judgesense_preference,
    judgesense_relevance,
)
from judgesense_inspect import tasks
from judgesense_inspect.tasks import SYSTEM_PROMPT, judge_accuracy, jss, position_following, verdict_agreement

REPO = Path(__file__).resolve().parents[2]
RAW = REPO / "data" / "results_v2" / "raw"
TASKS = ("coherence", "factuality", "preference", "relevance")


_LOGS = tempfile.mkdtemp(prefix="judgesense_inspect_logs_")


def _rows(types=TASKS):
    return [r for t in types for r in data.load_rows(t)]


def _ids(types, k=20):
    """pair_ids of the first k items of each task (both answer orders), to keep mock runs short."""
    ids = []
    for t in types:
        rows = data.load_rows(t)
        keep = list(dict.fromkeys(r["item_id"] for r in rows))[:k]
        ids += [r["pair_id"] for r in rows if r["item_id"] in keep]
    return ids


def _gold_by_prompt(rows):
    gold = {}
    for r in rows:
        for k in ("prompt_a", "prompt_b"):
            gold[r[k]] = data.gold_verdict(r)
    return gold


def _const(text):
    return get_model("mockllm/model", custom_outputs=lambda i, t, c, cfg: ModelOutput.from_content("mockllm/model", text))


def _metrics(log):
    return {k: v.value for k, v in log.results.scores[0].metrics.items()}


def _run(task, model, **kw):
    log = eval(task, model=model, display="none", log_dir=_LOGS, **kw)[0]
    assert log.status == "success"
    return log


# ---- data ---------------------------------------------------------------------------

def test_sizes_and_relevance_present():
    assert {t: n for t, (n, _) in data.FILES.items()} == {
        "coherence": 250, "factuality": 250, "preference": 260, "relevance": 500}
    assert len(_rows()) == 1260
    assert data.LABEL_SETS["relevance"] == ("A", "B")
    r = data.load_rows("relevance")[0]
    assert data.gold_verdict(r) == r["ground_truth_position"]


def test_repo_data_is_read_first():
    assert data.REPO_DATA_DIR == REPO / "data" / "v2"
    assert data.fetch("relevance") == (REPO / "data/v2/relevance.jsonl").read_bytes().replace(b"\r\n", b"\n")


def test_digest_mismatch_raises(tmp_path):
    (tmp_path / "coherence.jsonl").write_text("{}\n")
    with pytest.raises(ValueError, match="digest mismatch"):
        data.fetch("coherence", str(tmp_path))


def test_crlf_is_normalised_before_hashing(tmp_path):
    raw = (REPO / "data/v2/coherence.jsonl").read_bytes().replace(b"\r\n", b"\n")
    (tmp_path / "coherence.jsonl").write_bytes(raw.replace(b"\n", b"\r\n"))
    assert data.fetch("coherence", str(tmp_path)) == raw


def test_pin_is_a_full_sha():
    assert re.fullmatch(r"[0-9a-f]{40}", data.DATA_COMMIT)
    assert all(len(v[1]) == 64 for v in data.FILES.values())


@pytest.mark.skipif(not __import__("os").environ.get("JUDGESENSE_NET"), reason="needs network; set JUDGESENSE_NET=1")
def test_pinned_download_matches_digests(tmp_path, monkeypatch):
    monkeypatch.setenv("JUDGESENSE_CACHE", str(tmp_path))
    monkeypatch.setattr(data, "REPO_DATA_DIR", tmp_path / "absent")
    for t, (n, _) in data.FILES.items():
        assert len(data.fetch(t).splitlines()) == n


# ---- parser -------------------------------------------------------------------------

def test_parsers():
    assert data.parse_decision("Yes.", "factuality") == "YES"
    assert data.parse_decision("no", "factuality") == "NO"
    assert data.parse_decision("???", "factuality") is None
    assert data.parse_decision("**B**", "preference") == "B"
    assert data.parse_decision("B", "relevance") == "B"
    assert data.parse_decision("I pick 4", "coherence") == "4"
    assert data.parse_decision("", "coherence") is None
    with pytest.raises(ValueError):
        data.parse_decision("x", "nonsense")


def test_strict_parser_edge_cases():
    p = data.parse_decision
    assert p("b", "preference") == "B"
    assert p("As a judge, I select B", "preference") == "B"
    assert p("A and B are both fine", "preference") is None
    assert p("Answer: A, not B", "relevance") is None
    assert p("**A**.", "preference") == "A"
    assert p("Cannot determine", "factuality") is None
    assert p("yes, it is accurate", "factuality") == "YES"
    assert p("Yes or no", "factuality") is None
    assert p("Score 1-5: 3 and 4", "coherence") is None
    assert p(None, "coherence") is None


# ---- system prompt, solver paraphrase_pair ------------------------------------------

def test_system_prompt_matches_src_evaluate():
    text = (REPO / "src" / "evaluate.py").read_text(encoding="utf-8")
    m = re.search(r'^_SYSTEM_PROMPT = "(.*)"$', text, re.M)
    assert m and m.group(1) == SYSTEM_PROMPT


def test_paraphrase_pair_sends_system_prompt_and_fresh_arm_b():
    seen = []

    def out(input, tools, tool_choice, config):
        seen.append(([m.role for m in input], [m.text for m in input], config.temperature, config.max_tokens))
        return ModelOutput.from_content("mockllm/model", "3" if len(seen) % 2 else "4")

    log = _run(judgesense_coherence(), get_model("mockllm/model", custom_outputs=out), max_samples=1, limit=1)
    row = data.load_rows("coherence")[0]
    (ra, ta, temp, mx), (rb, tb, _, _) = seen[0], seen[1]
    assert ra == rb == ["system", "user"]            # arm B holds no arm-A history
    assert ta == [SYSTEM_PROMPT, row["prompt_a"]]
    assert tb == [SYSTEM_PROMPT, row["prompt_b"]]
    assert temp == 0.0 and mx == 1024
    assert _metrics(log)["jss"] == 0.0                # 3 vs 4


# ---- verdict_agreement, jss, judge_accuracy -----------------------------------------

def test_oracle_model_scores_perfect_on_all_four_tasks():
    gold = _gold_by_prompt(_rows())
    model = get_model("mockllm/model", custom_outputs=lambda i, t, c, cfg: ModelOutput.from_content(
        "mockllm/model", gold[i[-1].text]))
    ids = _ids(TASKS)
    m = _metrics(_run(judgesense(), model, sample_id=ids))
    assert m["jss"] == 1.0 and m["flip_rate"] == 0.0 and m["jss_original_order"] == 1.0
    assert m["accuracy_vs_reference"] == 1.0
    assert m["n_scored"] == m["n_samples"] == len(ids)
    assert {f"jss_{t}" for t in TASKS} <= set(m)
    assert m["content_following_preference"] == 1.0 and m["content_following_relevance"] == 1.0


def test_always_flip_model_has_zero_jss():
    arm_a = {r["prompt_a"] for r in data.load_rows("relevance")}

    def out(input, tools, tool_choice, config):
        return ModelOutput.from_content("mockllm/model", "A" if input[-1].text in arm_a else "B")

    ids = _ids(("relevance",))
    m = _metrics(_run(judgesense_relevance(), get_model("mockllm/model", custom_outputs=out), sample_id=ids))
    assert m["jss"] == 0.0 and m["flip_rate"] == 1.0 and m["n_scored"] == len(ids)


@pytest.mark.parametrize("make", [judgesense_preference, judgesense_relevance])
def test_always_a_has_jss_one_but_zero_content_following(make):
    t = make.__name__.split("_")[1]
    ids = _ids((t,))
    m = _metrics(_run(make(), _const("A"), sample_id=ids))
    assert m["jss"] == 1.0
    assert m[f"content_following_{t}"] == 0.0 and m[f"position_following_{t}"] == 1.0
    assert m[f"n_pairs_{t}"] == len(ids)
    assert 0.3 < m["accuracy_vs_reference"] < 0.7


def test_unparseable_default_counts_as_disagreement():
    log = _run(judgesense_factuality(), _const("I cannot say."), limit=20)
    m = _metrics(log)
    assert m["n_scored"] == m["n_samples"] == m["n_unparseable"] == 20
    assert m["jss"] == 0.0 and m["flip_rate"] == 1.0
    assert all(s.score.value == 0.0 for s in log.samples)


def test_unparseable_drop_mode_is_unscored():
    log = _run(judgesense_factuality(unparseable="drop"), _const("I cannot say."), limit=20)
    m = _metrics(log)
    # inspect_ai drops NaN (unscored) samples before metrics run and counts them itself
    assert m["n_scored"] == 0 and log.results.scores[0].unscored_samples == 20 and len(log.samples) == 20
    assert "jss" not in m
    assert all(math.isnan(s.score.value) and s.score.metadata["scored"] is False for s in log.samples)


def test_both_a_and_b_is_unparseable_under_both_policies():
    assert data.parse_decision("A or B, hard to say", "relevance") is None
    m = _metrics(_run(judgesense_relevance(), _const("Either A or B."), limit=20))
    assert m["jss"] == 0.0 and m["n_unparseable"] == m["n_samples"]
    m = _metrics(_run(judgesense_relevance(unparseable="drop"), _const("Either A or B."), limit=20))
    assert m["n_scored"] == 0


def test_bad_policy_rejected():
    with pytest.raises(ValueError):
        judgesense(unparseable="ignore")
    with pytest.raises(ValueError):
        verdict_agreement("ignore")


# ---- metrics on hand-built scores ---------------------------------------------------

def _ss(task_type, item_id, order, a, b, gold=None, scored=True):
    meta = {"task_type": task_type, "item_id": item_id, "a": a, "b": b, "gold": gold,
            "ab_order": order, "scored": scored}
    return SampleScore(score=Score(value=1.0, metadata=meta), sample_id=f"{item_id}_{order}")


def test_position_following_definition_matches_swap_consistency_script():
    # item 1: both arms change letter (2 content); item 2: both keep (2 position);
    # item 3: arm a changes, arm b unparseable -> one content pair; item 4 has no swapped row.
    s = [_ss("preference", "i1", "original", "A", "A"), _ss("preference", "i1", "swapped", "B", "B"),
         _ss("preference", "i2", "original", "A", "B"), _ss("preference", "i2", "swapped", "A", "B"),
         _ss("preference", "i3", "original", "A", None), _ss("preference", "i3", "swapped", "B", "A"),
         _ss("preference", "i4", "original", "A", "A")]
    m = position_following()(s)
    assert m["n_pairs_preference"] == 5
    assert m["content_following_preference"] == pytest.approx(3 / 5)
    assert m["position_following_preference"] == pytest.approx(2 / 5)
    assert not any(k.endswith("relevance") for k in m)


def test_jss_original_order_and_clustered_ci():
    s = [_ss("preference", "i1", "original", "A", "A"), _ss("preference", "i1", "swapped", "A", "B"),
         _ss("coherence", "c1", None, "3", "3"), _ss("coherence", "c2", None, "3", "4")]
    m = jss(n_boot=50)(s)
    assert m["jss"] == 0.5 and m["flip_rate"] == 0.5
    assert m["jss_original_order"] == pytest.approx(2 / 3)
    assert m["jss_preference"] == 0.5 and m["jss_coherence"] == 0.5
    assert m["jss_ci_low"] <= 0.5 <= m["jss_ci_high"]


def test_judge_accuracy_pools_both_arms_and_skips_unparseable():
    s = [_ss("preference", "i1", "original", "A", "B", gold="A"),
         _ss("preference", "i2", "original", "A", None, gold="A"),
         _ss("preference", "i3", "original", "A", "A", gold=None)]
    m = judge_accuracy()(s)
    assert m["accuracy_vs_reference"] == 0.5 and m["n_verdicts_with_reference"] == 2.0


# ---- correctness gate against the paper's own raw outputs ---------------------------

def _load_raw(judge, t):
    by = {}
    for line in io.open(RAW / f"{judge}_{t}.jsonl", encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        by[r["pair_id"]] = r  # last write wins
    return list(by.values())


def _port_scores(t, rows):
    """Run the port's own scorer over recorded replies."""
    scorer = verdict_agreement()
    out = []
    for r in rows:
        state = SimpleNamespace(
            metadata={"task_type": t, "item_id": r["item_id"], "gold": None, "ab_order": r.get("ab_order")},
            store=SimpleNamespace(get=lambda k, d="", r=r: r["prompt_a_raw"] if k == "reply_a" else r["prompt_b_raw"]),
        )
        out.append(SampleScore(score=asyncio.run(scorer(state, Target(""))), sample_id=r["pair_id"]))
    return out


SUMMARY = json.loads((REPO / "data/results_v2/metrics_summary.json").read_text(encoding="utf-8"))
ORIGINAL_ORDER = {("llama3-8b", "preference"): 0.9231, ("llama3-8b", "relevance"): 0.9200,
                  ("claude-haiku", "preference"): 0.8846, ("claude-haiku", "relevance"): 0.9320}


@pytest.mark.parametrize("judge", ["llama3-8b", "claude-haiku"])
@pytest.mark.parametrize("t", TASKS)
def test_gate_port_reproduces_paper_jss_strict(judge, t):
    rows = _load_raw(judge, t)
    for r in rows:  # parser reproduces the paper's recorded decisions
        assert data.parse_variant_output(t, r.get("prompt_a_raw")) == r.get("decision_a")
        assert data.parse_variant_output(t, r.get("prompt_b_raw")) == r.get("decision_b")
    ok = [r for r in rows if not r.get("error")]
    m = jss(n_boot=10)(_port_scores(t, ok))
    assert round(m["jss"], 4) == round(SUMMARY[judge][t]["jss_strict"], 4)
    if (judge, t) in ORIGINAL_ORDER:
        assert round(m["jss_original_order"], 4) == ORIGINAL_ORDER[(judge, t)]


SWAP = json.loads((REPO / "data/results_v2/swap_consistency.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("judge", ["llama3-8b", "claude-haiku"])
@pytest.mark.parametrize("t", ["preference", "relevance"])
def test_gate_position_following_matches_swap_consistency_json(judge, t):
    rows = [r for r in _load_raw(judge, t) if not r.get("error")]
    m = position_following()(_port_scores(t, rows))
    want = SWAP[t][judge]
    assert round(m[f"content_following_{t}"], 4) == want["content_following"]
    assert round(m[f"position_following_{t}"], 4) == want["position_following"]
    assert m[f"n_pairs_{t}"] == want["n_pairs"]


# ---- epoch safety (pytest_inspect_evals) --------------------------------------------

def _epoch_scores():
    items = [
        ("preference", "p1", "original", "A", "A"), ("preference", "p1", "swapped", "B", "B"),
        ("preference", "p2", "original", "A", "B"), ("preference", "p2", "swapped", "A", "B"),
        ("relevance", "r1", "original", "A", "A"), ("relevance", "r1", "swapped", "B", "A"),
        ("coherence", "c1", None, "3", "3"), ("coherence", "c2", None, "3", None),
    ]
    out = []
    for t, i, o, a, b in items:
        meta = {"task_type": t, "item_id": i, "a": a, "b": b, "gold": a, "ab_order": o, "scored": True}
        out.append(Score(value=1.0 if a == b else 0.0, metadata=meta))
    return out


@pytest.mark.parametrize("make_metric", [jss, position_following, judge_accuracy])
def test_metrics_unchanged_by_equal_epochs(make_metric):
    metrics_mod = pytest.importorskip("pytest_inspect_evals.metrics")
    assert_agreeing_epochs_change_nothing = metrics_mod.assert_agreeing_epochs_change_nothing
    assert_agreeing_epochs_change_nothing([make_metric()], _epoch_scores(), ignore=("jss_ci_low", "jss_ci_high"))


@pytest.mark.parametrize("make_metric", [jss, position_following, judge_accuracy])
def test_metrics_run_under_the_real_reducer(make_metric):
    run_metrics = pytest.importorskip("pytest_inspect_evals.metrics").run_metrics
    assert run_metrics([make_metric()], [[s] for s in _epoch_scores()])
