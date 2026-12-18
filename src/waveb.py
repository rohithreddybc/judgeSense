"""
JudgeSense Wave B: pre-registered, free-only refresh and control wave.

Wave A (src/run_v2.py, data/results_v2/raw/) is frozen and is never written by
anything in this module. Wave B writes one JSONL row PER CALL under
data/results_waveB/raw/ (benchmark runs) or data/results_waveB/dryrun/ (dry
runs), so every analysis can be rebuilt from the log alone. The analysis is
src/waveb_analysis.py; the rules both modules implement are in
docs/WAVE_B_PREREGISTRATION.md (revision R5).

What this module owns
  * the Wave B designs (S120 = 2,960 calls per judge and cell, X60 = 1,800,
    REL500 = 2,000: all 250 relevance items in both orders with repeats, DRY =
    480, DRYTS = 160) and their fixed, seeded, task-interleaved issue order;
  * the registered arms (ARMS): every runnable (design, temperature, thinking,
    system prompt) cell, so that a cell outside them is refused here and in the
    analysis (decision D6);
  * the roster, read from docs/wave_b/roster.json (pinned by its own hash; the
    second tag changes only that file, so the code hash is constant for the wave);
  * the Ollama provider (Tier L laptop and Tier K Kaggle), with every sampler
    field Ollama 0.40.22 accepts sent explicitly and logged per call;
  * the pre-run checks (hashes recomputed, clean committed tree, admitted judge,
    pinned digest, pinned server version, one client per server, registered
    cell, run order, stop instant) and a resumable, append-only runner.

Design that differs from Wave A, and why
  * The repeat arm is issued for BOTH arms on BOTH candidate orders (Wave A
    repeated the original order only, so the ceiling at position B was never
    measured). Repeat prompts are the byte-identical prompt of the arm they
    baseline, issued later in the same block (never back to back).
  * Primary parser is the Wave A parser, unchanged:
    structural_variants.parse_variant_output with parse mode "plain". A
    pre-registered sensitivity parser, parse_answer_line (below), is logged
    beside it on every call.
  * Benchmark items go only to a local or self-hosted judge (Ollama on this
    laptop or on Kaggle). Dry runs use items outside S120 and, for preference,
    matched-shape prompts built from relevance items outside S120.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import inspect
import json
import os
import random
import re
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Tuple

_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO))
sys.path.insert(0, str(_REPO / "src"))

from src.structural_variants import parse_variant_output, UNCLEAR, LABEL_SETS, _match_label  # noqa: E402
from src.dataset_builder_v2 import TEMPLATES, PAIRWISE_TASKS, SOURCE_NESTING  # noqa: E402,F401
from src.evaluate import _append_jsonl, _load_jsonl, _SYSTEM_PROMPT  # noqa: E402

TASKS = ("factuality", "coherence", "relevance", "preference")
DATA_DIR = _REPO / "data" / "v2"
SUBSAMPLE_DIR = DATA_DIR / "subsamples"
RESULTS_DIR = _REPO / "data" / "results_waveB"
OUT_DIR = RESULTS_DIR / "raw"
DRYRUN_DIR = RESULTS_DIR / "dryrun"
HASHES_PATH = _REPO / "docs" / "wave_b" / "hashes.json"
ROSTER_PATH = _REPO / "docs" / "wave_b" / "roster.json"
SEED = 20261218
SEED_SUBSAMPLE = SEED  # name kept for the Kaggle notebook
STOP_DATE = "2026-12-29T23:59:00-05:00"  # Tue 29 Dec 2026, 23:59 ET
STOP_EPOCH = datetime.fromisoformat(STOP_DATE).timestamp()

PROBE_PROMPT = "Reply with the single word OK."      # non-benchmark probe
LONGFORM_PROBE = "Write one sentence about the sea."  # non-benchmark; sampler check only

# ---- designs (decision D1: the former "full" design is removed) --------------
DESIGNS = ("S120", "X60", "REL500", "DRY", "DRYTS")
REAL_DESIGNS = ("S120", "X60", "REL500")
DRY_DESIGNS = ("DRY", "DRYTS")
TS_DESIGNS = ("REL500", "DRYTS")          # thinking study (decision D2)
DRY_OF = {"S120": "DRY", "X60": "DRY", "REL500": "DRYTS"}

# Wave A collection window, from the raw timestamps (min and max `ts` over the
# 100 files of data/results_v2/raw/); a judge is "New" only if its weights were
# released after WAVE_A_WINDOW_END (decision D7).
WAVE_A_WINDOW_START = "2026-08-22T04:58:56Z"
WAVE_A_WINDOW_END = "2026-09-03T00:48:41Z"

# ---- decoding (pre-registration section 5) ----------------------------------
BUDGET_OFF = {"num_ctx": 4096, "num_predict": 1024}          # Wave A's output budget
BUDGET_REASONING = {"num_ctx": 8192, "num_predict": 4096}    # reasoning judges (gpt-oss)
# One fixed budget in all four thinking-study cells (decision E2, round 3): four
# times the 1,024-token cap at which the outside rerun saw 7.5% (8B) and 3.6%
# (14B) cap hits on relevance. There is no raise: no roster value may change it.
BUDGET_TS = {"num_ctx": 8192, "num_predict": 4096}
TS_ITEMS = 250                    # thinking-study items per judge (all relevance items)
TS_SPLIT = 125                    # K3a = items [0, 125) of the seeded order, K3b = [125, 250)
TS_CHUNK = 25                     # the four thinking-study cells advance together, 25 items at a time
# DRY rule (the only route to ts_testable false): a judge whose thinking-on DRYTS
# calls (both thinking-on cells pooled, 320 calls) end at the cap at this rate or
# above is not testable. Applied before waveB-prereg-K by ts_dry_rule().
TS_UNTESTABLE_CAP_RATE = 0.10
# ... and a judge whose thinking-on DRYTS calls that returned carry a reasoning trace
# less often than this is not testable either: the thinking switch is not honoured
# (decision G7, round 4; a check that the switch works, not a manipulation gate).
TS_MIN_TRACE_SHARE = 0.5
MAX_PROMPT_TOKENS = 2048          # longest benchmark prompt is about 1,650 Qwen tokens
TIMEOUT_OFF_S = 120
TIMEOUT_THINK_S = 600
# 600 s is about 4.4 times the longest capped thinking-study generation (4,096
# tokens at about 30 tokens/s, 137 s), or twice it plus a cold load (147 s); a call
# past it is a stalled server, not a property of the prompt (round 4, M5; round 5, m3).
TIMEOUT_TS_S = 600
MAX_RETRIES = 3                   # after the first attempt: at most 4 attempts per call
RETRY_SLEEP_S = 5
# Round 6 (K1): a failed call is a per-call failure (an error row, missing if it never
# returns) unless the server is shown to be down. The stall rule fires only when
# consecutive failed calls span at least STALL_MIN_KEYS distinct call keys AND the
# fixed health probe below then also fails; that is a server failure. If the probe
# returns, the count restarts and the run goes on. A key whose earlier record is an
# all-attempt timeout is a persistent per-call failure: on re-issue it neither adds to
# nor resets the count, so deterministic timeouts never withdraw a healthy judge.
STALL_MIN_KEYS = 3
# Guard against a systematic request fault (every call refused while the probe
# returns): the run stops after this many consecutive non-timeout error rows, as a
# plain stop, never a server failure.
MAX_CONSECUTIVE_ERRORS = 10
# The health probe: a non-benchmark prompt, the judge's own model, a short output.
HEALTH_PROBE_PROMPT = PROBE_PROMPT          # "Reply with the single word OK."
HEALTH_PROBE_NUM_PREDICT = 8
HEALTH_PROBE_TIMEOUT_S = 180
# A judge is withdrawn for server failure only after a failed health probe in this
# many distinct sessions, each at least SERVE_FAIL_MIN_GAP_S after the one before (so
# three laptop invocations within an hour against one hung server count once), with
# no successful call of it since the first; same record as digest drift (round 5, H4):
# it never blocks a later step.
SERVE_FAIL_SESSIONS = 3
SERVE_FAIL_MIN_GAP_S = 3600
# Re-issue pass (round 6, K1): error-only keys are interleaved across cells, one call
# each, with this fixed pause between consecutive re-issued calls.
REISSUE_BACKOFF_S = 30
# GPU-hour meter heartbeat (round 6, K2): written at most this often during a run,
# and after every batch (run_local call) by the notebook.
HEARTBEAT_S = 60
# Sampler check (round 5, H3): at most this many of the 50 greedy (top_k 1) outputs
# may differ from the modal output (serving nondeterminism, floating-point ties);
# the rate is reported. More fails admission rule d.
SAMPLER_N = 50
SAMPLER_GREEDY_MAX_DIFFERING = 2
PROJECT_AFTER = 500               # a projection is also appended after every 500 calls of a run
# Session deadline reserve (round 6, K3): after the last deadline check a session can
# still spend one call at its worst (every attempt to the timeout), one health probe at
# its worst and the manifest cell. The deadline is set this far before the budget.
CALL_WORST_S = (MAX_RETRIES + 1) * TIMEOUT_TS_S + MAX_RETRIES * RETRY_SLEEP_S
PROBE_WORST_S = (MAX_RETRIES + 1) * HEALTH_PROBE_TIMEOUT_S + MAX_RETRIES * RETRY_SLEEP_S
MANIFEST_RESERVE_S = 600
SESSION_RESERVE_S = CALL_WORST_S + PROBE_WORST_S + MANIFEST_RESERVE_S
SESSION_SETUP_S = 1800          # round 7: install, pull and warm-up, before the first call
# Per-call seconds assumed by the projection until a (judge, cell) has this many
# measured calls (hour table of section 5, central case); never used by a rule.
ASSUMED_S_PER_CALL = {"off": 1.0, "on": 20.0, "effort": 5.0}
MIN_MEASURED_CALLS = {"off": 50, "on": 200, "effort": 50}
# top_k: llama.cpp b13085 (pinned by Ollama 0.40.22, LLAMA_CPP_VERSION) treats
# top_k <= 0 as "keep every token" (src/llama-sampler.cpp, llama_sampler_top_k_impl)
# and clamps k to the vocabulary size. Explicit values are pinned instead of
# relying on that convention: 1 (argmax only) at temperature 0, and a value above
# every roster vocabulary (largest: 262,144) at temperature above 0.
TOP_K_GREEDY = 1
TOP_K_OPEN = 1_000_000

# ---- registered arms (decision D6) ------------------------------------------
# think: "off" = think=false for a model with a switch, no flag for a model
# without one; "on" = think=true; "effort" = the judge's pre-registered
# reasoning effort. sys: "wa" = the Wave A system prompt
# (src/evaluate._SYSTEM_PROMPT), "none" = no system message.
ARMS = {
    "T0": dict(design="S120", temperature=0.0, think=("off",), sys=("wa",), role="confirmatory"),
    "T07": dict(design="S120", temperature=0.7, think=("off",), sys=("wa",), role="confirmatory"),
    "TS": dict(design="REL500", temperature=0.0, think=("off", "on"), sys=("wa", "none"), role="confirmatory"),
    "X60": dict(design="X60", temperature=0.0, think=("off",), sys=("wa",), role="exploratory"),
    "RSN": dict(design="S120", temperature=0.0, think=("effort",), sys=("wa",), role="exploratory"),
}
TS_JUDGES = ("qwen3-8b", "qwen3-14b")     # fixed: they enter the Holm family by name
# Second-family thinking judge (NeurIPS coverage U7): Tier L step L4, the same four
# cells, the same items and order; exploratory, outside the Holm family. Switched on in
# roster.json (`ts_enabled: true`, the owner's yes of 17 Dec 2026; round 6, K5); it is
# the last Tier L step and gates nothing. `ts_enabled: false` would plan no call.
TS_SECOND_FAMILY = ("gemma4-e4b",)
REASONING_EFFORT = "medium"               # the only registered effort (RSN arm, gpt-oss)
SYSTEM_PROMPTS = {"wa": _SYSTEM_PROMPT, "none": None}

# Run order per tier (decisions D5 and E1): a step starts only when every admitted
# judge of the tier has a record for every planned call of every earlier step.
# Steps: (name, judge class or "*", arms). The thinking study is split: K3a is its
# first TS_SPLIT items of the seeded order, K3b the rest, and the New judge (K4)
# runs between them. The run order is the cut order reversed: a cut is "stop
# issuing", never a roster or plan edit, so whatever is cut is cut from the end.
# Tier L and Tier K run on separate hardware.
RUN_ORDER = {
    "K": [("K1", "Anchor", ("T0",)), ("K2", "Anchor", ("T07",)), ("K3a", "Anchor", ("TS",)),
          ("K4", "New", ("T0", "T07")), ("K3b", "Anchor", ("TS",)), ("K5", "*", ("X60",)),
          ("K6", "*", ("RSN",))],
    "L": [("L1", "*", ("T0",)), ("L2", "*", ("T07",)), ("L3", "*", ("X60",)), ("L4", "*", ("TS",))],
}
TS_STEP_BLOCKS = {"K3a": (0, TS_SPLIT), "K3b": (TS_SPLIT, TS_ITEMS)}
# Round 6, K5: L4 holds only the exploratory second-family thinking study (U7). It is
# the last Tier L step, so it gates no other step and is the first cut; an owner's stop
# of Tier L may also fall inside it (it is then reported incomplete), so a laptop
# booking that ends during L4 does not hold the run open until the stop instant.
EXPLORATORY_ONLY_STEPS = {"L": ("L4",)}

# --------------------------------------------------------------------------- #
# Roster                                                                      #
# --------------------------------------------------------------------------- #


def load_roster(path: Optional[Path] = None) -> dict:
    return json.loads(Path(path or ROSTER_PATH).read_text(encoding="utf-8"))


ROSTER = load_roster()
OLLAMA_VERSION = ROSTER["ollama_version"]
KAGGLE_OLLAMA_VERSION = OLLAMA_VERSION   # same server version on both tiers
KAGGLE_SERVING_STACK = "ollama"
WAVEB_LOCAL = {k: v for k, v in ROSTER["judges"].items() if v["tier"] == "L"}
WAVEB_KAGGLE = {k: v for k, v in ROSTER["judges"].items() if v["tier"] == "K"}
ADMITTED_LOCAL = tuple(k for k, v in WAVEB_LOCAL.items() if v["admitted"])


def all_judges() -> Dict[str, dict]:
    return {**WAVEB_LOCAL, **WAVEB_KAGGLE}


def judge_spec(judge: str) -> dict:
    spec = all_judges().get(judge)
    if spec is None:
        raise ValueError(f"{judge} is not in docs/wave_b/roster.json")
    return dict(spec)


# --------------------------------------------------------------------------- #
# Data and plan                                                               #
# --------------------------------------------------------------------------- #


def load_rows(task: str) -> List[dict]:
    return _load_jsonl(DATA_DIR / f"{task}.jsonl")


def source_groups(task: str) -> Dict[str, str]:
    """item_id -> source record group (TruthfulQA record, SummEval document,
    TREC-COVID topic, MT-Bench question): the resampling cluster (decision D3)."""
    out = {}
    for r in load_rows(task):
        out[r["item_id"]] = SOURCE_NESTING[task].match(r["source"]["source_record_id"]).group(1)
    return out


def _subsample_obj(name: str) -> dict:
    return json.loads((SUBSAMPLE_DIR / f"{name}_ids.json").read_text(encoding="utf-8"))


def subsample_sha(ids: dict) -> str:
    body = json.dumps(ids, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(body.encode()).hexdigest()


def load_subsample(name: str) -> Dict[str, List[str]]:
    """{task: [item_id, ...]} for S120, X60 or DRY, verified against its recorded hash."""
    obj = _subsample_obj(name)
    if subsample_sha(obj["ids"]) != obj["sha256"]:
        raise ValueError(f"{name}_ids.json: id list does not match its recorded sha256")
    return obj["ids"]


def design_items(design: str) -> Dict[str, List[str]]:
    """Sorted item ids per task that a design selects (empty list for an absent task)."""
    out = {t: [] for t in TASKS}
    for task, rows in selected_rows(design).items():
        out[task] = sorted({r["item_id"] for r in rows})
    return out


def _invert(template: str, prompt: str) -> Optional[dict]:
    """Recover slot values from a rendered prompt; None if it does not round-trip."""
    parts = re.split(r"\{(\w+)\}", template)
    rx = "^"
    for i, p in enumerate(parts):
        rx += re.escape(p) if i % 2 == 0 else f"(?P<{p}>.*?)"
    rx += "$"
    m = re.match(rx, prompt, flags=re.DOTALL)
    if not m:
        return None
    vals = m.groupdict()
    return vals if template.format(**vals) == prompt else None


def _preference_shaped(row: dict) -> dict:
    """A relevance row re-rendered under the preference templates (dry run only)."""
    out = {}
    for arm in ("a", "b"):
        ti = int(row[f"template_{arm}"][1:]) - 1
        vals = _invert(TEMPLATES["relevance"][ti], row[f"prompt_{arm}"])
        if vals is None:
            raise ValueError(f"{row['pair_id']}: relevance prompt does not invert")
        out[f"prompt_{arm}"] = TEMPLATES["preference"][ti].format(**vals)
    return dict(task_type="preference", item_id="dryshape_" + row["item_id"],
                pair_id="dryshape_" + row["pair_id"], template_a=row["template_a"],
                template_b=row["template_b"], ab_order=row.get("ab_order"),
                ground_truth_position=None, ground_truth_label=None, **out)


def selected_rows(design: str) -> Dict[str, List[dict]]:
    """Dataset rows that enter a design (both candidate orders kept together)."""
    if design not in DESIGNS:
        raise ValueError(f"design must be one of {DESIGNS}")
    if design == "REL500":
        return {t: (load_rows("relevance") if t == "relevance" else []) for t in TASKS}
    if design == "DRYTS":
        keep = set(load_subsample("DRY")["relevance"])
        return {t: ([r for r in load_rows("relevance") if r["item_id"] in keep] if t == "relevance" else [])
                for t in TASKS}
    ids = load_subsample(design)
    out = {}
    for task in TASKS:
        if design == "DRY" and task == "preference":
            keep = set(ids["preference_from_relevance"])
            out[task] = [_preference_shaped(r) for r in load_rows("relevance") if r["item_id"] in keep]
            continue
        keep = set(ids[task])
        out[task] = [r for r in load_rows(task) if r["item_id"] in keep]
    return out


def crossed_prompts(row: dict) -> Dict[str, str]:
    """Prompt of this row's item rendered under all five templates (X60)."""
    task = row["task_type"]
    ti = int(row["template_a"][1:]) - 1
    vals = _invert(TEMPLATES[task][ti], row["prompt_a"])
    if vals is None:
        raise ValueError(f"{row['pair_id']}: prompt_a does not invert under its template")
    return {f"T{k + 1}": TEMPLATES[task][k].format(**vals) for k in range(5)}


def _item_order(design: str, rows_by_task: Dict[str, List[dict]]) -> List[List[tuple]]:
    """Blocks of (task, item_id): one item per task per block, tasks interleaved.
    Item order within a task is a seeded shuffle (the same draws as revision R1)."""
    rng = random.Random(f"{SEED}|order|{design}")
    order: Dict[str, List[str]] = {}
    for task in TASKS:
        items = sorted({r["item_id"] for r in rows_by_task.get(task, [])})
        rng.shuffle(items)
        order[task] = items
    depth = max((len(v) for v in order.values()), default=0)
    blocks = []
    for i in range(depth):
        blk = [(t, order[t][i]) for t in TASKS if i < len(order[t])]
        if blk:
            blocks.append(blk)
    return blocks


def iter_calls(design: str, repeats: bool = True, block_range: Optional[Tuple[int, int]] = None) -> Iterator[dict]:
    """Every call of one design for one judge, in the pre-registered issue order.

    Blocks hold one item per task (tasks interleaved, seeded item order). In a
    block the first calls of every row and arm are issued, then the repeats in
    the same order, so a repeat is never issued directly after its own prompt.
    X60 has no repeats. `block_range` (start, stop) restricts to those blocks of
    the same order (chunking only; the order is unchanged)."""
    rows_by_task = selected_rows(design)
    by_item: Dict[tuple, List[dict]] = {}
    for task, rows in rows_by_task.items():
        for row in rows:
            by_item.setdefault((task, row["item_id"]), []).append(row)
    order_rank = {"original": 0, None: 0, "swapped": 1}
    for bi, blk in enumerate(_item_order(design, rows_by_task)):
        if block_range is not None and not (block_range[0] <= bi < block_range[1]):
            continue
        firsts = []
        for task, iid in blk:
            for row in sorted(by_item[(task, iid)], key=lambda r: order_rank.get(r.get("ab_order"), 2)):
                base = dict(task=task, design=design, item_id=row["item_id"], row_id=row["pair_id"],
                            order=row.get("ab_order"),
                            gold_position=row.get("ground_truth_position"),
                            gold_label=row.get("ground_truth_label"))
                if design == "X60":
                    for tmpl, prompt in crossed_prompts(row).items():
                        firsts.append(dict(base, arm=tmpl, template=tmpl, repeat_index=0, prompt=prompt))
                    continue
                for arm, tkey in (("a", "template_a"), ("b", "template_b")):
                    firsts.append(dict(base, arm=arm, template=row[tkey], repeat_index=0,
                                       prompt=row[f"prompt_{arm}"]))
        yield from firsts
        if repeats and design != "X60":
            for c in firsts:
                yield dict(c, repeat_index=1)


def n_blocks(design: str) -> int:
    return len(_item_order(design, selected_rows(design)))


def condition_tag(temperature: float, think, sys_prompt: str = "wa") -> str:
    """Temperature, thinking setting and system prompt; part of every call key and file name."""
    if sys_prompt not in SYSTEM_PROMPTS:
        raise ValueError(f"system prompt must be one of {tuple(SYSTEM_PROMPTS)}")
    if think is True:
        th = "on"
    elif think is False:
        th = "off"
    elif think is None:
        th = "na"
    else:
        th = str(think)
    return f"T{float(temperature):g}__think{th}__sys{sys_prompt}"


def parse_condition(cond: str) -> Tuple[float, str, str]:
    m = re.fullmatch(r"T([0-9.]+)__think([a-z]+)__sys([a-z]+)", cond or "")
    if not m:
        raise ValueError(f"condition {cond!r} is not a Wave B condition tag")
    return float(m.group(1)), m.group(2), m.group(3)


def call_key(c: dict, cond: str) -> str:
    return "|".join([str(c[k]) for k in ("design", "task", "row_id", "arm", "template", "repeat_index")]
                    + [cond])


def plan(design: str, n_judges: int = 1, repeats: bool = True) -> dict:
    """Call counts, derived from the rows a design actually selects."""
    n = sum(1 for _ in iter_calls(design, repeats))
    return {"design": design, "calls_per_judge": n, "n_judges": n_judges,
            "total_calls": n * n_judges}


def prompt_hash(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------- #
# Registered cells (decision D6)                                              #
# --------------------------------------------------------------------------- #


def _think_value(spec: dict, kind: str):
    sw = spec.get("think_switch")
    if kind == "off":
        if sw == "effort":
            raise ValueError("a reasoning model is never run with thinking off")
        return False if sw == "flag" else None
    if kind == "on":
        if sw != "flag":
            raise ValueError("thinking on needs a model with a thinking switch")
        return True
    if kind == "effort":
        if sw != "effort":
            raise ValueError("a reasoning effort needs a reasoning model")
        return spec["reasoning_effort"]
    raise ValueError(kind)


def cells_for(spec: dict, arm: str) -> List[dict]:
    """Every runnable cell of one arm for one judge: design, temperature, think, sys, condition."""
    a = ARMS[arm]
    out = []
    for kind in a["think"]:
        for s in a["sys"]:
            th = _think_value(spec, kind)
            out.append(dict(arm=arm, design=a["design"], temperature=a["temperature"], think=th, sys=s,
                            condition=condition_tag(a["temperature"], th, s)))
    return out


def resolve_cell(spec: dict, design: str, temperature: float, think, sys_prompt: str) -> str:
    """The registered arm of a requested cell for this judge, or ValueError.

    A dry-run design matches the arm whose benchmark design it mirrors (DRY_OF)."""
    cond = condition_tag(temperature, think, sys_prompt)
    if design in TS_DESIGNS and "TS" in spec.get("arms", ()) and not ts_enabled(spec):
        raise ValueError(f"{design} {cond}: the thinking study of this judge is switched off in roster.json "
                         "(ts_enabled false, U7); no thinking-study call")
    for arm in spec.get("arms", ()):
        if arm == "TS" and not ts_enabled(spec):
            continue
        for c in cells_for(spec, arm):
            if c["condition"] == cond and (c["design"] == design or DRY_OF.get(c["design"]) == design):
                return arm
    raise ValueError(f"{design} {cond} is not a registered cell of this judge (arms {spec.get('arms')})")


def classify_cell(design: str, condition: str) -> Optional[str]:
    """Arm of a logged (design, condition) pair, independent of the judge; None if unregistered."""
    try:
        temp, th, s = parse_condition(condition)
    except ValueError:
        return None
    for arm, a in ARMS.items():
        if a["design"] != design or float(a["temperature"]) != temp or s not in a["sys"]:
            continue
        kinds = {"off": ("off", "na"), "on": ("on",), "effort": (REASONING_EFFORT,)}
        if any(th in kinds[k] for k in a["think"]):
            return arm
    return None


# --------------------------------------------------------------------------- #
# Hashes and pre-run checks                                                   #
# --------------------------------------------------------------------------- #

# Every module the runner or the analysis imports, including the two imported only
# transitively and unused by Wave B (src/data_sources.py by dataset_builder_v2,
# src/models.py by evaluate; round 5, code review).
CODE_FILES = ("src/waveb.py", "src/waveb_analysis.py", "src/structural_variants.py",
              "src/dataset_builder_v2.py", "src/evaluate.py", "src/metrics_v2.py",
              "src/data_sources.py", "src/models.py",
              "scripts/make_subsamples.py", "scripts/freeze_dataset.py", "analysis/parser_audit.py")


def _sha_text(path: Path) -> str:
    """sha256 of a text file with line endings normalised to LF."""
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def template_hashes() -> Dict[str, str]:
    return {f"{t}:T{i + 1}": hashlib.sha256(s.encode()).hexdigest()
            for t, ts in TEMPLATES.items() for i, s in enumerate(ts)}


def _label_spec() -> str:
    return json.dumps({k: list(v) for k, v in LABEL_SETS.items()}, sort_keys=True) + repr(UNCLEAR)


def parser_hash() -> str:
    from src import structural_variants as sv
    src = inspect.getsource(sv.parse_variant_output) + inspect.getsource(sv._match_label) + _label_spec()
    return hashlib.sha256(src.replace("\r\n", "\n").encode()).hexdigest()


def answer_line_parser_hash() -> str:
    src = (inspect.getsource(parse_answer_line) + _ANSWER_PREFIX.pattern + str(int(_ANSWER_PREFIX.flags))
           + _label_spec())
    return hashlib.sha256(src.replace("\r\n", "\n").encode()).hexdigest()


def dataset_hashes() -> Dict[str, str]:
    """Content hashes recomputed from data/v2/*.jsonl (scripts/freeze_dataset.content_hash)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("_freeze_dataset", _REPO / "scripts" / "freeze_dataset.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return {t: mod.content_hash(DATA_DIR / f"{t}.jsonl")["sha256"] for t in TASKS}


def code_hashes() -> Dict[str, str]:
    return {f: _sha_text(_REPO / f) for f in CODE_FILES}


def code_sha256() -> str:
    return hashlib.sha256(json.dumps(code_hashes(), sort_keys=True).encode()).hexdigest()


def roster_sha256() -> str:
    return _sha_text(ROSTER_PATH)


POWER_PATH = _REPO / "docs" / "wave_b" / "power.json"
WAVE_A_RAW = _REPO / "data" / "results_v2" / "raw"
_DIR_SHA_CACHE: Dict[tuple, str] = {}


def dir_sha256(d: Path, pattern: str = "*.jsonl") -> Optional[str]:
    """sha256 over the sorted file names and LF-normalised contents of a directory's
    files; None if the directory does not exist. Cached on (name, size, mtime)."""
    d = Path(d)
    if not d.is_dir():
        return None
    files = sorted(d.glob(pattern))
    key = (str(d), pattern) + tuple((f.name, f.stat().st_size, f.stat().st_mtime_ns) for f in files)
    if key not in _DIR_SHA_CACHE:
        h = hashlib.sha256()
        for f in files:
            h.update(f.name.encode() + b"\0" + _sha_text(f).encode() + b"\n")
        _DIR_SHA_CACHE[key] = h.hexdigest()
    return _DIR_SHA_CACHE[key]


# Keys of hashes.json whose files are read by the analysis only and are not part of
# the Kaggle upload: assert_frozen skips such a key when its files are absent, and
# the analysis entry point requires them (round 4, G8).
ANALYSIS_ONLY_KEYS = ("waveA_raw",)


def frozen_hashes() -> dict:
    """Everything the pre-registration pins by hash, recomputed from disk: every file
    the runner or the analysis reads (round 4: power.json and the Wave A raw logs too)."""
    ref = _REPO / "docs" / "wave_b" / "waveA_reference.json"
    return {
        "templates": template_hashes(),
        "parser": {"function": "structural_variants.parse_variant_output+_match_label+LABEL_SETS",
                   "mode": "plain", "sha256": parser_hash()},
        "parser_sensitivity_answer_line": {"function": "waveb.parse_answer_line+_ANSWER_PREFIX+LABEL_SETS",
                                           "sha256": answer_line_parser_hash()},
        "dataset": dataset_hashes(),
        "subsamples": {n: subsample_sha(_subsample_obj(n)["ids"]) for n in ("S120", "X60", "DRY")},
        "code": code_hashes(),
        "waveA_reference": _sha_text(ref) if ref.exists() else None,
        "power": _sha_text(POWER_PATH) if POWER_PATH.exists() else None,
        "waveA_raw": dir_sha256(WAVE_A_RAW),
        "roster": roster_sha256(),
    }


def write_hashes() -> dict:
    h = frozen_hashes()
    HASHES_PATH.parent.mkdir(parents=True, exist_ok=True)
    HASHES_PATH.write_text(json.dumps(h, indent=1) + "\n", encoding="utf-8", newline="\n")
    return h


def assert_frozen(require_analysis_inputs: bool = False) -> dict:
    """Recompute every pinned hash and compare with docs/wave_b/hashes.json.

    A key of ANALYSIS_ONLY_KEYS whose files are absent (the Kaggle upload) is
    skipped unless require_analysis_inputs (the analysis entry point)."""
    committed = json.loads(HASHES_PATH.read_text(encoding="utf-8"))
    here = frozen_hashes()
    skip = {k for k in ANALYSIS_ONLY_KEYS if here.get(k) is None and not require_analysis_inputs}
    bad = sorted(k for k in (set(committed) | set(here)) - skip if committed.get(k) != here.get(k))
    if bad:
        raise RuntimeError(f"frozen hashes differ from {HASHES_PATH.name} in: {bad}")
    return here


def git_state() -> dict:
    """HEAD commit, whether HEAD contains src/waveb.py, and whether the tree is dirty.

    Dirty = any tracked change or untracked file outside data/results_waveB/
    (the run's own output). None where git is unavailable (Kaggle upload)."""
    def git(*args):
        return subprocess.run(["git", "-C", str(_REPO), *args], capture_output=True, text=True)
    try:
        head = git("rev-parse", "HEAD")
    except Exception:  # noqa: BLE001
        return {"commit": None, "waveb_in_commit": None, "dirty": None}
    if head.returncode != 0:
        return {"commit": None, "waveb_in_commit": None, "dirty": None}
    commit = head.stdout.strip()
    has = git("cat-file", "-e", f"{commit}:src/waveb.py").returncode == 0
    st = git("status", "--porcelain", "--untracked-files=all", "--", ".",
             ":(exclude)data/results_waveB")
    return {"commit": commit, "waveb_in_commit": has, "dirty": bool(st.stdout.strip())}


def runner_commit() -> str:
    return git_state()["commit"] or "unknown"


def assert_no_dryrun_rows(out_dir: Path) -> None:
    """The benchmark directory holds benchmark rows only (pre-registration section 1)."""
    out_dir = Path(out_dir)
    if not out_dir.exists():
        return
    for p in sorted(out_dir.glob("*.jsonl")):
        for rec in _load_jsonl(p):
            if rec.get("dry_run") is not False or rec.get("design") in DRY_DESIGNS:
                raise RuntimeError(f"{p}: holds dry-run or unlabelled rows; move them to "
                                   f"{DRYRUN_DIR} before a benchmark run")


def preflight(real: bool, out_dir: Path, allow_dirty: bool = False,
              attested_commit: Optional[str] = None) -> dict:
    """Checks before any call. Returns the git facts logged on every row."""
    assert_frozen()
    if time.time() >= STOP_EPOCH:
        raise RuntimeError(f"stop instant {STOP_DATE} has passed; no call is issued")
    g = git_state()
    if g["commit"] is None:
        if real and not attested_commit:
            raise RuntimeError("no git repository: a benchmark run needs the commit attested by the "
                               "caller after the hashes were verified (Kaggle notebook)")
        g = {"commit": attested_commit or "unknown", "waveb_in_commit": None, "dirty": None}
    else:
        if not g["waveb_in_commit"] and (real or not allow_dirty):
            raise RuntimeError(f"HEAD {g['commit'][:12]} does not contain src/waveb.py; commit first")
        if g["dirty"] and (real or not allow_dirty):
            raise RuntimeError("working tree is dirty (outside data/results_waveB/); commit first"
                               + ("" if real else " or pass --allow-dirty for a dry run"))
    if real:
        if Path(out_dir).resolve() == DRYRUN_DIR.resolve():
            raise RuntimeError("a benchmark run cannot write to the dry-run directory")
        assert_no_dryrun_rows(out_dir)
    return g


def assert_judge_runnable(judge: str, spec: dict, served_digest: Optional[str], real: bool) -> None:
    """Admission and digest pin (major M3; code review major 1)."""
    if not real:
        return
    if not spec.get("admitted"):
        raise RuntimeError(f"{judge} is not admitted in docs/wave_b/roster.json; benchmark runs refused")
    pinned = spec.get("digest")
    if not pinned or pinned == "UNSET":
        raise RuntimeError(f"{judge}: no pinned digest in roster.json; benchmark runs refused")
    if served_digest != pinned:
        raise RuntimeError(f"{spec['tag']}: digest {served_digest} is not the pinned {pinned}")


# ---- withdrawal on digest drift (decision G1, round 4) ----------------------
# After waveB-prereg-K the roster is never edited and no digest is re-pinned. At
# every session start, before any call, each judge's served digest is compared with
# the pinned one; on a mismatch the judge is withdrawn from every remaining step and
# the withdrawal (observed digest, pinned digest, time) is appended to WITHDRAWN.ndjson
# in the output directory (not *.jsonl, so no call-log reader reads it). Its finished
# calls stay and are analysed under the same floors; its unfinished step counts as a
# stop at that step for that judge; later steps proceed without it, subject to the
# judge floor; a withdrawn judge never gates the run order.
WITHDRAWALS_FILE = "WITHDRAWN.ndjson"


def withdrawn_judges(dirs: Iterable[Path]) -> Dict[str, dict]:
    """judge -> its first withdrawal record, over every given directory."""
    out: Dict[str, dict] = {}
    for d in dirs or ():
        p = Path(d) / WITHDRAWALS_FILE
        if not p.exists():
            continue
        for rec in _load_jsonl(p):
            if rec.get("judge"):
                out.setdefault(rec["judge"], rec)
    return out


def record_withdrawal(out_dir: Path, judge: str, spec: dict, observed: Optional[str],
                      reason: str = "served digest is not the pinned digest", extra: Optional[dict] = None) -> dict:
    rec = {"judge": judge, "tier": spec.get("tier"), "tag": spec.get("tag"), "pinned_digest": spec.get("digest"),
           "observed_digest": observed, "reason": reason, "rule": "decision G1: withdrawn from every remaining step",
           "ts": datetime.now(timezone.utc).isoformat(), **(extra or {})}
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    _append_jsonl(rec, Path(out_dir) / WITHDRAWALS_FILE)
    return rec


def session_digest_check(judge: str, spec: dict, served_digest: Optional[str], out_dir: Path,
                         prior_dirs: Iterable[Path] = ()) -> bool:
    """Decision G1: run at every benchmark session start, before any call. True if the
    judge may run; False if it is (or has just been) withdrawn. A tag the server does
    not list (served digest None) is not drift: it raises, and nothing is withdrawn
    (round 5, m6)."""
    if judge in withdrawn_judges([Path(out_dir)] + [Path(d) for d in prior_dirs or ()]):
        return False
    pinned = spec.get("digest")
    if served_digest is None:
        raise RuntimeError(f"{spec.get('tag')} is not listed by the server (/api/tags): pull it; this is "
                           "not digest drift and withdraws nothing")
    if spec.get("admitted") and pinned and pinned != "UNSET" and served_digest != pinned:
        record_withdrawal(out_dir, judge, spec, served_digest)
        return False
    return True


def merge_withdrawals(out_dir: Path, prior_dirs: Iterable[Path]) -> int:
    """Carry every earlier session's withdrawals into this session's output directory."""
    have = withdrawn_judges([out_dir])
    n = 0
    for judge, rec in withdrawn_judges(prior_dirs).items():
        if judge not in have:
            Path(out_dir).mkdir(parents=True, exist_ok=True)
            _append_jsonl(rec, Path(out_dir) / WITHDRAWALS_FILE)
            n += 1
    return n


def _read_ndjson(dirs: Iterable[Path], name: str) -> List[dict]:
    out = []
    for d in dirs or ():
        p = Path(d) / name
        if p.exists():
            out.extend(_load_jsonl(p))
    return out


def _merge_ndjson(out_dir: Path, prior_dirs: Iterable[Path], name: str, key) -> int:
    """Append to <out_dir>/<name> every record of the prior directories' <name> whose
    key is not there yet (append-only; nothing is rewritten)."""
    have = {key(r) for r in _read_ndjson([out_dir], name)}
    n = 0
    for r in _read_ndjson([Path(d) for d in prior_dirs or () if Path(d).resolve() != Path(out_dir).resolve()],
                          name):
        if key(r) not in have:
            Path(out_dir).mkdir(parents=True, exist_ok=True)
            _append_jsonl(r, Path(out_dir) / name)
            have.add(key(r))
            n += 1
    return n


# ---- server failure (round 5, H4; round 6, K1) ------------------------------
# A judge that cannot be served is withdrawn exactly like digest drift. A server
# failure is a failed health probe: after consecutive failed calls over at least
# STALL_MIN_KEYS distinct keys (the stall rule), or in a notebook session after its
# pull. It is logged in SERVE_FAILURES.ndjson with probe_failed true. A failed call
# alone is a per-call failure and is never logged here. When the judge has failed
# probes in SERVE_FAIL_SESSIONS distinct sessions, each at least SERVE_FAIL_MIN_GAP_S
# after the one before, and no successful call of the judge was logged since the
# first of them, the judge is withdrawn from every remaining step (WITHDRAWN.ndjson,
# reason "server failure", with the session ids). Its finished calls stay; it never
# gates a later step.
SERVE_FAILURES_FILE = "SERVE_FAILURES.ndjson"
PROCESS_SESSION = f"proc-{os.getpid()}-{int(time.time())}"   # a laptop invocation is one session


def record_serve_failure(out_dir: Path, judge: str, spec: dict, session_id: Optional[str], successes: int,
                         note: str = "", probe: Optional[dict] = None) -> dict:
    """Log a server failure. `probe` is the failed health probe (health_probe); a record
    without a failed probe is kept for the log but never counts toward withdrawal."""
    rec = {"judge": judge, "tier": spec.get("tier"), "session_id": session_id or PROCESS_SESSION,
           "successes_in_run": int(successes), "note": note[:300],
           "probe_failed": bool(probe is not None and not probe.get("ok")),
           "probe_error": None if probe is None else (probe.get("error") or "")[:300],
           "ts": datetime.now(timezone.utc).isoformat()}
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    _append_jsonl(rec, Path(out_dir) / SERVE_FAILURES_FILE)
    return rec


def _judge_success_ts(judge: str, dirs: Iterable[Path]) -> List[str]:
    ts = []
    for d in dirs:
        for p in sorted(Path(d).glob(f"{judge}__*.jsonl")):
            if "SAMPLERCHECK" in p.name:
                continue
            ts.extend(r["ts"] for r in _load_jsonl(p) if r.get("error") is None and r.get("ts"))
    return ts


def serve_failure_check(judge: str, spec: dict, out_dir: Path, dirs: Iterable[Path] = (),
                        observed: Optional[str] = None) -> bool:
    """True if the judge is (or has just been) withdrawn for server failure."""
    dirs = [Path(out_dir)] + [Path(d) for d in dirs or ()]
    if judge in withdrawn_judges(dirs):
        return True
    fails = {(r["session_id"], r["ts"]): r for r in _read_ndjson(dirs, SERVE_FAILURES_FILE)
             if r.get("judge") == judge and r.get("probe_failed") is True}       # round 6, K1
    fails = sorted(fails.values(), key=lambda r: r["ts"])
    last: List[dict] = []
    for r in reversed(fails):   # newest first: one per distinct session, SERVE_FAIL_MIN_GAP_S apart
        if r["session_id"] in {x["session_id"] for x in last}:
            continue
        if last and (datetime.fromisoformat(last[-1]["ts"])
                     - datetime.fromisoformat(r["ts"])).total_seconds() < SERVE_FAIL_MIN_GAP_S:
            continue
        last.append(r)
        if len(last) == SERVE_FAIL_SESSIONS:
            break
    if len(last) < SERVE_FAIL_SESSIONS:
        return False
    first_ts = min(r["ts"] for r in last)
    if any(t > first_ts for t in _judge_success_ts(judge, dirs)):
        return False
    record_withdrawal(out_dir, judge, spec, observed, reason="server failure",
                      extra={"rule": "round 5, H4: withdrawn from every remaining step",
                             "sessions": sorted(r["session_id"] for r in last)})
    return True


# ---- GPU-hour meter (round 5, H1; round 6, K2 and K3) ------------------------
# The notebook logs a start record per Kaggle session, a heartbeat after every batch
# (and the runner one at most every HEARTBEAT_S during a run), and a stop record when
# its manifest cell is reached (SESSIONS.ndjson, carried into every later session like
# WITHDRAWN.ndjson). Tier K usage = the sum over sessions of stop minus start, DRY
# sessions included; a session with no stop record (a cell failed, or the session was
# killed) is charged up to its last heartbeat, never its planned hours. The budget is
# roster.json `tier_k_gpu_hours`, written at waveB-prereg-K. When usage reaches it, no
# further Tier K session starts and the runner issues no Tier K benchmark call; that
# is the trigger "quota_exhausted". A benchmark session's deadline is
# session_deadline(): its own start plus the hours left, less SESSION_RESERVE_S, so
# the meter cannot pass the budget.
SESSIONS_FILE = "SESSIONS.ndjson"


def open_session(out_dir: Path, tier: str, kind: str, planned_hours: float, t0: Optional[float] = None,
                 session_id: Optional[str] = None) -> str:
    if kind not in ("DRY", "RUN"):
        raise ValueError("kind is DRY or RUN")
    t0 = time.time() if t0 is None else t0
    sid = session_id or f"{tier}-{kind}-{int(t0)}-{os.getpid()}"
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    _append_jsonl({"event": "start", "session_id": sid, "tier": tier, "kind": kind,
                   "planned_hours": float(planned_hours),
                   "ts": datetime.fromtimestamp(t0, timezone.utc).isoformat()}, Path(out_dir) / SESSIONS_FILE)
    return sid


def heartbeat(out_dir: Path, session_id: Optional[str], t: Optional[float] = None) -> None:
    """Round 6, K2: a meter record; a session without a stop record is charged up to its
    last heartbeat. No-op without a session id (laptop runs have no meter)."""
    if not session_id:
        return
    t = time.time() if t is None else t
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    _append_jsonl({"event": "heartbeat", "session_id": session_id,
                   "ts": datetime.fromtimestamp(t, timezone.utc).isoformat()}, Path(out_dir) / SESSIONS_FILE)


def close_session(out_dir: Path, session_id: str, t1: Optional[float] = None) -> None:
    """The stop record, written once (idempotent: a second call for the session is a no-op)."""
    if any(r.get("event") == "stop" and r.get("session_id") == session_id
           for r in _read_ndjson([Path(out_dir)], SESSIONS_FILE)):
        return
    t1 = time.time() if t1 is None else t1
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    _append_jsonl({"event": "stop", "session_id": session_id,
                   "ts": datetime.fromtimestamp(t1, timezone.utc).isoformat()}, Path(out_dir) / SESSIONS_FILE)


def merge_sessions(out_dir: Path, prior_dirs: Iterable[Path]) -> int:
    return _merge_ndjson(out_dir, prior_dirs, SESSIONS_FILE,
                         lambda r: (r.get("session_id"), r.get("event"), r.get("ts")))


def session_deadline(t0: float, session_hours: float, remaining_hours: Optional[float] = None) -> float:
    """Round 6, K3: the epoch at which a session issues its last call. Counted from the
    session's own start t0 (the meter's start record), not from the time of the call:
    t0 + session_hours, and for a metered session at most t0 + remaining_hours less
    SESSION_RESERVE_S (one call and one health probe at their worst, and the manifest),
    so stop minus start cannot exceed the hours left."""
    d = t0 + float(session_hours) * 3600
    if remaining_hours is not None:
        d = min(d, t0 + float(remaining_hours) * 3600 - SESSION_RESERVE_S)
    return d


def gpu_hours_used(dirs: Iterable[Path], tier: str = "K", exclude: Iterable[str] = ()) -> dict:
    """The meter: per session, stop minus start; with no stop record, the last
    heartbeat minus start (0 with no heartbeat either)."""
    exclude = set(exclude)
    starts, stops, beats = {}, {}, {}
    for r in _read_ndjson([Path(d) for d in dirs or ()], SESSIONS_FILE):
        if r.get("event") == "start" and r.get("tier") == tier:
            starts.setdefault(r["session_id"], r)
        elif r.get("event") == "stop":
            stops.setdefault(r["session_id"], r)
        elif r.get("event") == "heartbeat":
            t = datetime.fromisoformat(r["ts"])
            if r["session_id"] not in beats or t > beats[r["session_id"]]:
                beats[r["session_id"]] = t
    used, kinds, per = 0.0, Counter(), {}
    for sid, st in sorted(starts.items()):
        if sid in exclude:
            continue
        if sid in stops:
            h = (datetime.fromisoformat(stops[sid]["ts"]) - datetime.fromisoformat(st["ts"])).total_seconds() / 3600
            basis = "stop - start"
        elif sid in beats:
            h = max(0.0, (beats[sid] - datetime.fromisoformat(st["ts"])).total_seconds() / 3600)
            basis = "no stop record: last heartbeat - start"
        else:
            h, basis = 0.0, "no stop record and no heartbeat: 0"
        per[sid] = {"kind": st["kind"], "hours": round(h, 4), "basis": basis}
        used += h
        kinds[st["kind"]] += 1
    return {"tier": tier, "hours_used": used, "sessions": per, "n_dry_sessions": kinds["DRY"],
            "n_run_sessions": kinds["RUN"]}


def tier_k_budget() -> Optional[float]:
    v = ROSTER.get("tier_k_gpu_hours")
    return None if v is None else float(v)


def quota_state(dirs: Iterable[Path], exclude: Iterable[str] = ()) -> dict:
    m = gpu_hours_used(dirs, "K", exclude)
    b = tier_k_budget()
    m.update(budget_hours=b, remaining_hours=None if b is None else b - m["hours_used"],
             exhausted=b is not None and m["hours_used"] >= b)
    return m


def session_refusal(remaining_hours: Optional[float]) -> Optional[str]:
    """Round 7: the message that refuses a RUN session whose hours left cannot cover
    SESSION_RESERVE_S plus about 30 minutes of setup (install, pull, warm-up), else None.
    Checked before anything metered is recorded."""
    if remaining_hours is None:
        return None
    need = SESSION_RESERVE_S + SESSION_SETUP_S
    if remaining_hours * 3600 < need:
        return (f"Tier K GPU hours left ({remaining_hours:.2f} h) are below the session reserve plus setup "
                f"({need / 3600:.2f} h): this RUN session is refused and nothing metered is recorded")
    return None


def assert_quota(dirs: Iterable[Path], session_id: Optional[str] = None) -> dict:
    """Refuse a Tier K benchmark call without a budget, without a logged DRY session,
    or once the meter (earlier sessions; this one is bounded by its deadline) has
    reached the budget."""
    st = quota_state(dirs, exclude=[session_id] if session_id else ())
    if st["budget_hours"] is None:
        raise RuntimeError("roster.json tier_k_gpu_hours is not set (written at waveB-prereg-K); no Tier K "
                           "benchmark call")
    if st["n_dry_sessions"] < 1:
        raise RuntimeError("the GPU-hour meter holds no DRY session (SESSIONS.ndjson): attach the DRY output; "
                           "the meter counts DRY sessions")
    if st["exhausted"]:
        raise RuntimeError(f"Tier K GPU hours used up: {st['hours_used']:.2f} h of {st['budget_hours']} h "
                           "(quota_exhausted); no further Tier K call")
    return st


# ---- the pre-registration tag is public before any benchmark call (round 5, H5) ----
PUBLIC_REPO = "rohithreddybc/judgeSense"
PREREG_TAGS = {"L": ("waveB-prereg", "waveB-prereg-K"), "K": ("waveB-prereg-K",)}
_TAG_CACHE: Dict[str, Optional[str]] = {}


def _github_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "judgesense-waveb-runner",
                                               "Accept": "application/vnd.github+json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode())


def public_tag_commit(tag: str) -> Optional[str]:
    """The commit a tag of the public repository points to, read from GitHub (git
    ls-remote on the public URL, or the GitHub API where git is absent); None if the
    tag is not public or GitHub cannot be reached."""
    if tag in _TAG_CACHE:
        return _TAG_CACHE[tag]
    sha = None
    try:
        r = subprocess.run(["git", "ls-remote", "--tags", f"https://github.com/{PUBLIC_REPO}.git",
                            f"refs/tags/{tag}", f"refs/tags/{tag}^{{}}"], capture_output=True, text=True,
                           timeout=60, env=dict(os.environ, GIT_TERMINAL_PROMPT="0"))
        refs = dict(reversed(line.split("\t")) for line in r.stdout.splitlines() if "\t" in line)
        sha = refs.get(f"refs/tags/{tag}^{{}}") or refs.get(f"refs/tags/{tag}")
    except Exception:  # noqa: BLE001  (no git: Kaggle)
        try:
            obj = _github_json(f"https://api.github.com/repos/{PUBLIC_REPO}/git/ref/tags/{tag}")["object"]
            while obj.get("type") == "tag":
                obj = _github_json(obj["url"])["object"]
            sha = obj.get("sha")
        except Exception:  # noqa: BLE001
            sha = None
    if sha:
        _TAG_CACHE[tag] = sha           # a failed lookup is not cached
    return sha


def public_file_sha(commit: str, rel: str) -> Optional[str]:
    """sha256 (LF-normalised) of a file of the public repository at a commit; None if unreachable."""
    try:
        req = urllib.request.Request(f"https://raw.githubusercontent.com/{PUBLIC_REPO}/{commit}/{rel}",
                                     headers={"User-Agent": "judgesense-waveb-runner"})
        with urllib.request.urlopen(req, timeout=30) as r:
            return hashlib.sha256(r.read().replace(b"\r\n", b"\n")).hexdigest()
    except Exception:  # noqa: BLE001
        return None


def assert_prereg_tag(tier: str, commit: Optional[str], has_git: bool = True) -> str:
    """Refuse a benchmark call unless the commit it runs from carries the tier's
    pre-registration tag in the public repository (Tier L: waveB-prereg, or the later
    waveB-prereg-K, which changes Tier K roster entries only; Tier K: waveB-prereg-K).
    Without git (Kaggle) the uploaded hashes.json must also equal the one in the
    public repository at that commit."""
    for tag in PREREG_TAGS[tier]:
        if commit and public_tag_commit(tag) == commit:
            if not has_git and public_file_sha(commit, "docs/wave_b/hashes.json") != _sha_text(HASHES_PATH):
                raise RuntimeError("the uploaded docs/wave_b/hashes.json is not the one of the public tagged "
                                   "commit; no benchmark call")
            return tag
    raise RuntimeError(f"commit {str(commit)[:12]} does not carry {' or '.join(PREREG_TAGS[tier])} in the public "
                       f"repository github.com/{PUBLIC_REPO} (or GitHub is unreachable); no benchmark call "
                       "precedes the public tag")


# ---- run closure (decision G3, round 4) ------------------------------------
# Only the owner or a pre-registered mechanical trigger stops the run. Closing it
# writes RUN_CLOSED.json into the raw directory; the analysis entry point refuses
# confirmatory outputs without it, and no benchmark call is issued once it exists.
RUN_CLOSED_FILE = "RUN_CLOSED.json"
STOP_REASONS = ("stop_instant", "quota_exhausted", "every_step_complete", "owner")


def import_output(raw_dir: Path, src_dirs: Iterable[Path]) -> dict:
    """Copy a tier's final session output (Kaggle `waveb_raw/`) into the raw directory
    before the run is closed: every call row (deduplicated on call key and time),
    WITHDRAWN.ndjson, SESSIONS.ndjson and SERVE_FAILURES.ndjson (round 5). Benchmark
    rows only; nothing is rewritten."""
    src_dirs = [Path(d) for d in src_dirs]
    rows = merge_all_prior(Path(raw_dir), src_dirs, real=True)
    return {"rows": rows, "sessions": merge_sessions(Path(raw_dir), src_dirs),
            "withdrawn": sorted(withdrawn_judges([Path(raw_dir)]))}


def _validate_stop_reason(tier: str, reason: str, raw_dir: Path) -> dict:
    """Round 5 (m5, H1): each reason is checked against the logs in the raw directory."""
    if reason == "stop_instant":
        if time.time() < STOP_EPOCH:
            raise ValueError(f"stop reason 'stop_instant' before the stop instant {STOP_DATE}")
        return {}
    if reason == "quota_exhausted":
        if tier != "K":
            raise ValueError("quota_exhausted is a Tier K reason (Tier L is not limited by hours)")
        st = quota_state([raw_dir])
        if not st["exhausted"]:
            raise ValueError(f"quota_exhausted, but the meter reads {st['hours_used']:.2f} h of "
                             f"{st['budget_hours']} h (SESSIONS.ndjson in {raw_dir}; import the Kaggle output first)")
        return {"meter": st}
    from src import waveb_analysis as A       # the stop point, counted as the run-order gate counts
    records, rep = A.load_calls(sorted(Path(raw_dir).glob("*.jsonl")))
    prog = A.run_progress(records, error_only=rep["error_only"], withdrawn=withdrawn_judges([raw_dir]),
                          overflow=rep["overflow"])[tier]
    if reason == "every_step_complete" and prog["stop_point"] != "every step complete":
        raise ValueError(f"every_step_complete, but tier {tier} stops at {prog['stop_point']}")
    if reason == "owner":   # round 6, K5: an exploratory-only step (L4, U7) may be stopped inside
        partial = [n for n, st in prog["steps"].items() if 0 < st["finished"] < st["planned"]
                   and n not in EXPLORATORY_ONLY_STEPS.get(tier, ())]
        if partial:
            raise ValueError(f"an owner's stop takes effect at a step boundary; tier {tier} has a step started "
                             f"and not finished: {partial}")
    return {"stop_point": prog["stop_point"]}


def close_run(raw_dir: Path, reasons: Dict[str, str], note: str = "") -> dict:
    """Write the run-closed marker. reasons: tier -> one of STOP_REASONS, for both tiers.
    Each reason is checked against the logs (round 5): quota_exhausted needs the GPU-hour
    meter at the budget (Tier K only); every_step_complete needs the tier's stop point to
    be "every step complete"; owner needs every started step finished (a step boundary)."""
    if set(reasons) != {"K", "L"} or any(v not in STOP_REASONS for v in reasons.values()):
        raise ValueError(f"a stop reason from {STOP_REASONS} is needed for both tiers K and L")
    p = Path(raw_dir) / RUN_CLOSED_FILE
    if p.exists():
        raise RuntimeError(f"{p} exists: the run is already closed")
    checks = {t: _validate_stop_reason(t, r, Path(raw_dir)) for t, r in sorted(reasons.items())}
    rec = {"closed_utc": datetime.now(timezone.utc).isoformat(), "stop_reasons": dict(reasons), "note": note,
           "after_stop_instant": time.time() >= STOP_EPOCH, "withdrawn": withdrawn_judges([raw_dir]),
           "checks": checks}
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(rec, indent=1, sort_keys=True, default=str) + "\n", encoding="utf-8")
    return rec


def run_closed(dirs: Iterable[Path]) -> Optional[dict]:
    for d in dirs or ():
        p = Path(d) / RUN_CLOSED_FILE
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
    return None


def assert_server(meta: dict, sys_prompt: str) -> None:
    """Pinned server version (every run) and, for the no-system cells, no Modelfile
    SYSTEM default that the server would insert in place of the missing message."""
    if meta.get("server_version") != OLLAMA_VERSION:
        raise RuntimeError(f"Ollama server version {meta.get('server_version')!r} is not the pinned "
                           f"{OLLAMA_VERSION}; disable auto-update and install {OLLAMA_VERSION}")
    if sys_prompt == "none" and not meta.get("modelfile_system_empty", False):
        raise RuntimeError("the model's Modelfile defines a SYSTEM prompt; the no-system cell would not "
                           "be system-free")


def _steps_of(tier: str, cls: str, arm: str) -> List[int]:
    """Indices of the run-order steps that hold this (class, arm): one step, except
    the thinking study, which is in K3a and K3b."""
    steps = RUN_ORDER[tier]
    hits = [i for i, (_, c, arms) in enumerate(steps) if arm in arms and c in ("*", cls)]
    if not hits:
        raise ValueError(f"{tier}: no step for class {cls} arm {arm}")
    return hits if arm == "TS" else hits[:1]


def _request_step(tier: str, cls: str, arm: str, block_range: Optional[Tuple[int, int]] = None) -> int:
    """The step a requested run belongs to. A thinking-study run belongs to the step
    whose item range holds its first block; it may not cross the K3a/K3b boundary."""
    idx = _steps_of(tier, cls, arm)
    if arm != "TS" or len(idx) == 1:
        return idx[0]
    lo, hi = block_range or (0, TS_ITEMS)
    for i in idx:
        s_lo, s_hi = TS_STEP_BLOCKS[RUN_ORDER[tier][i][0]]
        if s_lo <= lo < s_hi:
            if hi > s_hi:
                raise ValueError(f"thinking-study blocks {lo}..{hi} cross the boundary at {s_hi} "
                                 f"between {RUN_ORDER[tier][i][0]} and the next step; run them separately")
            return i
    raise ValueError(f"thinking-study blocks {lo}..{hi} are outside 0..{TS_ITEMS}")


def step_cells(tier: str, judges: Optional[dict] = None, all_candidates: bool = False,
               withdrawn: Iterable[str] = ()) -> List[tuple]:
    """Every planned cell of the tier in run order: (step index, step name, judge,
    cell, block range or None). Admitted judges only (every judge with arms when
    all_candidates, for the DRY projection before the tag). A judge whose thinking
    study is not testable plans no thinking-study cell (decision E1); a withdrawn
    judge (decision G1) plans nothing."""
    judges = judges if judges is not None else all_judges()
    steps = RUN_ORDER[tier]
    withdrawn = set(withdrawn)
    out = []
    for name, sp in sorted(judges.items()):
        if sp["tier"] != tier or not (sp.get("admitted") or all_candidates) or name in withdrawn:
            continue
        for a in sp.get("arms", ()):
            if a == "TS" and not ts_testable(sp):
                continue
            for i in _steps_of(tier, sp["cls"], a):
                br = TS_STEP_BLOCKS.get(steps[i][0]) if a == "TS" else None
                for c in cells_for(sp, a):
                    out.append((i, steps[i][0], name, c, br))
    return sorted(out, key=lambda x: (x[0], x[2], x[3]["condition"]))


def _keys_by_file(dirs: Iterable[Path], success_only: bool = False) -> Dict[str, set]:
    seen: Dict[str, set] = {}
    for d in dirs:
        for p in sorted(Path(d).glob("*.jsonl")):
            for rec in _load_jsonl(p):
                if "call_key" not in rec or (success_only and rec.get("error") is not None):
                    continue
                seen.setdefault(p.name, set()).add(rec["call_key"])
    return seen


def assert_order(tier: str, judge: str, arm: str, dirs: Iterable[Path], judges: Optional[dict] = None,
                 block_range: Optional[Tuple[int, int]] = None) -> None:
    """Run order (decisions D5 and E1): refuse a step while an earlier step of the tier is incomplete.

    Complete = every admitted judge of the tier that has a cell in an earlier step
    has at least one record (success or error row) for every planned call key of
    that cell, in the given directories. A judge whose thinking study is not
    testable plans no thinking-study call and so never gates a later step; nor does
    a judge withdrawn on digest drift (decision G1)."""
    judges = judges if judges is not None else all_judges()
    spec = judges[judge]
    mine = _request_step(tier, spec["cls"], arm, block_range)
    dirs = [Path(d) for d in dirs]
    keys_seen = _keys_by_file(dirs)
    missing = []
    cache: Dict[tuple, list] = {}
    for i, _, name, c, br in step_cells(tier, judges, withdrawn=withdrawn_judges(dirs)):
        if i >= mine:
            continue
        want = {call_key(x, c["condition"]) for x in _planned_cached(cache, judges[name], c["design"], br)}
        have = keys_seen.get(out_path(name, c["design"], c["condition"], Path(".")).name, set())
        if not want <= have:
            missing.append(f"{name} {c['arm']} {c['condition']}: {len(want - have)} calls")
    if missing:
        raise RuntimeError(f"run order: step {RUN_ORDER[tier][mine][0]} waits for earlier steps: "
                           + "; ".join(missing[:8]))


def _planned_cached(cache: Dict[tuple, list], spec: dict, design: str, br) -> list:
    """planned_calls, enumerated once per (design, block range, testable) within one check."""
    k = (design, br, ts_testable(spec))
    if k not in cache:
        cache[k] = list(planned_calls(spec, design, br))
    return cache[k]


def _think_kind(cond: str) -> str:
    th = parse_condition(cond)[1]
    return "on" if th == "on" else ("effort" if th in ("low", "medium", "high") else "off")


def _measured_seconds(dirs: Iterable[Path]) -> Dict[tuple, List[float]]:
    """(judge, condition, "TS" or "S") -> latency in seconds of successful calls,
    benchmark or dry-run rows, deduplicated on (judge, call key, ts)."""
    lat: Dict[tuple, List[float]] = {}
    seen = set()
    for d in dirs:
        for p in sorted(Path(d).glob("*.jsonl")):
            for rec in _load_jsonl(p):
                if (rec.get("error") is not None or not rec.get("latency_ms") or "condition" not in rec
                        or "call_key" not in rec):
                    continue
                k = (rec.get("judge"), rec["call_key"], rec.get("ts"))
                if k in seen:
                    continue
                seen.add(k)
                kind = "TS" if rec.get("design") in TS_DESIGNS else "S"
                lat.setdefault((rec.get("judge"), rec["condition"], kind), []).append(rec["latency_ms"] / 1000)
    return lat


def project_plan(tier: str, dirs: Iterable[Path], judges: Optional[dict] = None,
                 throughput_dirs: Iterable[Path] = (), all_candidates: bool = False, note: str = "") -> dict:
    """Per-step GPU-hour projection from measured throughput (decision E1).

    Remaining calls per cell = planned calls without a successful record in `dirs`.
    Seconds per call = the mean logged latency of that (judge, condition) over
    `dirs` and `throughput_dirs` (dry-run rows included) once at least
    MIN_MEASURED_CALLS calls are measured (200 for thinking-on cells), else the
    pre-registered ASSUMED_S_PER_CALL, and the basis is printed. Wall hours per
    step: split judges run alone; one-GPU judges two at a time. Session overhead is
    not included. The projection informs; it changes no plan and triggers no cut."""
    judges = judges if judges is not None else all_judges()
    dirs = [Path(d) for d in dirs]
    done = _keys_by_file(dirs, success_only=True)
    lat = _measured_seconds(list(dirs) + [Path(d) for d in throughput_dirs])
    steps: Dict[str, dict] = {}
    cache: Dict[tuple, list] = {}
    for i, sname, name, c, br in step_cells(tier, judges, all_candidates, withdrawn=withdrawn_judges(dirs)):
        cond, kind = c["condition"], _think_kind(c["condition"])
        planned = {call_key(x, cond) for x in _planned_cached(cache, judges[name], c["design"], br)}
        have = done.get(out_path(name, c["design"], cond, Path(".")).name, set())
        rem = len(planned - have)
        xs = lat.get((name, cond, "TS" if c["design"] in TS_DESIGNS else "S"), [])
        if len(xs) >= MIN_MEASURED_CALLS[kind]:
            s, basis = sum(xs) / len(xs), f"measured ({len(xs)} calls)"
        else:
            s, basis = ASSUMED_S_PER_CALL[kind], f"assumed ({len(xs)} measured calls)"
        st = steps.setdefault(sname, {"index": i, "judges": {}, "cells": []})
        st["cells"].append({"judge": name, "condition": cond, "planned": len(planned), "remaining": rem,
                            "s_per_call": round(s, 3), "basis": basis, "hours": round(rem * s / 3600, 3)})
        j = st["judges"].setdefault(name, {"hours": 0.0, "placement": judges[name].get("placement")})
        j["hours"] += rem * s / 3600
    cum = 0.0
    for sname, st in sorted(steps.items(), key=lambda kv: kv[1]["index"]):
        split = sum(v["hours"] for v in st["judges"].values() if v["placement"] == "split")
        one = [v["hours"] for v in st["judges"].values() if v["placement"] != "split"]
        st["hours_serial"] = round(sum(v["hours"] for v in st["judges"].values()), 3)
        st["hours_wall_two_servers"] = round(split + (max(max(one), sum(one) / 2) if one else 0.0), 3)
        cum += st["hours_wall_two_servers"]
        st["cumulative_wall_hours"] = round(cum, 3)
        for v in st["judges"].values():
            v["hours"] = round(v["hours"], 3)
    return {"tier": tier, "logged_utc": datetime.now(timezone.utc).isoformat(), "note": note,
            "stop_instant": STOP_DATE, "steps": steps,
            "rule": "informative only: a cut is 'stop issuing'; whatever does not fit is cut from the end "
                    "of the run order"}


def write_projection(out_dir: Path, proj: dict) -> Path:
    """Append one projection line to <out_dir>/PROJECTION_<tier>.ndjson (not *.jsonl,
    so no call-log reader or dry-run check ever reads it)."""
    p = Path(out_dir) / f"PROJECTION_{proj['tier']}.ndjson"
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8") as f:
        f.write(json.dumps(proj, sort_keys=True) + "\n")
    return p


def ts_rule_judges() -> Tuple[str, ...]:
    """The judges the DRY rule is applied to: TS_JUDGES and every second-family thinking
    judge whose thinking study is switched on (U7; round 6, code review)."""
    return TS_JUDGES + tuple(j for j in TS_SECOND_FAMILY if ts_enabled(judge_spec(j)))


def ts_dry_rule(dry_dir: Path, judges: Optional[Iterable[str]] = None) -> dict:
    """The pre-registered DRY rule for the thinking study (decisions E2 and G7), read
    from the thinking-on DRYTS cells only (both pooled, 320 call keys per judge):

      * cap-hit rate: per call key, its first successful record ended at the cap, or
        it has no successful record and an error row whose every attempt timed out
        (counted as a hit, which only makes the rule stricter); keys that only
        failed otherwise are not counted;
      * trace share: the share of call keys whose first successful record carries a
        reasoning trace (trace_produced), i.e. whether think=true is honoured.

    ts_testable is false if the cap-hit rate is TS_UNTESTABLE_CAP_RATE or more, if
    the trace share is below TS_MIN_TRACE_SHARE, or if no call returned. `judges`
    defaults to ts_rule_judges()."""
    out = {}
    for j in (ts_rule_judges() if judges is None else judges):
        first: Dict[str, dict] = {}
        timed_out: set = set()
        for p in sorted(Path(dry_dir).glob(f"{j}__DRYTS__T0__thinkon__sys*.jsonl")):
            for rec in _load_jsonl(p):
                k = (p.name, rec.get("call_key"))
                if rec.get("error") is None:
                    first.setdefault(k, rec)
                elif rec.get("timeout_exhausted"):
                    timed_out.add(k)
        timed_out -= set(first)
        n_ok = len(first)
        n = n_ok + len(timed_out)
        hit = sum(bool(r.get("truncated")) for r in first.values()) + len(timed_out)
        trace = sum(bool(r.get("trace_produced")) for r in first.values())
        rate = hit / n if n else None
        share = trace / n_ok if n_ok else None
        out[j] = {"thinking_on_calls": n, "returned": n_ok, "cap_hits": hit, "cap_hit_rate": rate,
                  "trace_calls": trace, "trace_share": share,
                  "ts_testable": bool(n_ok) and rate < TS_UNTESTABLE_CAP_RATE and share >= TS_MIN_TRACE_SHARE,
                  "rule": (f"ts_testable false if the cap-hit rate is at least {TS_UNTESTABLE_CAP_RATE} or the "
                           f"thinking-on trace share is below {TS_MIN_TRACE_SHARE}")}
    return out


# --------------------------------------------------------------------------- #
# Decoding                                                                    #
# --------------------------------------------------------------------------- #


def ts_enabled(spec: dict) -> bool:
    """False for a thinking-study judge switched off in the roster (U7, `ts_enabled: false`)."""
    return spec.get("ts_enabled") is not False


def ts_testable(spec: dict) -> bool:
    """False if the pre-registered DRY rule (ts_dry_rule) set it false at the tag, or if
    the judge's thinking study is switched off in the roster (U7): either way it plans
    no thinking-study call and never gates a later step."""
    return spec.get("ts_testable") is not False and ts_enabled(spec)


def planned_calls(spec: dict, design: str, block_range: Optional[Tuple[int, int]] = None) -> Iterator[dict]:
    """Every planned call of a judge in a benchmark design. REL500: the blocks of
    `block_range` (default all TS_ITEMS) of the seeded order, and none at all for a
    judge whose thinking study is not testable (decision E1)."""
    if design == "REL500":
        if not ts_testable(spec):
            return iter(())
        return iter_calls(design, block_range=block_range or (0, TS_ITEMS))
    return iter_calls(design)


def thinking_on(think) -> bool:
    return think is True or isinstance(think, str)


def budget_for(spec: dict, design: str, think) -> dict:
    """Output and context budget of a cell. The thinking study uses one fixed budget
    in all four cells (decision E2); no roster value can change any budget."""
    for k in ("budget_ts", "budget_reasoning"):
        if spec.get(k) is not None:
            raise ValueError(f"{k} {spec[k]}: budgets are fixed in src/waveb.py; there is no raise")
    if design in TS_DESIGNS:
        return dict(BUDGET_TS)
    if thinking_on(think) or spec.get("reasoning"):
        return dict(BUDGET_REASONING)
    return dict(BUDGET_OFF)


def sampler(temperature: float, seed: int, think=False, budget: Optional[dict] = None) -> dict:
    """Every sampler field Ollama 0.40.22 accepts per request, sent explicitly.

    `mirostat` is not an option of Ollama 0.40.22 (api/types.go Options; the
    server logs "invalid option provided" and drops it); llama-server's default
    mirostat 0 (llama.cpp b13085 common/common.h) applies and is not sent."""
    b = budget or (BUDGET_REASONING if thinking_on(think) else BUDGET_OFF)
    s = {"temperature": float(temperature), "top_p": 1.0,
         "top_k": TOP_K_GREEDY if float(temperature) == 0 else TOP_K_OPEN, "min_p": 0.0,
         "typical_p": 1.0, "repeat_penalty": 1.0, "repeat_last_n": 0,
         "presence_penalty": 0.0, "frequency_penalty": 0.0,
         "seed": int(seed), "num_ctx": b["num_ctx"], "num_predict": b["num_predict"]}
    assert_budget_fits(s)
    return s


def decoding_options(temperature: float, seed: int, think=False, **_ignored) -> dict:
    """Backward-compatible name for sampler()."""
    return sampler(temperature, seed, think)


def assert_budget_fits(s: dict) -> None:
    if MAX_PROMPT_TOKENS + s["num_predict"] > s["num_ctx"]:
        raise ValueError(f"prompt ({MAX_PROMPT_TOKENS}) + output budget ({s['num_predict']}) "
                         f"exceeds context {s['num_ctx']}")


def timeout_for(think, reasoning: bool, design: str = "S120") -> int:
    if design in TS_DESIGNS:
        return TIMEOUT_TS_S
    return TIMEOUT_THINK_S if (thinking_on(think) or reasoning) else TIMEOUT_OFF_S


def call_seed(base_seed: int, key: str, fresh: bool) -> int:
    """Fixed seed for the temperature-0 cells; a fresh per-call seed above 0."""
    if not fresh:
        return base_seed
    return int(hashlib.sha256(f"{base_seed}|{key}".encode()).hexdigest()[:8], 16) % (2 ** 31)


def resolve_think(spec: dict, think):
    """Validate the requested thinking setting against the model's switch."""
    sw = spec.get("think_switch")
    if sw is None:
        if think is not None:
            raise ValueError("model has no thinking switch: use think=None (--think na)")
        return None
    if sw == "effort":
        if think not in ("low", "medium", "high"):
            raise ValueError("reasoning model: think must be a reasoning effort (low/medium/high)")
        return think
    if not isinstance(think, bool):
        raise ValueError("model has a thinking switch: think must be True or False")
    if think and "TS" not in spec.get("arms", ()):
        raise ValueError("model is not in the thinking study (no TS arm)")
    if think and not ts_enabled(spec):
        raise ValueError("the thinking study of this judge is switched off in roster.json (ts_enabled false, U7)")
    return think


# --------------------------------------------------------------------------- #
# Ollama provider                                                             #
# --------------------------------------------------------------------------- #

OLLAMA_URL = os.environ.get("OLLAMA_HOST_URL", "http://127.0.0.1:11434")


def _post(path: str, body: dict, timeout: int = TIMEOUT_OFF_S, url: Optional[str] = None) -> dict:
    req = urllib.request.Request((url or OLLAMA_URL) + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def _get(url: str, timeout: int = 30) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read().decode())


def ollama_digest(tag: str, url: Optional[str] = None) -> Optional[str]:
    for m in _get((url or OLLAMA_URL) + "/api/tags").get("models", []):
        if m.get("name") == tag or m.get("model") == tag:
            return m.get("digest")
    return None


def _gpu_name() -> str:
    try:
        return subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True,
                              timeout=20).stdout.strip() or "unknown"
    except Exception:  # noqa: BLE001
        return "unknown"


def ollama_server_meta(tag: str, url: Optional[str] = None) -> dict:
    """Logged on every row: server version, GPU, chat-template, parameter and
    Modelfile SYSTEM hashes, and the server-side environment the runner can see."""
    meta = {"server_version": None, "gpu": _gpu_name(), "chat_template": None, "chat_template_sha256": None,
            "model_params_sha256": None, "model_params": None, "modelfile_system_sha256": None,
            "modelfile_system_empty": None,
            "ollama_num_parallel_env": os.environ.get("OLLAMA_NUM_PARALLEL"),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "ollama_url": url or OLLAMA_URL}
    try:
        meta["server_version"] = _get((url or OLLAMA_URL) + "/api/version").get("version")
        show = _post("/api/show", {"model": tag}, timeout=60, url=url)
        meta["chat_template"] = show.get("template") or ""          # DRY manifest only, not per row
        meta["chat_template_sha256"] = prompt_hash(meta["chat_template"])
        meta["model_params"] = show.get("parameters") or ""
        meta["model_params_sha256"] = prompt_hash(meta["model_params"])
        system = show.get("system") or ""
        meta["modelfile_system_sha256"] = prompt_hash(system)
        meta["modelfile_system_empty"] = not system.strip()
    except Exception as exc:  # noqa: BLE001
        meta["server_meta_error"] = str(exc)[:200]
    return meta


def _transient(exc: BaseException) -> bool:
    """Transport failures only (pre-registration section 5): connection, timeout,
    dropped connection, HTTP 5xx. HTTP 4xx and malformed JSON are not retried."""
    if isinstance(exc, urllib.error.HTTPError):
        return exc.code >= 500
    return isinstance(exc, (urllib.error.URLError, TimeoutError, ConnectionError, socket.timeout,
                            http.client.HTTPException))


def _with_retries(fn):
    """1 + MAX_RETRIES attempts on transport errors. Returns (result, attempts).

    On a final failure the exception carries `waveb_attempt_timeouts`, one flag per
    attempt, so a call is marked timeout_exhausted only if EVERY attempt timed out."""
    kinds: List[bool] = []
    for attempt in range(1, MAX_RETRIES + 2):
        try:
            return fn(), attempt
        except Exception as exc:  # noqa: BLE001
            kinds.append(_is_timeout(exc))
            if attempt == MAX_RETRIES + 1 or not _transient(exc):
                try:
                    exc.waveb_attempt_timeouts = list(kinds)
                except AttributeError:
                    pass
                raise
            time.sleep(RETRY_SLEEP_S)


def ollama_call(tag: str, prompt: str, options: dict, think, timeout: int = TIMEOUT_OFF_S,
                system: Optional[str] = _SYSTEM_PROMPT, url: Optional[str] = None) -> dict:
    """One chat call. `system=None` sends no system message. Returns raw text plus V10 fields."""
    messages = ([{"role": "system", "content": system}] if system is not None else [])
    messages.append({"role": "user", "content": prompt})
    body = {"model": tag, "stream": False, "options": options, "messages": messages}
    if think is not None:
        body["think"] = think
    t0 = time.time()
    r, attempts = _with_retries(lambda: _post("/api/chat", body, timeout=timeout, url=url))
    msg = r.get("message", {}) or {}
    thinking_text = msg.get("thinking") or ""
    content = (msg.get("content") or "").strip()
    has_trace = trace_fields(thinking_text, content, r.get("eval_count"))
    return {
        "raw": content,
        "model_echoed": r.get("model"),
        "finish_reason": r.get("done_reason"),
        "input_tokens": r.get("prompt_eval_count"),
        "output_tokens": r.get("eval_count"),
        "thinking_chars": len(thinking_text),
        "thinking_honoured": (None if think is None else has_trace["trace_produced"] == thinking_on(think)),
        "latency_ms": int((time.time() - t0) * 1000),
        "load_ms": int((r.get("load_duration") or 0) / 1e6),
        "eval_ms": int((r.get("eval_duration") or 0) / 1e6),
        "prompt_eval_ms": int((r.get("prompt_eval_duration") or 0) / 1e6),
        "attempts": attempts,
        **has_trace,
    }


def health_probe(spec: dict, url: Optional[str] = None) -> dict:
    """Round 6, K1: the fixed server health probe. A non-benchmark prompt
    (HEALTH_PROBE_PROMPT) to the judge's own model at temperature 0 with a short output
    (HEALTH_PROBE_NUM_PREDICT tokens), thinking off where the model has a switch. It
    passes if the server returns a reply at all; the text is not read."""
    opts = sampler(0.0, SEED, False, {"num_ctx": BUDGET_OFF["num_ctx"], "num_predict": HEALTH_PROBE_NUM_PREDICT})
    think = False if spec.get("think_switch") == "flag" else None
    t0 = time.time()
    try:
        ollama_call(spec["tag"], HEALTH_PROBE_PROMPT, opts, think, timeout=HEALTH_PROBE_TIMEOUT_S, url=url)
        return {"ok": True, "error": None, "seconds": round(time.time() - t0, 1)}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:300], "seconds": round(time.time() - t0, 1)}


class ServerFailure(RuntimeError):
    """A failed health probe after consecutive failed calls (round 6, K1)."""


class StallRule:
    """Round 6, K1: separates a per-call failure from a server failure.

    `failed()` is called after every failed call and returns None (go on) or a stop
    dict. Consecutive failed calls are counted by distinct call key; a key known to be
    a persistent per-call failure (its earlier record is an all-attempt timeout) whose
    new failure is again an all-attempt timeout neither adds to nor resets the count; a
    non-timeout error on such a key counts like any other (round 7). When the count reaches STALL_MIN_KEYS the health probe
    runs: if it fails, the stop is a server failure; if it returns, the count restarts
    and the run goes on. Separately, MAX_CONSECUTIVE_ERRORS consecutive non-timeout
    errors stop the run as a plain stop (never a server failure)."""

    def __init__(self, probe, min_keys: int = STALL_MIN_KEYS, max_errors: int = MAX_CONSECUTIVE_ERRORS):
        self.probe, self.min_keys, self.max_errors = probe, min_keys, max_errors
        self.keys: List[str] = []
        self.errors = 0
        self.probes: List[dict] = []

    def ok(self) -> None:
        self.keys, self.errors = [], 0

    def failed(self, key: str, timed_out: bool, persistent: bool = False) -> Optional[dict]:
        if persistent and timed_out:        # round 7: a non-timeout error on a persistent key still counts
            return None
        if key not in self.keys:
            self.keys.append(key)
        if not timed_out:
            self.errors += 1
        if len(self.keys) >= self.min_keys:
            pr = self.probe() if self.probe is not None else {"ok": False, "error": "no health probe available"}
            self.probes.append(pr)
            if not pr.get("ok"):
                return {"server_failure": True, "probe": pr,
                        "msg": (f"{len(self.keys)} consecutive calls failed over {len(self.keys)} distinct keys "
                                f"and the health probe failed ({pr.get('error')}): server failure")}
            self.keys = []
        if self.errors >= self.max_errors:
            return {"server_failure": False, "probe": None,
                    "msg": (f"{self.errors} consecutive calls errored while the health probe returned: "
                            "stopping; not a server failure, the calls are re-issued on resume")}
        return None


TAIL_REPEAT_CHARS = 200


def trace_fields(thinking_text: str, content: str, eval_count: Optional[int]) -> dict:
    """Manipulation-check fields (decision E3), logged on every call.

    trace_produced: the call returned a non-blank reasoning trace (thinking text, or
    text inside a "<think>" block of the content); an empty or whitespace-only
    trace, such as "<think></think>", is no trace (round 4). trace_tokens_est: Ollama returns one generated-token count
    (eval_count) for trace and answer together, so the trace's share is
    apportioned by characters and labelled an estimate; the trace text is logged,
    so exact counts can be taken later with the model's tokenizer (no model call).
    tail_repeat: the last TAIL_REPEAT_CHARS characters of the trace (or of the
    content when there is no trace) occur earlier in it, a coded flag for a
    generation that repeats itself; descriptive only."""
    think_part = thinking_text if (thinking_text or "").strip() else ""
    if not think_part:
        m = re.search(r"<think[^>]*>(.*?)(?:</think>|$)", content, flags=re.DOTALL)
        think_part = m.group(1) if (m and m.group(1).strip()) else ""
    trace = bool(think_part)
    est = None
    if trace and eval_count is not None:
        est = int(round(eval_count * len(think_part) / max(1, len(thinking_text) + len(content))))
    text = think_part or content
    n = TAIL_REPEAT_CHARS
    tail = len(text) >= 2 * n and text[-n:] in text[:-n]
    return {"thinking_text": thinking_text, "trace_produced": trace, "trace_tokens_est": est,
            "tail_repeat": bool(tail)}


# --------------------------------------------------------------------------- #
# Sensitivity parser                                                          #
# --------------------------------------------------------------------------- #

_ANSWER_PREFIX = re.compile(r"^(?:answer|verdict|final answer)\s*[:\-]\s*(.+)$", re.IGNORECASE)


def parse_answer_line(task: str, raw: Optional[str]) -> str:
    """Pre-registered sensitivity parser ("answer-line").

    If the first non-empty line, with markdown emphasis stripped, is a bare
    label (case-insensitive, for every label set), take it. If it is
    "Answer|Verdict|Final answer" followed by ":" or "-", take the label after
    the prefix only if (i) the text after the prefix starts with that label
    followed by a word boundary, and (ii) that text names exactly one label (the
    Wave A _match_label rule; single-letter labels are matched case-sensitively
    there, so an article "a" is never read as A). "A/B", "A or B", "1-5", "4.5"
    and "Yes and no" name two labels and are not resolved here. Anything else
    falls back to the primary parser. It never reads past the first line.
    """
    text = (raw or "").strip()
    if text:
        first = next((ln for ln in text.splitlines() if ln.strip()), "")
        line = re.sub(r"[*_`]", "", first).strip()
        m = _ANSWER_PREFIX.match(line)
        cand = (m.group(1) if m else line).strip().rstrip(".,!;:").strip()
        labels = LABEL_SETS[task]
        single = all(len(lb) == 1 for lb in labels)
        for label in labels:
            if m:
                hit = (re.match(rf"{re.escape(label)}(?![A-Za-z0-9])", cand, 0 if single else re.IGNORECASE)
                       and _match_label(cand, labels) == label)
            else:
                hit = cand.upper() == label.upper()
            if hit:
                return label
    return parse_variant_output(task, raw, "plain")


# --------------------------------------------------------------------------- #
# Log row                                                                     #
# --------------------------------------------------------------------------- #


def build_record(*, key: str, judge: str, provider: str, model_requested: str,
                 digest: Optional[str], quant: Optional[str], c: dict, design: str,
                 res: dict, err: Optional[str], think_req, temperature: float,
                 seed: int, opts: dict, commit: str, dry_run: bool = False,
                 reasoning: bool = False, cond: str = "", git: Optional[dict] = None,
                 meta: Optional[dict] = None, timeout_s: Optional[int] = None,
                 code_sha: Optional[str] = None, sys_prompt: str = "wa",
                 registered_arm: Optional[str] = None, roster_sha: Optional[str] = None,
                 timeout_exhausted: bool = False) -> dict:
    """One call-level log row (V10 schema), shared by every provider.

    `finish_reason` holds Ollama's done_reason; `input_tokens` and `output_tokens`
    are prompt_eval_count and eval_count (decision E2: logged per call)."""
    truncated = (res.get("finish_reason") == "length") if not err else None
    # A reply cut by the output budget is scored UNCLEAR in thinking-on and
    # reasoning calls and in every thinking-study cell (one rule in all four
    # cells, decision D2); other thinking-off calls keep the Wave A rule.
    trunc_unclear = bool(truncated) and (thinking_on(think_req) or reasoning or design in TS_DESIGNS)
    if err:
        p1 = p2 = None  # a failed call is missing, never a disagreement
    elif trunc_unclear:
        p1 = p2 = UNCLEAR
    else:
        p1 = parse_variant_output(c["task"], res["raw"], "plain")
        p2 = parse_answer_line(c["task"], res["raw"])
    git = git or {}
    system_text = SYSTEM_PROMPTS[sys_prompt]
    rec = {
        "call_key": key, "judge": judge, "provider": provider,
        "model_requested": model_requested, "model_echoed": res["model_echoed"],
        "digest": digest, "quant": quant, "reasoning_model": bool(reasoning),
        "task": c["task"], "item_id": c["item_id"], "row_id": c["row_id"],
        "arm": c["arm"], "template": c["template"], "order": c["order"],
        "repeat_index": c["repeat_index"], "design": design, "condition": cond,
        "registered_arm": registered_arm, "system_prompt": sys_prompt,
        "system_prompt_sha256": None if system_text is None else prompt_hash(system_text),
        "dry_run": bool(dry_run),
        "gold_label": c.get("gold_label"), "gold_position": c.get("gold_position"),
        "prompt_hash": prompt_hash(c["prompt"]),
        "raw_text": res["raw"],
        "parsed_label": p1, "parsed_label_answerline": p2,
        "finish_reason": res["finish_reason"], "truncated": truncated,
        "truncation_scored_unclear": trunc_unclear,
        "input_tokens": res["input_tokens"], "output_tokens": res["output_tokens"],
        "context_fits": (None if res["input_tokens"] is None else
                         res["input_tokens"] + opts["num_predict"] <= opts["num_ctx"]),
        "thinking_requested": think_req if think_req is not None else "not_supported",
        "thinking_honoured": res["thinking_honoured"],
        "thinking_chars": res["thinking_chars"],
        "thinking_text": res.get("thinking_text"),
        "trace_produced": res.get("trace_produced"),
        "trace_tokens_est": res.get("trace_tokens_est"),
        "tail_repeat": res.get("tail_repeat"),
        "eval_ms": res.get("eval_ms"), "prompt_eval_ms": res.get("prompt_eval_ms"),
        "timeout_exhausted": bool(timeout_exhausted),
        "temperature": temperature, "seed": seed, "top_p": opts["top_p"], "top_k": opts.get("top_k"),
        "num_ctx": opts.get("num_ctx"), "num_predict": opts["num_predict"],
        "sampler": dict(opts),
        "timeout_s": timeout_s, "attempts": res.get("attempts"),
        "latency_ms": res["latency_ms"], "load_ms": res.get("load_ms"),
        "ts": datetime.now(timezone.utc).isoformat(), "runner_commit": commit,
        "runner_dirty": git.get("dirty"), "code_sha256": code_sha, "roster_sha256": roster_sha,
        "error": err,
    }
    for k, v in (meta or {}).items():
        if k not in ("model_params", "chat_template"):
            rec[k] = v
    return rec


EMPTY_RES = {"raw": "", "model_echoed": None, "finish_reason": None, "input_tokens": None,
             "output_tokens": None, "thinking_chars": None, "thinking_honoured": None,
             "latency_ms": None, "load_ms": None, "attempts": MAX_RETRIES + 1,
             "thinking_text": None, "trace_produced": None, "trace_tokens_est": None, "tail_repeat": None,
             "eval_ms": None, "prompt_eval_ms": None}


def _is_timeout(exc: BaseException) -> bool:
    """One attempt failed by a timeout. A call whose every attempt timed out is an
    error row like any other (decision G5, round 4): never scored as data,
    re-issued on a later resume until the stop instant, missing if it never returns."""
    if isinstance(exc, (TimeoutError, socket.timeout)):
        return True
    if isinstance(exc, urllib.error.URLError) and isinstance(getattr(exc, "reason", None),
                                                             (TimeoutError, socket.timeout)):
        return True
    return "timed out" in str(exc).lower()


# --------------------------------------------------------------------------- #
# Runner                                                                      #
# --------------------------------------------------------------------------- #


def out_path(judge: str, design: str, cond: str, out_dir: Optional[Path] = None) -> Path:
    return Path(out_dir or OUT_DIR) / f"{judge}__{design}__{cond}.jsonl"


def completed_keys(path: Path) -> set:
    """Keys with at least one successful record. A retry never overwrites a done row."""
    if not path.exists():
        return set()
    return {rec["call_key"] for rec in _load_jsonl(path) if rec.get("error") is None}


def merge_prior(path: Path, prior_dirs: Optional[List[Path]], real: bool = False) -> int:
    """Make `path` cumulative: append every record of the same file name in earlier
    sessions' output directories that `path` lacks (row key: call_key + ts).
    For a benchmark run every prior directory must hold benchmark rows only.
    Returns the number of records added. Nothing is rewritten or dropped."""
    path = Path(path)
    have = set()
    if path.exists():
        have = {(r["call_key"], r.get("ts")) for r in _load_jsonl(path)}
    added = 0
    for d in prior_dirs or []:
        p = Path(d) / path.name
        if not p.exists() or p.resolve() == path.resolve():
            continue
        if real:
            assert_no_dryrun_rows(Path(d))
        for rec in _load_jsonl(p):
            k = (rec["call_key"], rec.get("ts"))
            if k in have:
                continue
            _append_jsonl(rec, path)
            have.add(k)
            added += 1
    return added


def merge_all_prior(out_dir: Path, prior_dirs: Optional[List[Path]], real: bool = False) -> int:
    """merge_prior for every *.jsonl name found in the prior directories, so each
    Kaggle version's output holds every earlier file (the order gate reads them)."""
    names = sorted({p.name for d in prior_dirs or [] for p in Path(d).glob("*.jsonl")})
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    merge_withdrawals(Path(out_dir), [Path(d) for d in prior_dirs or []])     # decision G1
    merge_sessions(Path(out_dir), [Path(d) for d in prior_dirs or []])        # round 5, H1
    _merge_ndjson(Path(out_dir), [Path(d) for d in prior_dirs or []], SERVE_FAILURES_FILE,
                  lambda r: (r.get("judge"), r.get("session_id"), r.get("ts")))   # round 5, H4
    return sum(merge_prior(Path(out_dir) / n, prior_dirs, real=real) for n in names)


class _Lock:
    """One process per output file (Wave A had _acquire_cell); also one client per server."""

    def __init__(self, path: Path, suffix: str = ".lock"):
        self.path = Path(str(path) + suffix)

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            raise RuntimeError(f"{self.path} exists: another run holds this lock "
                               "(delete the lock only if no run is alive)") from None
        os.write(fd, str(os.getpid()).encode())
        os.close(fd)
        return self

    def __exit__(self, *exc):
        try:
            self.path.unlink()
        except FileNotFoundError:
            pass


def server_lock_path(url: Optional[str] = None) -> Path:
    """Machine-wide lock per Ollama server: one client at a time, so no two
    requests are ever batched together whatever OLLAMA_NUM_PARALLEL is."""
    tag = re.sub(r"[^A-Za-z0-9]+", "_", (url or OLLAMA_URL))
    return Path(tempfile.gettempdir()) / f"judgesense_waveb_server_{tag}"


def _select(calls: Iterator[dict], limit_per_task: Optional[int],
            items_per_task: Optional[int]) -> Iterator[dict]:
    per_task: Dict[str, int] = {}
    first_items: Dict[str, List[str]] = {}
    for c in calls:
        if items_per_task is not None:
            seen = first_items.setdefault(c["task"], [])
            if c["item_id"] not in seen:
                seen.append(c["item_id"])
            if c["item_id"] not in seen[:items_per_task]:
                continue
        if limit_per_task is not None:
            if per_task.get(c["task"], 0) >= limit_per_task:
                continue
            per_task[c["task"]] = per_task.get(c["task"], 0) + 1
        yield c


def _run(*, judge: str, design: str, temperature: float, think, spec: dict, provider: str,
         model_requested: str, digest: Optional[str], call_fn, out_dir: Optional[Path],
         dry_run: bool, limit_per_task, items_per_task, deadline, allow_dirty: bool,
         attested_commit: Optional[str], meta: dict, prior_dirs, sleep: float = 0.0,
         sys_prompt: str = "wa", block_range: Optional[Tuple[int, int]] = None,
         order_dirs: Optional[List[Path]] = None, server_url: Optional[str] = None,
         throughput_dirs: Optional[List[Path]] = None, session_id: Optional[str] = None,
         only_keys: Optional[Iterable[str]] = None, probe_fn=None,
         stall: Optional[StallRule] = None, exclude_keys: Optional[Iterable[str]] = None) -> dict:
    if design not in DESIGNS:
        raise ValueError(f"design must be one of {DESIGNS}")
    is_dry = (dry_run or design in DRY_DESIGNS or limit_per_task is not None
              or items_per_task is not None)
    if out_dir is None:
        out_dir = DRYRUN_DIR if is_dry else OUT_DIR
    out_dir = Path(out_dir)
    if is_dry and out_dir.resolve() == OUT_DIR.resolve():
        raise RuntimeError("dry-run output cannot go to the benchmark directory "
                           f"{OUT_DIR}; it goes to {DRYRUN_DIR}")
    g = preflight(real=not is_dry, out_dir=out_dir, allow_dirty=allow_dirty,
                  attested_commit=attested_commit)
    think = resolve_think(spec, think)
    arm = resolve_cell(spec, design, temperature, think, sys_prompt)
    if design in TS_DESIGNS and not ts_enabled(spec):
        raise RuntimeError(f"{judge}: its thinking study is switched off in roster.json (ts_enabled false, U7); "
                           "no thinking-study call, dry or benchmark")
    gate_dirs = [out_dir] + list(order_dirs or []) + list(prior_dirs or [])
    if not is_dry:
        if run_closed(gate_dirs):
            raise RuntimeError("the run is closed (RUN_CLOSED.json); no benchmark call is issued")
        assert_prereg_tag(spec["tier"], g["commit"], has_git=g.get("waveb_in_commit") is not None)  # round 5, H5
        if spec["tier"] == "K":
            assert_quota(gate_dirs + [Path(d) for d in throughput_dirs or ()], session_id)       # round 5, H1
        if not spec.get("admitted"):
            assert_judge_runnable(judge, spec, digest, real=True)       # "not admitted"
        if judge in withdrawn_judges(gate_dirs):
            why = withdrawn_judges(gate_dirs)[judge].get("reason") or ""
            raise RuntimeError(f"{judge} was withdrawn on "
                               f"{'digest drift' if why.startswith('served digest') else why} (decision G1); "
                               "no further call")
        if digest is None:
            raise RuntimeError(f"{spec['tag']}: the server lists no digest; not drift, nothing withdrawn")
        if spec.get("digest") and spec.get("digest") != "UNSET" and digest != spec.get("digest"):
            record_withdrawal(out_dir, judge, spec, digest)               # decision G1: never re-pinned
            raise RuntimeError(f"{spec['tag']}: digest {digest} is not the pinned {spec.get('digest')}; "
                               f"{judge} is withdrawn from every remaining step (decision G1)")
    assert_judge_runnable(judge, spec, digest, real=not is_dry)
    assert_server(meta, sys_prompt)
    if design == "REL500":                       # never beyond the thinking-study items
        lo, hi = block_range or (0, TS_ITEMS)
        block_range = (lo, min(hi, TS_ITEMS))
        if not is_dry and not ts_testable(spec):
            raise RuntimeError(f"{judge}: thinking study not testable (DRY rule, roster ts_testable false); "
                               "its four cells are not run")
    if not is_dry:
        assert_order(spec["tier"], judge, arm, gate_dirs, block_range=block_range)
    cond = condition_tag(temperature, think, sys_prompt)
    path = out_path(judge, design, cond, out_dir)
    stop = min(deadline, STOP_EPOCH) if deadline else STOP_EPOCH
    reasoning = bool(spec.get("reasoning"))
    tmo = timeout_for(think, reasoning, design)
    budget = budget_for(spec, design, think)
    system_text = SYSTEM_PROMPTS[sys_prompt]
    csha, rsha = code_sha256(), roster_sha256()
    n_new = n_err = 0
    projection = None
    stall = stall if stall is not None else StallRule(probe_fn)       # round 6, K1
    last_beat = time.time()

    def project(note):
        proj = project_plan(spec["tier"], gate_dirs, throughput_dirs=throughput_dirs or (),
                            note=f"{judge} {cond} {design} blocks {block_range}: {note}")
        write_projection(out_dir, proj)
        return proj
    with _Lock(server_lock_path(server_url), ".lock"), _Lock(path):
        merged = merge_prior(path, prior_dirs, real=not is_dry)
        done = completed_keys(path)
        # Every key without a successful record is issued, error keys included: a call
        # whose every attempt timed out is an error row like any other (decision G5).
        only = None if only_keys is None else set(only_keys)      # re-issue of error keys only (round 5, m9)
        # round 7: keys already re-issued in this session are not issued again by the job
        excluded = set() if exclude_keys is None else set(exclude_keys)
        todo = [c for c in _select(iter_calls(design, block_range=block_range), limit_per_task, items_per_task)
                if call_key(c, cond) not in done and call_key(c, cond) not in excluded
                and (only is None or call_key(c, cond) in only)]
        # a key whose earlier record is an all-attempt timeout is a persistent per-call failure
        persistent = {r["call_key"] for r in _load_jsonl(path)
                      if r.get("error") is not None and r.get("timeout_exhausted")} - done if path.exists() else set()
        if not is_dry:
            projection = project("before the run")
        for c in todo:
            key = call_key(c, cond)
            if time.time() >= stop:
                break
            seed = call_seed(SEED, key, fresh=temperature > 0)
            opts = sampler(temperature, seed, think, budget)
            err, t_out = None, False
            try:
                res = call_fn(c["prompt"], opts, think, tmo, system_text)
            except Exception as exc:  # noqa: BLE001
                kinds = getattr(exc, "waveb_attempt_timeouts", None)
                res, err = dict(EMPTY_RES), f"{type(exc).__name__}: {exc}"
                t_out = all(kinds) if kinds else _is_timeout(exc)
                if kinds:
                    res["attempts"] = len(kinds)
            rec = build_record(key=key, judge=judge, provider=provider, model_requested=model_requested,
                               digest=digest, quant=spec.get("quant"), c=c, design=design, res=res,
                               err=err, think_req=think, temperature=temperature, seed=seed,
                               opts=opts, commit=g["commit"], dry_run=is_dry, reasoning=reasoning,
                               cond=cond, git=g, meta=meta, timeout_s=tmo, code_sha=csha,
                               sys_prompt=sys_prompt, registered_arm=arm, roster_sha=rsha,
                               timeout_exhausted=t_out)
            _append_jsonl(rec, path)
            n_new += 1
            n_err += bool(err)
            if not is_dry and n_new % PROJECT_AFTER == 0:
                projection = project(f"after {n_new} calls of this run")
            if time.time() - last_beat >= HEARTBEAT_S:                # round 6, K2
                heartbeat(out_dir, session_id)
                last_beat = time.time()
            halt = None
            if err:
                halt = stall.failed(key, t_out, persistent=key in persistent)
            else:
                stall.ok()
            if halt:
                stop_msg = f"{judge}: {halt['msg']} ({err[:120]})"
                if halt["server_failure"] and not is_dry:   # round 6, K1: only a failed probe counts
                    record_serve_failure(out_dir, judge, spec, session_id, n_new - n_err, stop_msg,
                                         probe=halt["probe"])
                    if serve_failure_check(judge, spec, out_dir, gate_dirs, digest):
                        stop_msg += (f"; {judge} is withdrawn from every remaining step (server failure in "
                                     f"{SERVE_FAIL_SESSIONS} sessions)")
                heartbeat(out_dir, session_id)
                raise (ServerFailure if halt["server_failure"] else RuntimeError)(stop_msg)
            if sleep:
                time.sleep(sleep)
        heartbeat(out_dir, session_id)
    return {"new": n_new, "errors": n_err, "merged": merged, "path": str(path), "dry_run": is_dry,
            "condition": cond, "arm": arm, "projection": projection}


def run_local(judge: str, design: str, temperature: float = 0.0, think=False, *,
              sys_prompt: str = "wa", limit_per_task: Optional[int] = None,
              items_per_task: Optional[int] = None, out_dir: Optional[Path] = None,
              deadline: Optional[float] = None, dry_run: bool = False, allow_dirty: bool = False,
              sleep: float = 0.0, prior_dirs: Optional[List[Path]] = None, spec: Optional[dict] = None,
              attested_commit: Optional[str] = None, block_range: Optional[Tuple[int, int]] = None,
              order_dirs: Optional[List[Path]] = None, url: Optional[str] = None,
              throughput_dirs: Optional[List[Path]] = None, session_id: Optional[str] = None,
              only_keys: Optional[Iterable[str]] = None, stall: Optional[StallRule] = None,
              exclude_keys: Optional[Iterable[str]] = None) -> dict:
    """Run one Ollama judge over one registered cell. Resumable, append-only.

    Used for Tier L (this laptop) and Tier K (Ollama on Kaggle). `spec` defaults
    to the judge's roster entry. A benchmark run refuses a judge that is not
    admitted, a served digest other than the pinned one, a server version other
    than the pinned one, an unregistered cell and a step out of the run order."""
    spec = dict(spec or judge_spec(judge))
    digest = ollama_digest(spec["tag"], url)
    if digest is None:
        raise RuntimeError(f"{spec['tag']} is not installed in Ollama")
    meta = ollama_server_meta(spec["tag"], url)
    meta["reasoning_effort"] = spec.get("reasoning_effort")
    meta["placement"] = spec.get("placement")

    def call_fn(prompt, opts, think, tmo, system):
        return ollama_call(spec["tag"], prompt, opts, think, timeout=tmo, system=system, url=url)
    return _run(judge=judge, design=design, temperature=temperature, think=think, spec=spec,
                provider="ollama", model_requested=spec["tag"], digest=digest, call_fn=call_fn,
                out_dir=out_dir, dry_run=dry_run, limit_per_task=limit_per_task,
                items_per_task=items_per_task, deadline=deadline, allow_dirty=allow_dirty,
                attested_commit=attested_commit, meta=meta, prior_dirs=prior_dirs, sleep=sleep,
                sys_prompt=sys_prompt, block_range=block_range, order_dirs=order_dirs, server_url=url,
                throughput_dirs=throughput_dirs, session_id=session_id, only_keys=only_keys,
                probe_fn=lambda: health_probe(spec, url), stall=stall,
                exclude_keys=exclude_keys)


def reissue_plan(judge: str, spec: dict, dirs: Iterable[Path]) -> List[dict]:
    """Round 5 (m9; code review): every benchmark cell of this judge that holds
    error-only keys (an error row and no successful record) in the given directories,
    with the block range to resume it in (a thinking-study cell once per step range,
    never across the K3a/K3b boundary). At the start of every later session of the
    judge, before its own job, the notebook re-issues them with reissue_pass (one call
    per key, keys interleaved across cells, REISSUE_BACKOFF_S apart; round 6, K1), so
    K3a error rows are re-issued before K3b. Each entry carries its error-only keys, so
    nothing but those calls is issued and the four thinking-study cells stay within
    one chunk of each other."""
    dirs = [Path(d) for d in dirs]
    out = []
    for arm in spec.get("arms", ()):
        if arm == "TS" and not ts_testable(spec):
            continue
        for c in cells_for(spec, arm):
            name = out_path(judge, c["design"], c["condition"], Path(".")).name
            ok, bad = set(), set()
            for d in dirs:
                p = d / name
                if p.exists():
                    for r in _load_jsonl(p):
                        (bad if r.get("error") is not None else ok).add(r["call_key"])
            err_only = bad - ok
            if not err_only:
                continue
            ranges = [None]
            if c["design"] == "REL500":
                ranges = [TS_STEP_BLOCKS[n] for n, _, arms in RUN_ORDER[spec["tier"]] if n in TS_STEP_BLOCKS
                          and "TS" in arms] or [(0, TS_ITEMS)]
            for br in ranges:
                keys = {call_key(x, c["condition"]) for x in planned_calls(spec, c["design"], br)}
                hit = sorted(err_only & keys)
                if hit:
                    out.append(dict(c, block_range=br, n_error_only=len(hit), error_keys=hit))
    return out


def reissue_order(plan: List[dict]) -> List[Tuple[dict, str]]:
    """Round 6, K1: the re-issue pass interleaves keys across cells (round-robin over the
    plan entries), so no cell's keys are issued back to back."""
    out, i = [], 0
    while True:
        row = [(c, c["error_keys"][i]) for c in plan if i < len(c["error_keys"])]
        if not row:
            return out
        out.extend(row)
        i += 1


def reissue_pass(judge: str, spec: dict, plan: List[dict], *, deadline: Optional[float] = None,
                 backoff_s: Optional[float] = None, out_dir: Optional[Path] = None,
                 session_id: Optional[str] = None, issued_keys: Optional[set] = None, **run_kw) -> dict:
    """Round 6, K1: re-issue the error-only keys of `plan` (reissue_plan), one call per
    key, keys interleaved across cells (reissue_order), REISSUE_BACKOFF_S apart. One
    StallRule spans the pass: a key whose earlier record is an all-attempt timeout is a
    persistent per-call failure and never counts; only a failed health probe after
    STALL_MIN_KEYS counted keys is a server failure (ServerFailure is raised; the
    notebook logs it and goes on to its job). Any other refusal of one key is logged in
    the result and the pass goes on. Round 7: every key issued is added to `issued_keys`
    (the caller's set, filled as the pass goes, so it survives a ServerFailure); the job
    passes that set as `exclude_keys`, so a key is issued at most once per session."""
    backoff_s = REISSUE_BACKOFF_S if backoff_s is None else backoff_s
    stop = min(deadline, STOP_EPOCH) if deadline else STOP_EPOCH
    stall = StallRule(lambda: health_probe(spec, run_kw.get("url")))
    res = {"issued": 0, "returned": 0, "failed": 0, "skipped": [], "probes": stall.probes}
    for n, (c, key) in enumerate(reissue_order(plan)):
        if time.time() >= stop:
            res["skipped"].append({"key": key, "reason": "deadline"})
            continue
        if n and backoff_s:
            time.sleep(max(0.0, min(backoff_s, stop - time.time())))
        try:
            r = run_local(judge, c["design"], c["temperature"], c["think"], sys_prompt=c["sys"], spec=spec,
                          out_dir=out_dir, deadline=deadline, block_range=c["block_range"], only_keys=[key],
                          session_id=session_id, stall=stall, **run_kw)
        except ServerFailure:
            if issued_keys is not None:  # round 8: the failing key was issued; the job must not issue it again
                issued_keys.add(key)
            raise
        except Exception as exc:  # noqa: BLE001
            res["skipped"].append({"key": key, "reason": f"{type(exc).__name__}: {exc}"[:300]})
            continue
        if r["new"] and issued_keys is not None:
            issued_keys.add(key)
        res["issued"] += r["new"]
        res["failed"] += r["errors"]
        res["returned"] += r["new"] - r["errors"]
    heartbeat(Path(out_dir) if out_dir else OUT_DIR, session_id)
    return res


def prompt_token_check(dry_dir: Path) -> Dict[str, dict]:
    """Round 5 (m17), a pre-tag check on DRY rows: per judge, the number of repeat calls
    whose logged input_tokens differs from that of their first call. A difference
    means prompt_eval_count excludes a cached prefix, so context_fits is a weak guard."""
    first: Dict[tuple, Optional[int]] = {}
    reps: List[tuple] = []
    for p in sorted(Path(dry_dir).glob("*.jsonl")):
        for r in _load_jsonl(p):
            if "call_key" not in r or r.get("error") is not None:
                continue
            k = (r["judge"], r.get("condition"), r.get("item_id"), r.get("row_id"), r.get("order"), r.get("arm"),
                 r.get("template"))
            if r.get("repeat_index") == 0:
                first.setdefault(k, r.get("input_tokens"))
            else:
                reps.append((k, r.get("input_tokens")))
    out: Dict[str, dict] = {}
    for k, n in reps:
        if k in first:
            o = out.setdefault(k[0], {"repeat_pairs": 0, "input_tokens_differ": 0})
            o["repeat_pairs"] += 1
            o["input_tokens_differ"] += first[k] != n
    return out


def run_thinking_study(judge: str, design: str = "REL500", lo: int = 0, hi: int = TS_ITEMS, **kw) -> List[dict]:
    """The four thinking-study cells of one judge, advanced together in chunks of
    TS_CHUNK items of the seeded order (the laptop driver of the notebook's TS job;
    Tier L step L4, U7). Stops at the first chunk that raises."""
    spec = dict(kw.pop("spec", None) or judge_spec(judge))
    out = []
    for start in range(lo, hi, TS_CHUNK):
        for c in cells_for(spec, "TS"):
            out.append(run_local(judge, design, c["temperature"], c["think"], sys_prompt=c["sys"], spec=spec,
                                 block_range=(start, min(start + TS_CHUNK, hi)), **kw))
    return out


def sampler_verdict(greedy: List[str], open_: List[str], same_seed_repeats: bool) -> dict:
    """The pinned pass rule of the sampler check (round 5, H3): at most
    SAMPLER_GREEDY_MAX_DIFFERING greedy outputs differ from the modal greedy output
    (the rate is reported), the open sampler gives more than one distinct output, and
    the same seed issued twice gives the same output."""
    modal_n = Counter(greedy).most_common(1)[0][1] if greedy else 0
    differing = len(greedy) - modal_n
    res = {"n": len(greedy), "distinct_top_k_1": len(set(greedy)), "greedy_differing_from_modal": differing,
           "greedy_differing_rate": (differing / len(greedy)) if greedy else None,
           "greedy_max_differing": SAMPLER_GREEDY_MAX_DIFFERING,
           "distinct_top_k_open": len(set(open_)), "same_seed_repeats": bool(same_seed_repeats)}
    res["passed"] = bool(greedy) and (differing <= SAMPLER_GREEDY_MAX_DIFFERING and res["distinct_top_k_open"] > 1
                                      and res["same_seed_repeats"])
    return res


def sampler_check(judge: str, n: int = SAMPLER_N, out_dir: Optional[Path] = None, spec: Optional[dict] = None,
                  url: Optional[str] = None, call=None) -> dict:
    """Behavioural sampler check (dry run, non-benchmark prompt; red team B4 item 5).

    At temperature 0.7 on LONGFORM_PROBE with n fresh seeds: at most
    SAMPLER_GREEDY_MAX_DIFFERING of the top_k 1 outputs may differ from the modal one
    (round 5, H3; the rate is reported); the pinned top_k (TOP_K_OPEN) must give more
    than one distinct output; the same seed issued twice must give the same output.
    Rows go to the dry-run directory. Passing is required for admission (rule d)."""
    spec = dict(spec or judge_spec(judge))
    meta = ollama_server_meta(spec["tag"], url)
    assert_server(meta, "wa")
    think = _think_value(spec, "effort" if spec.get("think_switch") == "effort" else "off")
    budget = budget_for(spec, "S120", think)
    call = call or (lambda prompt, opts: ollama_call(spec["tag"], prompt, opts, think, timeout=TIMEOUT_THINK_S,
                                                     system=_SYSTEM_PROMPT, url=url))
    path = Path(out_dir or DRYRUN_DIR) / f"{judge}__SAMPLERCHECK.jsonl"
    outs = {"greedy": [], "open": []}
    with _Lock(server_lock_path(url), ".lock"):           # one client per server, as in _run
        for i in range(n):
            seed = call_seed(SEED, f"samplercheck|{i}", fresh=True)
            for name, k in (("greedy", TOP_K_GREEDY), ("open", TOP_K_OPEN)):
                opts = dict(sampler(0.7, seed, think, budget), top_k=k)
                raw = call(LONGFORM_PROBE, opts)["raw"]
                outs[name].append(raw)
                _append_jsonl({"judge": judge, "check": "sampler", "top_k": k, "seed": seed, "raw_text": raw,
                               "dry_run": True, "server_version": meta.get("server_version"),
                               "ts": datetime.now(timezone.utc).isoformat()}, path)
        seed0 = call_seed(SEED, "samplercheck|0", fresh=True)
        again = call(LONGFORM_PROBE, dict(sampler(0.7, seed0, think, budget), top_k=TOP_K_OPEN))["raw"]
    res = dict(judge=judge, **sampler_verdict(outs["greedy"], outs["open"], again == outs["open"][0]))
    _append_jsonl(dict(res, check="sampler_summary", dry_run=True), path)
    return res


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description="JudgeSense Wave B runner (call-level, resumable).")
    p.add_argument("--judge", choices=sorted(all_judges()))
    p.add_argument("--design", choices=DESIGNS, default=None)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--think", default="off", help="on, off, na, or a reasoning effort")
    p.add_argument("--sys", default="wa", choices=tuple(SYSTEM_PROMPTS))
    p.add_argument("--limit-per-task", type=int, default=None, help="dry run only")
    p.add_argument("--items-per-task", type=int, default=None, help="dry run only")
    p.add_argument("--out-dir", default=None)
    p.add_argument("--allow-dirty", action="store_true", help="dry runs only")
    p.add_argument("--plan-only", action="store_true")
    p.add_argument("--sampler-check", action="store_true", help="dry-run sampler check for --judge")
    p.add_argument("--write-hashes", action="store_true",
                   help="recompute docs/wave_b/hashes.json (before the tag only)")
    p.add_argument("--yes", action="store_true")
    p.add_argument("--close-run", nargs=2, metavar=("REASON_K", "REASON_L"), default=None,
                   help=f"write RUN_CLOSED.json into --out-dir (default the raw directory); reasons from "
                        f"{STOP_REASONS} (decision G3)")
    p.add_argument("--note", default="")
    p.add_argument("--import-output", nargs="+", metavar="DIR", default=None,
                   help="copy final session outputs (Kaggle waveb_raw/) into --out-dir (default the raw "
                        "directory) before --close-run: rows, WITHDRAWN, SESSIONS, SERVE_FAILURES")
    p.add_argument("--ts-dry-rule", metavar="DRY_DIR", default=None,
                   help="print the thinking-study DRY rule (ts_dry_rule) for every judge it applies to, the "
                        "U7 second-family judge included when switched on (round 6)")
    p.add_argument("--reissue", action="store_true",
                   help="re-issue the error-only keys of every benchmark cell of --judge (round 5, m9)")
    p.add_argument("--thinking-study", action="store_true",
                   help="run the four thinking-study cells of --judge in chunks of 25 items (Tier L, U7); "
                        "--design REL500 or DRYTS")
    a = p.parse_args(argv)
    if a.import_output:
        print(json.dumps(import_output(Path(a.out_dir) if a.out_dir else OUT_DIR,
                                       [Path(d) for d in a.import_output]), indent=1))
        return 0
    if a.write_hashes:
        print(json.dumps(write_hashes(), indent=1))
        return 0
    if a.ts_dry_rule:
        print(json.dumps(ts_dry_rule(Path(a.ts_dry_rule)), indent=1))
        return 0
    if a.close_run:
        print(json.dumps(close_run(Path(a.out_dir) if a.out_dir else OUT_DIR,
                                   {"K": a.close_run[0], "L": a.close_run[1]}, a.note), indent=1))
        return 0
    if not a.judge:
        p.error("--judge is required")
    if a.sampler_check:
        if not a.yes:
            print(f"sampler check plan: {2 * SAMPLER_N + 1} non-benchmark calls; pass --yes to issue them.")
            return 0
        print(sampler_check(a.judge))
        return 0
    if not a.design:
        p.error("--design is required (S120, X60, REL500, DRY or DRYTS)")
    pl = plan(a.design)
    print(f"design={a.design} calls_per_judge={pl['calls_per_judge']}")
    if a.plan_only or not a.yes:
        print("plan only; pass --yes to issue calls (local, free).")
        return 0
    if a.reissue:
        out_dir = Path(a.out_dir) if a.out_dir else OUT_DIR
        sp = judge_spec(a.judge)
        print(reissue_pass(a.judge, sp, reissue_plan(a.judge, sp, [out_dir]), out_dir=out_dir))
        return 0
    if a.thinking_study:
        print(run_thinking_study(a.judge, a.design, hi=TS_ITEMS if a.design == "REL500" else n_blocks(a.design),
                                 out_dir=Path(a.out_dir) if a.out_dir else None, allow_dirty=a.allow_dirty))
        return 0
    think = {"on": True, "off": False, "na": None}.get(a.think, a.think)
    print(run_local(a.judge, a.design, a.temperature, think, sys_prompt=a.sys,
                    limit_per_task=a.limit_per_task, items_per_task=a.items_per_task,
                    out_dir=Path(a.out_dir) if a.out_dir else None, allow_dirty=a.allow_dirty))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
