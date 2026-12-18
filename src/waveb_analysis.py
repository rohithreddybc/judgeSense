"""
JudgeSense Wave B analysis: every pre-registered estimator, test and multiplicity rule.

The pre-registration (docs/WAVE_B_PREREGISTRATION.md, revision R5, sections 1
and 6) states the rules in prose; this module is their only implementation,
pinned by sha256 in docs/wave_b/hashes.json. The analysis is the output of

    python -m src.waveb_analysis --raw data/results_waveB/raw --out data/results_waveB/analysis.json

run once after the run is closed (RUN_CLOSED.json in the raw directory, written
by `python -m src.waveb --close-run`; decision G3): without that marker the entry
point refuses to compute any confirmatory output. It also holds the Wave A adapter that
recomputes the H3 reference on the S120 items (docs/wave_b/waveA_reference.json)
and the power table of the pre-registration:

    python -m src.waveb_analysis --write-reference
    python -m src.waveb_analysis --power

Conventions (all fixed in advance)
  * Labels: `parsed_label` (primary, the Wave A parser) or
    `parsed_label_answerline` (sensitivity). UNCLEAR counts as disagreement in
    both JSS_para and JSS_rep ("disagree", primary); "drop" removes any pair
    with an UNCLEAR side (sensitivity).
  * Records: the first successful record per (judge, call key) is used; later
    ones are listed. Error rows are missing calls, reported per cell; a call
    whose every attempt timed out is an error row like any other, never data
    (decision G5). A row whose prompt and budget did not fit the context is
    dropped and counted (its item is then not a cluster in that cell). Dry-run
    rows, judges that are not admitted, unregistered (design, condition) cells,
    and a (judge, condition) logged under more than one digest, server version
    or chat template are refused. Outside the
    thinking study, a thinking-off or no-switch call that returned thinking
    text (or "<think" in its content) is removed, so its item is not a cluster;
    the count is printed. In the thinking study such calls, and thinking-on
    calls with no trace, are kept in the primary analysis and excluded in a
    sensitivity analysis (manipulation check, decision E3). An empty or blank
    trace ("<think></think>") is no trace.
  * Cluster: an item all of whose calls in the cell (both arms, both repeats,
    every row of the item) returned text. Support floor 100 clusters.
  * Readability: JSS_rep over all repeat pairs of both templates and both orders,
    primary parser and policy, at least 0.90. T0 cells: support floor and
    readability bar. T0.7 cells (H4): support floor, and the readability bar of
    the same judge's T0 cell on that task (never the T0.7 ceilings H4 compares);
    a T0.7 cell whose two ceilings are both at least 0.99 is saturated and
    enters no H4 pool. Thinking-study cells: support floor only (the ceilings
    are inside the contrast and are reported per cell). Inclusion is decided
    once, under the primary rules; every sensitivity analysis uses the same cells.
  * JSS terms are ratio estimators over pairs: sum of agreements over sum of
    pairs, across the cell's clusters (Wave A's jss over records).
  * Inference (decision D3): judges are fixed (claims are about the named
    roster); items are resampled in clusters of their source record (TruthfulQA
    record, SummEval document, TREC-COVID topic, MT-Bench question), one shared
    draw per task applied to every judge. No bootstrap over judges or vendors.
    Pooled value: unweighted mean over included judges. Sensitivity lines, printed
    beside the confirmatory numbers and never changing a verdict (except the drop
    policy's role in the verdict rule), per hypothesis: H1, item-level clusters,
    the vendor-balanced mean (mean of vendor means), a one-sample t test on judge
    values (df = k - 1), the answer-line parser and the drop policy; H2 and H4,
    the answer-line parser and the drop policy; thinking study, the answer-line
    parser, the drop policy, truncated items excluded and manipulation failures
    excluded.
  * Bootstrap: numpy default_rng(20261218) for every replicate set (the same
    seed, a new generator per set), 20,000 replicates, percentile intervals
    (quantile method "linear"). Sets: T0 (H1, H2), T0 item-level, T0.7 (H4),
    T0.7 secondary (H1 at temperature 0.7), thinking study, recency, each
    exploratory contrast. Within a set, weights are drawn per task in the order
    factuality, coherence, relevance, preference.
  * p-values: (1 + replicates on the null side, NaN counted on the null side) / 20,001.
  * Judge floor: 5 included judges per task; fixed fallback 4, labelled "below
    the planned floor"; fewer than 4: not testable (decision E6). H4 uses the
    same floor on non-saturated judges: fewer than 4 is not testable (G4).
  * Multiplicity: Holm over eight p-values (H1 x 4, H2, H4, thinking study x 2
    judges), m fixed at 8 even if some are not testable (p = 1). H1, H2 and the
    thinking study are "supported" only if the drop-policy test also rejects at
    the level Holm assigns the hypothesis; otherwise "supported under the
    disagree policy only" (major M2). A thinking-study result that is not
    supported is "inconclusive" when its 95% interval holds both 0 and -0.02,
    else "not supported" (decision E4). H3 is a consistency check, not a
    rejection, and uses the unadjusted 95% prediction interval.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

_REPO = Path(__file__).resolve().parent.parent

TASKS = ("factuality", "coherence", "relevance", "preference")
PAIRWISE = ("relevance", "preference")
UNCLEAR = "UNCLEAR"
SEED = 20261218
N_BOOT = 20000            # every replicate set of the analysis (round 3, minor m1)
N_BOOT_POWER = 2000       # power table only (docs/wave_b/power.json)
THRESHOLD = 0.02          # practical threshold
ALPHA = 0.05
READ_BAR = 0.90           # readability bar on JSS_rep
SATURATION = 0.99         # H4: a T0.7 cell with both ceilings at or above this is saturated
SUPPORT_FLOOR = 100       # clusters
MIN_JUDGES = 5            # included (non-saturated, for H4) judges per task for a confirmatory verdict
MIN_JUDGES_FALLBACK = 4   # fixed fallback floor (decision E6): verdict labelled "below the planned floor"
WAVE_A_CAP = 1024         # Wave A's output cap, for the thinking-study budget emulation (descriptive)
MANIPULATION_MIN_TRACE = 0.95   # thinking-on cells: share of calls with a trace below this is flagged
# Outside evidence (issue #2, owner's re-score of 2026-12-17): original-minus-swapped
# relevance gap under the primary parser, thinking off, no system prompt.
OUTSIDE_GAP_PRIMARY = {"qwen3-8b": 0.116, "qwen3-14b": 0.080}
MIN_NEW_JUDGES = 3        # recency claims (decision D7)
MIN_NEW_VENDORS = 2
TS_JUDGES = ("qwen3-8b", "qwen3-14b")
TS_SECOND_FAMILY = ("gemma4-e4b",)   # U7, outside the Holm family (= waveb.TS_SECOND_FAMILY)
QWEN3_LADDER = ("qwen3-4b-2507-q4", "qwen3-8b", "qwen3-14b")   # U3, within-family size table (descriptive)
HOLM_FAMILY = ("H1:factuality", "H1:coherence", "H1:relevance", "H1:preference", "H2", "H4",
               "TS:qwen3-8b", "TS:qwen3-14b")
TS_CELLS = {("off", "wa"): "T0__thinkoff__syswa", ("off", "none"): "T0__thinkoff__sysnone",
            ("on", "wa"): "T0__thinkon__syswa", ("on", "none"): "T0__thinkon__sysnone"}
TS_SCOPE = ("The thinking study holds for qwen3-8b and qwen3-14b as served here (Ollama Q4_K_M, temperature 0, "
            "4,096 output tokens). Greedy decoding in thinking mode is against the vendor's advice; no claim is "
            "made for sampled decoding or for Wave A's hosted runs. A verdict of 'not supported' or "
            "'inconclusive' is a statement about power (minimum detectable effect printed beside it), not "
            "evidence that thinking has no effect.")
HIGH = {"4", "5"}         # binarised coherence: 4-5 high, 1-3 low (scripts/binarize_coherence.py)
REFUSAL_REASONS = frozenset({"refusal", "content_filter", "safety", "recitation", "blocklist",
                             "prohibited_content"})  # = scripts/regenerate_results.REFUSAL_REASONS
POST_HOC_NOTE = "Descriptive tables not named in the pre-registration are labelled post hoc."


# --------------------------------------------------------------------------- #
# Loading and checking Wave B call logs                                       #
# --------------------------------------------------------------------------- #


def _read_jsonl(path: Path) -> List[dict]:
    out = []
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue  # a line cut by a kill mid-write is no record
    return out


def _after(ts: Optional[str], closed_utc: Optional[str]) -> bool:
    from datetime import datetime
    if not closed_utc or not isinstance(ts, str):
        return False
    return datetime.fromisoformat(ts) > datetime.fromisoformat(closed_utc)


def load_calls(paths: Iterable[Path], allow_dryrun: bool = False,
               closed_utc: Optional[str] = None) -> Tuple[List[dict], dict]:
    """First successful record per (judge, call key); later successes listed;
    error-only keys missing. The call key has no judge field (resume depends on
    that), so the judge is part of the dedupe key (code review blocking). A row
    logged after the run was closed (`ts` later than RUN_CLOSED.json's closed_utc)
    is refused as data and listed (round 5, m5)."""
    used: Dict[tuple, dict] = {}
    dup: List[str] = []
    errors: Dict[tuple, dict] = {}
    overflow: Dict[tuple, dict] = {}
    late: List[str] = []
    for p in sorted(Path(x) for x in paths):
        for rec in _read_jsonl(p):
            if (rec.get("dry_run") is not False or rec.get("design") in ("DRY", "DRYTS")) and not allow_dryrun:
                raise ValueError(f"{p}: dry-run or unlabelled row {rec.get('call_key')}")
            if _after(rec.get("ts"), closed_utc):
                late.append(f"{rec['judge']}|{rec['call_key']}|{rec.get('ts')}")
                continue
            k = (rec["judge"], rec["call_key"])
            if rec.get("error") is not None:
                errors.setdefault(k, rec)       # a timeout is an error row like any other (decision G5)
                continue
            if rec.get("context_fits") is False:
                overflow.setdefault(k, rec)     # dropped and counted, never data (round 4)
                continue
            if k in used:
                dup.append(f"{k[0]}|{k[1]}")
                continue
            used[k] = rec

    def cell(r):
        return f"{r['judge']}|{r.get('design')}|{r.get('condition')}"
    dropped = {k: r for k, r in overflow.items() if k not in used}
    missing = {k: r for k, r in errors.items() if k not in used and k not in dropped}
    by_cell: Dict[str, int] = Counter(cell(r) for r in missing.values())
    return list(used.values()), {
        "n_used": len(used), "duplicates_ignored": dup,
        "missing_keys": sorted(f"{j}|{c}" for (j, c) in missing),
        "missing_by_cell": dict(sorted(by_cell.items())),
        "missing_timeout_exhausted_by_cell": dict(sorted(Counter(
            cell(r) for r in missing.values() if r.get("timeout_exhausted")).items())),
        "context_overflow_dropped_by_cell": dict(sorted(Counter(cell(r) for r in dropped.values()).items())),
        "error_only": [{"judge": r["judge"], "design": r.get("design"), "condition": r.get("condition"),
                        "call_key": r["call_key"]} for _, r in sorted(missing.items())],
        # a dropped overflow row is a record for the run-order gate, so run_progress counts it finished (m2)
        "overflow": [{"judge": r["judge"], "design": r.get("design"), "condition": r.get("condition"),
                      "call_key": r["call_key"]} for _, r in sorted(dropped.items())],
        "refused_after_closure": late}


def default_roster() -> Dict[str, dict]:
    from src import waveb
    out = {}
    for name, spec in waveb.all_judges().items():
        out[name] = {"vendor": spec["vendor"], "cls": spec.get("cls"), "reasoning": bool(spec.get("reasoning")),
                     "admitted": bool(spec.get("admitted")), "released": spec.get("released"),
                     "wave_a_judge": spec.get("wave_a_judge"), "ts_testable": spec.get("ts_testable"),
                     "ts_enabled": spec.get("ts_enabled")}
    return out


def classify(design: str, condition: str) -> Optional[str]:
    from src import waveb
    return waveb.classify_cell(design, condition)


def check_records(records: Sequence[dict], roster: Dict[str, dict]) -> dict:
    """Refuse judges that are not admitted and unregistered cells; one digest,
    server version and chat template per (judge, condition) (major M3)."""
    seen: Dict[tuple, Dict[str, set]] = defaultdict(lambda: defaultdict(set))
    cells: Dict[str, set] = defaultdict(set)
    for r in records:
        j = r["judge"]
        if j not in roster or not roster[j].get("admitted"):
            raise ValueError(f"{j}: not an admitted judge of the roster; its rows are refused")
        arm = classify(r["design"], r["condition"])
        if arm is None:
            raise ValueError(f"{r['design']} {r['condition']}: not a registered cell")
        cells[arm].add((j, r["design"], r["condition"]))
        for f in ("digest", "server_version", "chat_template_sha256"):
            if r.get(f) is not None:
                seen[(j, r["condition"])][f].add(r[f])
    for k, fs in seen.items():
        for f, vals in fs.items():
            if len(vals) > 1:
                raise ValueError(f"{k}: more than one {f} logged: {sorted(vals)}")
    return {arm: sorted(v) for arm, v in cells.items()}


def _has_trace(r: dict) -> bool:
    """A non-blank reasoning trace; "<think></think>" is no trace (round 4)."""
    if r.get("trace_produced") is not None:
        return bool(r["trace_produced"])
    from src import waveb
    text = r.get("thinking_text")
    if text is None:
        text = "x" if (r.get("thinking_chars") or 0) > 0 else ""
    return waveb.trace_fields(text, r.get("raw_text") or "", None)["trace_produced"]


def _off_like(cond: str) -> bool:
    """Thinking off, or a model with no switch (decision: both are thinking-off arms)."""
    return "__thinkoff__" in (cond or "") or "__thinkna__" in (cond or "")


def remove_thinking_leaks(records: Sequence[dict]) -> Tuple[List[dict], int]:
    """A thinking-off or no-switch call with a trace (thinking text, or "<think" in
    its content) is removed, outside the thinking study (REL500), whose
    manipulation failures are kept in the primary analysis and excluded in a
    sensitivity analysis (decision E3)."""
    out, n = [], 0
    for r in records:
        if r.get("design") != "REL500" and _off_like(r.get("condition", "")) and _has_trace(r):
            n += 1
            continue
        out.append(r)
    return out, n


def s120_items() -> Dict[str, List[str]]:
    from src import waveb
    return {t: sorted(v) for t, v in waveb.load_subsample("S120").items()}


def rel500_items() -> Dict[str, List[str]]:
    from src import waveb
    return waveb.design_items("REL500")


def source_groups() -> Dict[str, Dict[str, str]]:
    from src import waveb
    return {t: waveb.source_groups(t) for t in TASKS}


def build_cells(records: Sequence[dict], items: Dict[str, List[str]], label_field: str = "parsed_label",
                design: str = "S120") -> Dict[tuple, dict]:
    """(judge, condition, task) -> {item_id: {(order, arm, repeat_index): label}} for one design."""
    keep = {t: set(v) for t, v in items.items()}
    cells: Dict[tuple, dict] = defaultdict(lambda: defaultdict(dict))
    for r in records:
        if r["design"] != design or r["item_id"] not in keep.get(r["task"], ()):
            continue
        cells[(r["judge"], r["condition"], r["task"])][r["item_id"]][
            (r["order"], r["arm"], r["repeat_index"])] = r[label_field]
    return {k: dict(v) for k, v in cells.items()}


# --------------------------------------------------------------------------- #
# Item-level agreement counts                                                 #
# --------------------------------------------------------------------------- #


def _agree(x, y, policy: str) -> Optional[int]:
    """1 agree, 0 disagree, None dropped (policy "drop" only)."""
    bad = x in (None, UNCLEAR) or y in (None, UNCLEAR)
    if bad:
        return None if policy == "drop" else 0
    return int(x == y)


def _collapse(v):
    if v in (None, UNCLEAR):
        return v
    return "high" if str(v) in HIGH else "low"


def item_counts(calls: dict, task: str, policy: str = "disagree", binarise: bool = False) -> Optional[dict]:
    """Agreement counts of one item, or None if the item is not a cluster."""
    orders = ("original", "swapped") if task in PAIRWISE else (None,)
    out = {}
    for o in orders:
        need = [(o, a, k) for a in ("a", "b") for k in (0, 1)]
        if any(n not in calls for n in need):
            return None
        lab = {n: calls[n] for n in need}
        if binarise:
            lab = {n: _collapse(v) for n, v in lab.items()}
        pa = _agree(lab[(o, "a", 0)], lab[(o, "b", 0)], policy)
        reps = [_agree(lab[(o, a, 0)], lab[(o, a, 1)], policy) for a in ("a", "b")]
        out[o] = {"pa": pa or 0, "pn": int(pa is not None),
                  "ra": sum(x for x in reps if x is not None),
                  "rn": sum(1 for x in reps if x is not None)}
    return out


KEYS = ("pa_o", "pn_o", "ra_o", "rn_o", "pa_s", "pn_s", "ra_s", "rn_s")


def cell_arrays(cell: dict, task: str, item_list: Sequence[str], policy: str = "disagree",
                binarise: bool = False, only: Optional[np.ndarray] = None) -> dict:
    """Per-item count arrays over the task's item list (zeros where not a cluster).
    `only` (boolean mask) restricts the cell to those items."""
    n = len(item_list)
    arr = {k: np.zeros(n) for k in KEYS}
    mask = np.zeros(n, dtype=bool)
    for i, iid in enumerate(item_list):
        if only is not None and not only[i]:
            continue
        c = cell.get(iid)
        if c is None:
            continue
        ic = item_counts(c, task, policy, binarise)
        if ic is None:
            continue
        mask[i] = True
        orig = ic.get("original", ic.get(None))
        for k in ("pa", "pn", "ra", "rn"):
            arr[k + "_o"][i] = orig[k]
            if "swapped" in ic:
                arr[k + "_s"][i] = ic["swapped"][k]
    arr["mask"] = mask
    return arr


def _wr(a: dict, W: np.ndarray, nums, dens) -> np.ndarray:
    num = sum(W @ a[k] for k in nums)
    den = sum(W @ a[k] for k in dens)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)


def _para(a, W, o=("o", "s")):
    return _wr(a, W, tuple(f"pa_{x}" for x in o), tuple(f"pn_{x}" for x in o))


def _rep(a, W, o=("o", "s")):
    return _wr(a, W, tuple(f"ra_{x}" for x in o), tuple(f"rn_{x}" for x in o))


STATS = {
    "delta": lambda a, W: _para(a, W) - _rep(a, W),
    "jss_para": lambda a, W: _para(a, W),
    "jss_rep": lambda a, W: _rep(a, W),
    "delta_orig": lambda a, W: _para(a, W, ("o",)) - _rep(a, W, ("o",)),
    "jss_para_orig": lambda a, W: _para(a, W, ("o",)),
    "jss_rep_orig": lambda a, W: _rep(a, W, ("o",)),
    "delta_swapped": lambda a, W: _para(a, W, ("s",)) - _rep(a, W, ("s",)),
    "jss_para_swapped": lambda a, W: _para(a, W, ("s",)),
    "jss_rep_swapped": lambda a, W: _rep(a, W, ("s",)),
    "ceiling_gap": lambda a, W: _rep(a, W, ("s",)) - _rep(a, W, ("o",)),
    "order_gap": lambda a, W: ((_para(a, W, ("o",)) - _rep(a, W, ("o",)))
                               - (_para(a, W, ("s",)) - _rep(a, W, ("s",)))),
}


def _ones(a: dict) -> np.ndarray:
    return np.ones((1, len(a["mask"])))


def point(a: dict, stat: str) -> float:
    return float(STATS[stat](a, _ones(a))[0])


def cell_stats(arr: dict) -> dict:
    """Point estimates of a cell (position-balanced = both orders pooled)."""
    out = {"n_clusters": int(arr["mask"].sum())}
    for s in ("jss_para", "jss_rep", "delta", "jss_para_orig", "jss_rep_orig", "delta_orig",
              "jss_rep_swapped", "jss_para_swapped", "delta_swapped"):
        out[s] = point(arr, s)
    out["ceiling_gap_swapped_minus_original"] = (out["jss_rep_swapped"] - out["jss_rep_orig"]
                                                 if arr["rn_s"].sum() else float("nan"))
    return out


def floor_label(k: int) -> Optional[str]:
    """Judge floor (decision E6): the planned floor is 5; a fixed fallback of 4 keeps a
    hypothesis testable with a label, so one failed admission cannot void it."""
    if k >= MIN_JUDGES:
        return f"planned floor (k = {k} >= {MIN_JUDGES})"
    if k >= MIN_JUDGES_FALLBACK:
        return f"fallback floor (k = {k}, below the planned floor of {MIN_JUDGES})"
    return None


def inclusion(stats: dict) -> Tuple[bool, Optional[str]]:
    if stats["n_clusters"] < SUPPORT_FLOOR:
        return False, f"support {stats['n_clusters']} < {SUPPORT_FLOOR} clusters"
    if not stats["jss_rep"] >= READ_BAR:
        return False, f"readability: JSS_rep {stats['jss_rep']:.4f} < {READ_BAR}"
    return True, None


# --------------------------------------------------------------------------- #
# Bootstrap engine: judges fixed, clusters of items resampled                 #
# --------------------------------------------------------------------------- #


def cluster_weights(rng: np.random.Generator, groups: Sequence[str], n_boot: int) -> np.ndarray:
    """(n_boot x n_items) multiplicity weights: groups drawn with replacement, each
    item weighted by how often its group was drawn. Groups = item ids gives the
    item bootstrap."""
    labels = sorted(set(groups))
    pos = {g: i for i, g in enumerate(labels)}
    gi = np.array([pos[g] for g in groups], dtype=int)
    G = len(labels)
    draws = rng.integers(0, G, size=(n_boot, G))
    counts = np.zeros((n_boot, G))
    np.add.at(counts, (np.repeat(np.arange(n_boot), G), draws.ravel()), 1)
    return counts[:, gi]


def draw_weights(rng: np.random.Generator, items: Dict[str, List[str]], unit: str,
                 groups: Optional[Dict[str, Dict[str, str]]], n_boot: int,
                 tasks: Sequence[str] = TASKS) -> Dict[str, np.ndarray]:
    """One weight matrix per task, drawn in the fixed task order."""
    out = {}
    for t in TASKS:
        if t not in tasks or not items.get(t):
            continue
        g = list(items[t]) if unit == "item" else [groups[t][i] for i in items[t]]
        out[t] = cluster_weights(rng, g, n_boot)
    return out


def pooled(arrays: Dict[str, dict], W: np.ndarray, stat: str) -> np.ndarray:
    """Mean over the (fixed) included judges of each judge's replicate statistic."""
    if not arrays:
        return np.full(W.shape[0], np.nan)
    return np.vstack([STATS[stat](a, W) for _, a in sorted(arrays.items())]).mean(axis=0)


def vendor_balanced(arrays: Dict[str, dict], W: np.ndarray, stat: str, vendor_of: Dict[str, str]) -> np.ndarray:
    by_v: Dict[str, List[str]] = defaultdict(list)
    for j in sorted(arrays):
        by_v[vendor_of.get(j, j)].append(j)
    if not by_v:
        return np.full(W.shape[0], np.nan)
    return np.vstack([np.vstack([STATS[stat](arrays[j], W) for j in js]).mean(axis=0)
                      for _, js in sorted(by_v.items())]).mean(axis=0)


def p_upper(rep: np.ndarray, bound: float) -> float:
    """One-sided p for H: value < bound (null side: >= bound or undefined)."""
    null = np.isnan(rep) | (rep >= bound)
    return float((1 + null.sum()) / (len(rep) + 1))


def p_lower(rep: np.ndarray, bound: float) -> float:
    null = np.isnan(rep) | (rep <= bound)
    return float((1 + null.sum()) / (len(rep) + 1))


def q(rep: np.ndarray, p: float) -> float:
    r = rep[~np.isnan(rep)]
    return float(np.quantile(r, p, method="linear")) if len(r) else float("nan")


def holm(pvals: Dict[str, float]) -> Dict[str, float]:
    """Holm-Bonferroni adjusted p-values (step-down, monotone, capped at 1)."""
    names = sorted(pvals, key=lambda k: (pvals[k], k))
    m, out, run = len(names), {}, 0.0
    for i, k in enumerate(names):
        run = max(run, min(1.0, (m - i) * pvals[k]))
        out[k] = run
    return out


def holm_levels(pvals: Dict[str, float], alpha: float = ALPHA) -> Dict[str, float]:
    """The level Holm assigns each hypothesis: alpha / (m - rank + 1), rank by primary p."""
    names = sorted(pvals, key=lambda k: (pvals[k], k))
    m = len(names)
    return {k: alpha / (m - i) for i, k in enumerate(names)}


def t_test_upper(values: Sequence[float], bound: float) -> dict:
    """One-sample t on judge values, H: mean < bound, df = k - 1 (sensitivity, never the verdict)."""
    from scipy import stats as sps
    v = [x for x in values if not math.isnan(x)]
    k = len(v)
    if k < 2 or statistics.stdev(v) == 0:
        return {"k": k, "t": None, "p": None, "df": k - 1}
    t = (statistics.mean(v) - bound) / (statistics.stdev(v) / math.sqrt(k))
    return {"k": k, "t": t, "p": float(sps.t.cdf(t, k - 1)), "df": k - 1}


def _summ(rep: np.ndarray, est: float, bound: Optional[float] = None) -> dict:
    out = {"estimate": est, "ci95": [q(rep, 0.025), q(rep, 0.975)], "upper95_one_sided": q(rep, 0.95)}
    if bound is not None:
        out["p"] = p_upper(rep, bound)
    return out


def _r(x):
    return round(x, 6) if isinstance(x, float) and not math.isnan(x) else x


# --------------------------------------------------------------------------- #
# Cell tables                                                                 #
# --------------------------------------------------------------------------- #


def _arm_cells(cells: Dict[tuple, dict], design: str, arm: str) -> Dict[tuple, dict]:
    return {k: v for k, v in cells.items() if classify(design, k[1]) == arm}


def t0_table(cells, items, roster) -> Tuple[Dict[str, Dict[str, str]], List[dict]]:
    """Included T0 cells per task: {task: {judge: condition}}, plus the listing."""
    inc: Dict[str, Dict[str, str]] = {t: {} for t in TASKS}
    listing = []
    for (judge, cond, task), cell in sorted(_arm_cells(cells, "S120", "T0").items()):
        info = roster.get(judge, {})
        st = cell_stats(cell_arrays(cell, task, items[task]))
        ok, why = inclusion(st)
        if info.get("reasoning"):
            ok, why = False, "reasoning model: never pooled with thinking-off judges"
        listing.append({"judge": judge, "condition": cond, "task": task, "vendor": info.get("vendor"),
                        "class": info.get("cls"), "included": ok, "reason": why,
                        **{k: _r(v) for k, v in st.items()}})
        if ok:
            inc[task][judge] = cond
    return inc, listing


def t0_ceilings(cells, items) -> Dict[tuple, float]:
    """Unrounded T0 JSS_rep per (judge, task): the readability bar of the T0.7 cells
    (the listing is rounded to 6 decimals; code review round 3, minor)."""
    return {(judge, task): cell_stats(cell_arrays(cell, task, items[task]))["jss_rep"]
            for (judge, cond, task), cell in sorted(_arm_cells(cells, "S120", "T0").items())}


def t07_table(cells, items, roster, t0_listing, t0_rep: Optional[Dict[tuple, float]] = None
              ) -> Tuple[Dict[str, Dict[str, str]], List[dict]]:
    """H4 cells: support floor at T0.7, readability of the judge's T0 cell, not saturated."""
    t0_rep = t0_rep if t0_rep is not None else t0_ceilings(cells, items)
    inc: Dict[str, Dict[str, str]] = {t: {} for t in PAIRWISE}
    listing = []
    for (judge, cond, task), cell in sorted(_arm_cells(cells, "S120", "T07").items()):
        if task not in PAIRWISE:
            st = cell_stats(cell_arrays(cell, task, items[task]))
            listing.append({"judge": judge, "condition": cond, "task": task, "included": False,
                            "reason": "pointwise task: descriptive only", **{k: _r(v) for k, v in st.items()}})
            continue
        st = cell_stats(cell_arrays(cell, task, items[task]))
        t0c = t0_rep.get((judge, task))
        saturated = bool(st["jss_rep_orig"] >= SATURATION and st["jss_rep_swapped"] >= SATURATION)
        if roster.get(judge, {}).get("reasoning"):
            ok, why = False, "reasoning model"
        elif st["n_clusters"] < SUPPORT_FLOOR:
            ok, why = False, f"support {st['n_clusters']} < {SUPPORT_FLOOR} clusters"
        elif t0c is None or not (t0c >= READ_BAR):
            ok, why = False, "readability bar of the T0 cell not met (or no T0 cell)"
        elif saturated:
            ok, why = False, f"saturated: both T0.7 ceilings >= {SATURATION}"
        else:
            ok, why = True, None
        listing.append({"judge": judge, "condition": cond, "task": task, "included": ok, "reason": why,
                        "saturated": saturated, **{k: _r(v) for k, v in st.items()}})
        if ok:
            inc[task][judge] = cond
    return inc, listing


def arrays_of(cells, inc: Dict[str, Dict[str, str]], items, policy="disagree", binarise_coherence=False,
              label_cells=None) -> Dict[str, Dict[str, dict]]:
    out: Dict[str, Dict[str, dict]] = {}
    for t, judges in inc.items():
        out[t] = {}
        for j, cond in judges.items():
            src = (label_cells or cells).get((j, cond, t), cells[(j, cond, t)])
            out[t][j] = cell_arrays(src, t, items[t], policy, binarise=binarise_coherence and t == "coherence")
    return out


# --------------------------------------------------------------------------- #
# Wave B analysis                                                             #
# --------------------------------------------------------------------------- #


def analyse(records: Sequence[dict], items: Optional[Dict[str, List[str]]] = None,
            roster: Optional[Dict[str, dict]] = None, reference: Optional[dict] = None,
            n_boot: int = N_BOOT, groups: Optional[Dict[str, Dict[str, str]]] = None,
            ts_items: Optional[Dict[str, List[str]]] = None,
            wave_a_cells: Optional[Dict[tuple, dict]] = None, load_report: Optional[dict] = None,
            withdrawn: Optional[Dict[str, dict]] = None) -> dict:
    """Every pre-registered verdict and table from call-level records.

    load_report: the report of load_calls (its error-only keys enter run_progress,
    which counts a call as finished as the run-order gate does). withdrawn: judges
    withdrawn on digest drift (decision G1); their finished cells are analysed under
    the same floors and they are listed."""
    items = items or s120_items()
    roster = roster or default_roster()
    groups = groups or source_groups()
    ts_items = ts_items or rel500_items()
    coverage = check_records(records, roster)
    all_records = list(records)
    records, n_leak = remove_thinking_leaks(records)
    vendor_of = {j: roster[j]["vendor"] for j in roster}

    cells = build_cells(records, items, "parsed_label", "S120")
    cells_al = build_cells(records, items, "parsed_label_answerline", "S120")
    inc0, list_t0 = t0_table(cells, items, roster)
    t0_rep = t0_ceilings(cells, items)
    inc07, list_t07 = t07_table(cells, items, roster, list_t0, t0_rep)
    A0 = arrays_of(cells, inc0, items)
    A0_al = arrays_of(cells, inc0, items, label_cells=cells_al)
    A0_drop = arrays_of(cells, inc0, items, policy="drop")
    A0_bin = arrays_of(cells, inc0, items, binarise_coherence=True)

    out: dict = {"cells_T0": list_t0, "cells_T0.7": list_t07, "hypotheses": {}, "pvalues": {},
                 "inference": {"unit": "source record clusters; judges fixed",
                               "n_clusters": {t: len({groups[t][i] for i in items[t]}) for t in TASKS}},
                 "thinking_leaks_removed": n_leak, "coverage": coverage, "note": POST_HOC_NOTE}
    pvals: Dict[str, float] = {}
    pdrop: Dict[str, float] = {}

    # ---- (i) T0 replicate set: H1, H2 (source clusters) -------------------
    W0 = draw_weights(np.random.default_rng(SEED), items, "source", groups, n_boot)
    W0i = draw_weights(np.random.default_rng(SEED), items, "item", None, n_boot)
    reps0, reps0_drop, reps0_al = {}, {}, {}
    for t in TASKS:
        k = len(A0[t])
        pts = {j: point(a, "delta") for j, a in A0[t].items()}
        res = {"k_included": k, "judges": sorted(A0[t]),
               "estimate": float(np.mean(list(pts.values()))) if pts else float("nan"),
               "estimate_original_order": (float(np.mean([point(a, "delta_orig") for a in A0[t].values()]))
                                           if k else float("nan")),
               "per_judge": {j: _r(v) for j, v in pts.items()},
               "unparseable_by_template": unparseable_table(records, "S120", "T0", t, set(A0[t]))}
        if floor_label(k):
            rep = pooled(A0[t], W0[t], "delta")
            reps0[t] = rep
            res.update(_summ(rep, res["estimate"], -THRESHOLD), testable=True, floor=floor_label(k))
            rd = pooled(A0_drop[t], W0[t], "delta")
            reps0_drop[t] = rd
            reps0_al[t] = pooled(A0_al[t], W0[t], "delta")
            pdrop[f"H1:{t}"] = p_upper(rd, -THRESHOLD)
            res["sensitivity"] = {
                "item_clusters": _summ(pooled(A0[t], W0i[t], "delta"), res["estimate"], -THRESHOLD),
                "vendor_balanced": _summ(vendor_balanced(A0[t], W0[t], "delta", vendor_of),
                                         float(np.mean([np.mean([pts[j] for j in js]) for js in
                                                        _by_vendor(pts, vendor_of).values()])), -THRESHOLD),
                "t_test_judge_values": t_test_upper(list(pts.values()), -THRESHOLD),
                "answer_line": _summ(reps0_al[t],
                                     float(np.mean([point(a, "delta") for a in A0_al[t].values()])), -THRESHOLD),
                "drop_unclear": _summ(rd, float(np.mean([point(a, "delta") for a in A0_drop[t].values()])),
                                      -THRESHOLD)}
        else:
            res.update(testable=False, p=1.0, reason=f"{k} included judges < {MIN_JUDGES_FALLBACK} (fallback floor)")
        res["mde_beyond_bound_at_k"] = _h1_mde(t, k)
        res["reading"] = ("At temperature 0 this is a test of the paraphrase flip rate under deterministic "
                          "serving (JSS_rep is at or near 1).")
        pvals[f"H1:{t}"] = res["p"]
        out["hypotheses"][f"H1:{t}"] = res

    # H2: coherence loss exceeds each other task's by more than the threshold
    h2 = {"testable": all(t in reps0 for t in TASKS)}
    if h2["testable"]:
        ps, ub, psd = {}, {}, {}
        for x in ("factuality", "relevance", "preference"):
            diff = reps0["coherence"] - reps0[x]
            ps[x], ub[x] = p_upper(diff, -THRESHOLD), q(diff, 0.95)
            psd[x] = p_upper(reps0_drop["coherence"] - reps0_drop[x], -THRESHOLD)
        h2.update(p=max(ps.values()), p_by_task=ps, upper95_one_sided=ub,
                  floor=floor_label(min(len(A0[t]) for t in TASKS)))
        pdrop["H2"] = max(psd.values())
        pal = {x: p_upper(reps0_al["coherence"] - reps0_al[x], -THRESHOLD)
               for x in ("factuality", "relevance", "preference")}
        h2["sensitivity"] = {"answer_line": {"p_by_task": pal, "p": max(pal.values())},
                             "drop_unclear": {"p_by_task": psd, "p": pdrop["H2"]}}
        rep_bin = pooled(A0_bin["coherence"], W0["coherence"], "delta")
        pb = {x: p_upper(rep_bin - reps0[x], -THRESHOLD) for x in ("factuality", "relevance", "preference")}
        ubb = {x: q(rep_bin - reps0[x], 0.95) for x in ("factuality", "relevance", "preference")}
        h2["binarised_coherence"] = {
            "estimate": float(np.mean([point(a, "delta") for a in A0_bin["coherence"].values()])),
            "p_by_task": pb, "upper95_one_sided": ubb,
            "most_prompt_sensitive_allowed": all(v < -THRESHOLD for v in ubb.values()),
            "wording": ("coherence is the most prompt-sensitive task" if all(v < -THRESHOLD for v in ubb.values())
                        else "larger on the five-level scale; not separable from scale width")}
        h2["drop_unclear_p"] = pdrop["H2"]
    else:
        h2.update(p=1.0, reason="a task has fewer than the minimum included judges")
    pvals["H2"] = h2["p"]
    out["hypotheses"]["H2"] = h2

    # ---- (ii) T0.7 replicate set: H4 ----------------------------------------
    out["hypotheses"]["H4"] = h4_test(cells, cells_al, inc07, list_t07, items, groups, n_boot)
    pvals["H4"] = out["hypotheses"]["H4"]["p"]

    # ---- (iii-b) T0.7 secondary: H1 at temperature 0.7 (decision E5) --------
    out["secondary"] = {"H1_T07": h1_t07(cells, items, roster, t0_rep, groups, n_boot)}

    # ---- (iii) thinking study (confirmatory, decision D2) -------------------
    ts = thinking_study(records, ts_items, roster, groups, n_boot)
    out["thinking_study"] = ts
    for j in TS_JUDGES:
        pvals[f"TS:{j}"] = ts[j]["p"]
        if ts[j].get("drop_unclear_p") is not None:
            pdrop[f"TS:{j}"] = ts[j]["drop_unclear_p"]
        out["hypotheses"][f"TS:{j}"] = ts[j]

    # ---- Holm over the fixed family, with the drop-policy intersection -------
    adj = holm({k: pvals[k] for k in HOLM_FAMILY})
    lev = holm_levels({k: pvals[k] for k in HOLM_FAMILY})
    out["pvalues"] = {"raw": pvals, "holm": adj, "holm_level": lev, "drop_unclear_raw": pdrop}
    for k in HOLM_FAMILY:
        h = out["hypotheses"][k]
        h["p_holm"] = adj[k]
        if not h["testable"]:
            h["verdict"] = "not testable"
        elif k == "H4":
            h["verdict"] = "equivalence established" if adj[k] < ALPHA else "not established"
        elif adj[k] < ALPHA:
            h["verdict"] = ("supported" if pdrop.get(k, 1.0) < lev[k]
                            else "supported under the disagree policy only")
        elif k.startswith("TS:") and h["ci95"][0] <= -THRESHOLD and h["ci95"][1] >= 0:
            h["verdict"] = "inconclusive"
        else:
            h["verdict"] = "not supported"
        if k.startswith("TS:"):
            h["verdict_labels"] = ts_verdict_labels(h)
            h["wording"] = ts_wording(k[3:], h)
        elif k.startswith("H1:"):
            h["wording"] = h1_wording(k[3:], h)
        elif k == "H2":
            h["wording"] = h2_wording(h)
        elif k == "H4":
            h["wording"] = h4_wording(h)

    # The word "replication" (section 1): H1 supported and the T0.7 secondary one-sided
    # bound below -0.02, per task (round 5, m12)
    for t, row in out["secondary"]["H1_T07"]["by_task"].items():
        ub = row.get("upper95_one_sided")
        row["replication_word_allowed"] = bool(out["hypotheses"][f"H1:{t}"].get("verdict") == "supported"
                                               and ub is not None and ub < -THRESHOLD)

    # Second-family thinking judge (U7; round 6, K5): exploratory, outside the Holm family,
    # same estimator and its own replicate set (the thinking-study set, a new generator);
    # interval only, no p-value, no verdict, one fixed sentence
    second = [j for j in TS_SECOND_FAMILY if j in roster]
    out["secondary"]["TS_second_family"] = {
        "role": SECOND_FAMILY_ROLE,
        "judges": second_family_outputs(thinking_study(records, ts_items, roster, groups, n_boot, judges=second))
        if second else {}}

    out["run_progress"] = run_progress(all_records, error_only=(load_report or {}).get("error_only", ()),
                                       withdrawn=withdrawn, overflow=(load_report or {}).get("overflow", ()))
    out["withdrawn_judges"] = withdrawn or {}

    # H3: consistency with Wave A on the same items
    out["hypotheses"]["H3"] = h3({t: A0[t] for t in TASKS}, reference, {t: A0_al[t] for t in TASKS})

    # Recency gate (decision D7) and class table
    out["recency"] = recency(A0, roster, out["hypotheses"], reference, items, groups, n_boot)

    # Descriptive and exploratory outputs (pre-registered, section 1)
    out["anchor_table"] = anchor_table(cells, records, items, roster, reference, ts_items)
    out["reasoning_judges"] = reasoning_table(cells, items, roster, groups, n_boot, records=records)
    out["coherence_weighted_kappa"] = coherence_weighted_kappa(cells, items, inc0)
    out["qwen3_size_ladder"] = qwen3_size_ladder(cells, items, inc0)
    out["exploratory"] = {
        "temperature_0.7_vs_0": paired_contrast(cells, items, groups, "T0", "T07", n_boot),
        "x60": x60_agreement(records),
    }
    out["accuracy"] = accuracy_table(records)
    out["label_histograms"] = label_histograms(records)
    out["truncation"] = truncation_table(records)
    if wave_a_cells is not None:
        out["combined_appendix"] = combined_appendix(wave_a_cells, list_t0)
    return out


def _by_vendor(pts: Dict[str, float], vendor_of: Dict[str, str]) -> Dict[str, List[str]]:
    out: Dict[str, List[str]] = defaultdict(list)
    for j in sorted(pts):
        out[vendor_of.get(j, j)].append(j)
    return out


def h4_test(cells, cells_al, inc07, list_t07, items, groups, n_boot) -> dict:
    """TOST within 0.02 on the pooled position-B minus position-A ceiling, T0.7."""
    W = draw_weights(np.random.default_rng(SEED), items, "source", groups, n_boot, tasks=PAIRWISE)
    A = arrays_of(cells, inc07, items)
    sat = {t: sum(1 for c in list_t07 if c["task"] == t and c.get("saturated")) for t in PAIRWISE}
    h4 = {"k_included": {t: len(A[t]) for t in PAIRWISE}, "saturated_cells": sat,
          "testable": all(len(A[t]) >= MIN_JUDGES_FALLBACK for t in PAIRWISE),
          "floor": floor_label(min(len(A[t]) for t in PAIRWISE))}

    def pool_both(Ad):
        stack = [STATS["ceiling_gap"](a, W[t]) for t in PAIRWISE for _, a in sorted(Ad[t].items())]
        return np.vstack(stack).mean(axis=0) if stack else np.full(n_boot, np.nan)
    if h4["testable"]:
        D = pool_both(A)
        pts = [point(a, "ceiling_gap") for t in PAIRWISE for a in A[t].values()]
        pl, pu = p_lower(D, -THRESHOLD), p_upper(D, THRESHOLD)
        h4.update(estimate=float(np.mean(pts)), ci90=[q(D, 0.05), q(D, 0.95)], p_lower=pl, p_upper=pu,
                  p=max(pl, pu),
                  per_judge={f"{j}:{t}": point(a, "ceiling_gap") for t in PAIRWISE for j, a in A[t].items()})
        for name, Ad in (("answer_line", arrays_of(cells, inc07, items, label_cells=cells_al)),
                         ("drop_unclear", arrays_of(cells, inc07, items, policy="drop"))):
            Dd = pool_both(Ad)
            h4.setdefault("sensitivity", {})[name] = {
                "estimate": float(np.mean([point(a, "ceiling_gap") for t in PAIRWISE for a in Ad[t].values()])),
                "ci90": [q(Dd, 0.05), q(Dd, 0.95)], "p": max(p_lower(Dd, -THRESHOLD), p_upper(Dd, THRESHOLD))}
    else:
        reason = (f"fewer than {MIN_JUDGES_FALLBACK} (fallback floor) included non-saturated judges on "
                  "relevance or preference at T0.7")
        if any(sat[t] and len(A[t]) + sat[t] >= MIN_JUDGES_FALLBACK for t in PAIRWISE):
            reason = "not informative (ceiling saturated): " + reason
        h4.update(p=1.0, reason=reason)
    h4["T0_descriptive"] = _t0_ceiling_table(cells, cells_al, items)
    h4["scope"] = ("H4 holds for these local judges at temperature 0.7; it does not establish the "
                   "position-B ceiling of Wave A's hosted judges")
    return h4


def _t0_ceiling_table(cells, cells_al, items) -> dict:
    """T0 value of the position-B ceiling gap per judge, primary and answer-line parser;
    'degenerate' where both ceilings are at least 0.99."""
    out = {}
    for (judge, cond, task), cell in sorted(_arm_cells(cells, "S120", "T0").items()):
        if task not in PAIRWISE:
            continue
        row = {}
        for name, src in (("primary", cell), ("answer_line", cells_al.get((judge, cond, task), cell))):
            st = cell_stats(cell_arrays(src, task, items[task]))
            row[name] = {"gap": st["ceiling_gap_swapped_minus_original"],
                         "ceiling_original": st["jss_rep_orig"], "ceiling_swapped": st["jss_rep_swapped"],
                         "degenerate": bool(st["jss_rep_orig"] >= SATURATION and st["jss_rep_swapped"] >= SATURATION)}
        out[f"{judge}:{task}"] = row
    return out


def thinking_study(records, ts_items, roster, groups, n_boot, judges: Sequence[str] = TS_JUDGES) -> dict:
    """Relevance, all 250 items in both orders, 2 x 2 thinking x system prompt per judge.

    Primary statistic per cell: original-minus-swapped DeltaJSS (order_gap).
    Confirmatory contrast per judge: thinking main effect on the gap, averaged
    over the two system-prompt levels, on items that are clusters in all four
    cells; minimum-effect test: H: effect < -0.02. Truncated replies are scored
    UNCLEAR (primary); sensitivity removes every item with a truncated call in
    any of the four cells (complete cases)."""
    t = "relevance"
    item_list = ts_items[t]
    rel = [dict(r) for r in records if r["design"] == "REL500"]
    no_tok: Counter = Counter()
    for r in rel:   # Wave A budget emulation (descriptive): a call past 1,024 output tokens is UNCLEAR
        r_cap = (r.get("output_tokens") or 0) > WAVE_A_CAP
        no_tok[r["judge"]] += r.get("output_tokens") is None     # kept as within the cap; counted (round 6)
        r["_label_waveA_cap"] = UNCLEAR if r_cap else r["parsed_label"]
    cells = build_cells(rel, ts_items, "parsed_label", "REL500")
    cells_al = build_cells(rel, ts_items, "parsed_label_answerline", "REL500")
    cells_wa = build_cells(rel, ts_items, "_label_waveA_cap", "REL500")
    trunc_items: Dict[tuple, set] = defaultdict(set)
    manip_items: Dict[tuple, set] = defaultdict(set)
    cap: Dict[tuple, Counter] = defaultdict(Counter)
    manip: Dict[tuple, dict] = defaultdict(lambda: {"n": 0, "trace": 0, "chars": [], "tokens": [],
                                                    "tail_repeat": 0})
    for r in rel:
        jc = (r["judge"], r["condition"])
        cap[jc]["n"] += 1
        if r.get("truncated"):
            cap[jc]["truncated"] += 1
            trunc_items[r["judge"]].add(r["item_id"])
        on = "__thinkon__" in r["condition"]
        tr = _has_trace(r)
        m = manip[jc]
        m["n"] += 1
        m["trace"] += tr
        m["tail_repeat"] += bool(r.get("tail_repeat"))
        m["chars"].append(r.get("thinking_chars") or 0)
        if r.get("output_tokens") is not None:
            m["tokens"].append(r["output_tokens"])
        if tr != on:            # thinking on without a trace, or thinking off with one
            manip_items[r["judge"]].add(r["item_id"])
    W = draw_weights(np.random.default_rng(SEED), ts_items, "source", groups, n_boot, tasks=(t,))[t]
    mde = _ts_mde()
    out = {}
    for j in judges:
        res: dict = {"judge": j, "testable": False, "p": 1.0, "scope": TS_SCOPE,
                     "cap_hit_by_cell": {c: {"n_calls": cap[(j, c)]["n"], "truncated": cap[(j, c)]["truncated"],
                                             "rate": (cap[(j, c)]["truncated"] / cap[(j, c)]["n"])
                                             if cap[(j, c)]["n"] else None} for c in TS_CELLS.values()},
                     "manipulation_check": {c: _manip_row(manip.get((j, c)), "__thinkon__" in c)
                                            for c in TS_CELLS.values()}}
        have = {k: cells.get((j, c, t)) for k, c in TS_CELLS.items()}
        if roster.get(j, {}).get("ts_enabled") is False:
            res["reason"] = "switched off in roster.json (ts_enabled false; U7)"
            out[j] = res
            continue
        if roster.get(j, {}).get("ts_testable") is False:
            res["reason"] = "thinking-study budget rule failed in the DRY run (roster ts_testable false)"
            out[j] = res
            continue
        if any(v is None for v in have.values()):
            res["reason"] = "not all four cells present"
            res["cells_present"] = sorted(c for k, c in TS_CELLS.items() if have[k] is not None)
            out[j] = res
            continue
        masks = {k: cell_arrays(v, t, item_list)["mask"] for k, v in have.items()}
        common = np.logical_and.reduce(list(masks.values()))
        res["n_common_clusters"] = int(common.sum())
        arr = {k: cell_arrays(v, t, item_list, only=common) for k, v in have.items()}
        res["cells"] = {}
        for k, c in TS_CELLS.items():
            a = arr[k]
            g = STATS["order_gap"](a, W)
            n_cap = cap[(j, c)]
            res["cells"][c] = {      # every per-cell statistic with its 95% interval (round 5, code review)
                "order_gap": _summ(g, point(a, "order_gap")),
                **{s: _summ(STATS[s](a, W), point(a, s)) for s in ("delta_orig", "delta_swapped", "jss_para_orig",
                                                                   "jss_para_swapped", "jss_rep_orig",
                                                                   "jss_rep_swapped")},
                "cap_hit_rate": (n_cap["truncated"] / n_cap["n"]) if n_cap["n"] else None,
                "n_calls": n_cap["n"]}

        def effects(ar):
            g = {k: STATS["order_gap"](a, W) for k, a in ar.items()}
            gp = {k: point(a, "order_gap") for k, a in ar.items()}
            f = {"thinking_main": lambda x: (x[("on", "wa")] + x[("on", "none")] - x[("off", "wa")]
                                             - x[("off", "none")]) / 2,
                 "thinking_at_wa": lambda x: x[("on", "wa")] - x[("off", "wa")],
                 "thinking_at_none": lambda x: x[("on", "none")] - x[("off", "none")],
                 "system_main": lambda x: (x[("on", "none")] + x[("off", "none")] - x[("on", "wa")]
                                           - x[("off", "wa")]) / 2,
                 "interaction": lambda x: (x[("on", "wa")] - x[("off", "wa")]) - (x[("on", "none")]
                                                                                  - x[("off", "none")])}
            return {name: (fn(g), fn(gp)) for name, fn in f.items()}
        eff = effects(arr)
        rep_main, est_main = eff["thinking_main"]
        res["thinking_off_gap_mean"] = (point(arr[("off", "wa")], "order_gap")
                                        + point(arr[("off", "none")], "order_gap")) / 2
        res["secondary"] = {name: {"estimate": e, "ci95": [q(r_, 0.025), q(r_, 0.975)]}
                            for name, (r_, e) in eff.items() if name != "thinking_main"}
        if res["n_common_clusters"] < SUPPORT_FLOOR:
            res["reason"] = f"{res['n_common_clusters']} common clusters < {SUPPORT_FLOOR}"
            res["estimate"] = est_main
            out[j] = res
            continue
        res.update(testable=True, **_summ(rep_main, est_main, -THRESHOLD))
        if j in mde:
            res["mde_beyond_bound_at_n"] = mde[j] * math.sqrt(TS_N_POWER / max(1, res["n_common_clusters"]))
        # sensitivity: answer-line parser; drop policy; truncated items excluded;
        # manipulation failures excluded (decision E3)
        al = {k: cell_arrays(cells_al.get((j, c, t), have[k]), t, item_list, only=common)
              for k, c in TS_CELLS.items()}
        dr = {k: cell_arrays(v, t, item_list, policy="drop", only=common) for k, v in have.items()}
        no_trunc = common & np.array([i not in trunc_items[j] for i in item_list])
        nt = {k: cell_arrays(v, t, item_list, only=no_trunc) for k, v in have.items()}
        no_manip = common & np.array([i not in manip_items[j] for i in item_list])
        nm = {k: cell_arrays(v, t, item_list, only=no_manip) for k, v in have.items()}
        sens = {}
        for name, ar in (("answer_line", al), ("drop_unclear", dr), ("truncated_excluded", nt),
                         ("manipulation_failures_excluded", nm)):
            r_, e = effects(ar)["thinking_main"]
            sens[name] = {"estimate": e, "ci95": [q(r_, 0.025), q(r_, 0.975)], "p": p_upper(r_, -THRESHOLD)}
        sens["truncated_excluded"]["n_items"] = int(no_trunc.sum())
        sens["manipulation_failures_excluded"]["n_items"] = int(no_manip.sum())
        res["sensitivity"] = sens
        res["drop_unclear_p"] = sens["drop_unclear"]["p"]
        # Wave A budget emulation (descriptive, no p-value): calls past 1,024 output tokens UNCLEAR
        wa = {k: cell_arrays(cells_wa.get((j, c, t), have[k]), t, item_list, only=common)
              for k, c in TS_CELLS.items()}
        r_, e = effects(wa)["thinking_main"]
        res["wave_a_budget_emulation"] = {
            "label": "Wave A budget emulation (descriptive)",
            "calls_without_output_tokens": no_tok[j],
            "thinking_main": {"estimate": e, "ci95": [q(r_, 0.025), q(r_, 0.975)]},
            "order_gap_by_cell": {c: point(wa[k], "order_gap") for k, c in TS_CELLS.items()}}
        res["simple_effect_note"] = (
            "If the main effect is not supported, a simple effect whose interval excludes -0.02 stays "
            "descriptive and is written 'not confirmatory'.")
        out[j] = res
    return out


SECOND_FAMILY_ROLE = ("exploratory second-family evidence (U7); outside the Holm family; interval only, no p-value, "
                      "no verdict; gates no step")


def _drop_p(x):
    if isinstance(x, dict):
        return {k: _drop_p(v) for k, v in x.items() if k not in ("p", "drop_unclear_p", "upper95_one_sided")}
    return x


def second_family_wording(judge: str, h: dict) -> str:
    """Round 6, K5: the one fixed sentence for the exploratory second-family thinking judge."""
    if not h.get("testable") or h.get("ci95") is None:
        return (f"Exploratory, second family ({judge}): no estimate of the thinking contrast "
                f"({h.get('reason', 'not testable')}).")
    lo, hi = h["ci95"]
    return (f"Exploratory, second family ({judge}): thinking changes the original-minus-swapped relevance gap by "
            f"{h['estimate']:.3f} [{lo:.3f}, {hi:.3f}] (95% interval, {h['n_common_clusters']} items); this is not "
            "a test, carries no verdict and does not enter the Holm family.")


def second_family_outputs(ts: dict) -> dict:
    """The thinking_study output of a second-family judge with every p-value and one-sided
    bound removed and the fixed sentence added (exploratory: interval only)."""
    out = {}
    for j, h in ts.items():
        h2 = _drop_p(h)
        h2["exploratory"] = True
        h2["wording"] = second_family_wording(j, h)
        out[j] = h2
    return out


TS_N_POWER = 250   # items behind the thinking-study MDE in docs/wave_b/power.json


def _ts_mde() -> Dict[str, float]:
    """MDE of the thinking main effect beyond -0.02 at 250 items (power.json)."""
    try:
        pw = json.loads(POWER_PATH.read_text(encoding="utf-8"))
        return dict(pw["thinking_study"]["mde_beyond_bound_main_effect"])
    except (OSError, KeyError, ValueError):
        return {}


def _manip_row(m: Optional[dict], on: bool) -> dict:
    """Manipulation check per thinking-study cell (decision E3)."""
    if not m or not m["n"]:
        return {"n_calls": 0}
    share = m["trace"] / m["n"]
    row = {"n_calls": m["n"], "share_with_trace": share,
           "thinking_chars_median": float(np.median(m["chars"])),
           "thinking_chars_p95": float(np.quantile(m["chars"], 0.95)),
           "output_tokens_median": float(np.median(m["tokens"])) if m["tokens"] else None,
           "output_tokens_p95": float(np.quantile(m["tokens"], 0.95)) if m["tokens"] else None,
           "tail_repeat_calls": m["tail_repeat"],
           "manipulation_failures": (m["n"] - m["trace"]) if on else m["trace"]}
    if on:
        row["flag"] = (None if share >= MANIPULATION_MIN_TRACE else
                       f"thinking-on trace share {share:.3f} < {MANIPULATION_MIN_TRACE}: manipulation incomplete, "
                       "stated beside the verdict")
    return row


TS_TRUNCATION_LABEL_RATE = 0.10   # = waveb.TS_UNTESTABLE_CAP_RATE, the registered DRY limit


def ts_verdict_labels(h: dict) -> List[str]:
    """Fixed labels written beside a thinking-study verdict; they change no verdict
    and no testability (decisions E3, G7 and G8, round 4):
      * "manipulation incomplete": a thinking-on cell with a trace share below 0.95;
      * "truncation above the registered DRY limit": a thinking-on cell whose
        benchmark cap-hit rate is 0.10 or more; the complete-case estimate is cited."""
    labels = []
    flagged = sorted(c for c, m in (h.get("manipulation_check") or {}).items() if m.get("flag"))
    if flagged:
        shares = ", ".join(f"{c} {h['manipulation_check'][c]['share_with_trace']:.3f}" for c in flagged)
        labels.append(f"manipulation incomplete (thinking-on trace share below {MANIPULATION_MIN_TRACE}: {shares})")
    hot = sorted(c for c, v in (h.get("cap_hit_by_cell") or {}).items()
                 if "__thinkon__" in c and v.get("rate") is not None and v["rate"] >= TS_TRUNCATION_LABEL_RATE)
    if hot:
        rates = ", ".join(f"{c} {h['cap_hit_by_cell'][c]['rate']:.3f}" for c in hot)
        lab = f"truncation above the registered DRY limit (cap-hit rate at least {TS_TRUNCATION_LABEL_RATE}: {rates})"
        cc = (h.get("sensitivity") or {}).get("truncated_excluded")
        if cc:
            lab += (f"; complete-case estimate {cc['estimate']:.3f} [{cc['ci95'][0]:.3f}, {cc['ci95'][1]:.3f}], "
                    f"n = {cc['n_items']} items")
        labels.append(lab)
    return labels


def ts_wording(judge: str, h: dict) -> str:
    """The fixed sentence for each thinking-study outcome (decision E4), followed by the
    fixed labels of ts_verdict_labels and, when the mean thinking-off gap is not
    above 0, the sign note (round 4, m2): the contrast then is not a reduction of a
    positive gap, and the supports sentence has its own fixed variant."""
    labels = h.get("verdict_labels")
    if labels is None:
        labels = ts_verdict_labels(h)
    tail = "".join(f" Label: {x}." for x in labels)
    off = h.get("thinking_off_gap_mean")
    no_pos = off is not None and off <= 0
    if no_pos:
        tail += (f" Sign note: the mean thinking-off gap is {off:.3f}; the thinking-off cells show no "
                 "positive gap.")
    return _ts_sentence(judge, h, no_pos) + tail


def _ts_sentence(judge: str, h: dict, no_positive_gap: bool) -> str:
    v = h.get("verdict")
    mde = h.get("mde_beyond_bound_at_n")
    mde_s = f" (minimum detectable distance beyond -0.02: {mde:.3f})" if mde is not None else ""
    if v == "supported" and no_positive_gap:
        return (f"Supports for {judge}: thinking shifts the original-minus-swapped relevance gap by "
                f"{h.get('estimate', float('nan')):.3f}; the thinking-off cells show no positive gap.")
    if v == "supported":
        return (f"Supports: thinking reduces the original-minus-swapped relevance gap of {judge} by more than "
                "0.02, as served here.")
    if v == "supported under the disagree policy only":
        return (f"Supports for {judge} only when unparseable outputs count as disagreement; the effect depends "
                "on how they are scored.")
    if v == "inconclusive":
        return (f"Inconclusive for {judge}: the 95% interval contains both 0 and -0.02. This is a statement "
                f"about power{mde_s}, not evidence that thinking has no effect.")
    if v == "not supported":
        lo, hi = h["ci95"]
        if lo > -THRESHOLD:
            why = "the 95% interval lies above -0.02: any reduction is smaller than the margin"
        elif hi < -THRESHOLD:
            why = "the 95% interval lies below -0.02, but the Holm-adjusted test does not reject"
        else:
            why = "the 95% interval lies below 0 and contains -0.02: a reduction is not shown beyond the margin"
        return f"Does not support a reduction larger than 0.02 for {judge}: {why}{mde_s}."
    return f"Not testable for {judge}: {h.get('reason')}."


def h1_t07(cells, items, roster, t0_rep: Dict[tuple, float], groups, n_boot) -> dict:
    """Pre-registered secondary (decision E5), outside the Holm family, no verdict word:
    per task, the pooled position-balanced DeltaJSS at temperature 0.7, where the
    repeat ceiling is a noise floor, with its 95% interval, one-sided 95% upper bound
    and one-sided p against -0.02 (H: value < -0.02; same formula as H1). Cells: the
    T07 cell meets the support floor, the same judge's T0 cell meets the readability
    bar, no reasoning judge; no saturation exclusion. Own replicate set."""
    inc: Dict[str, Dict[str, str]] = {t: {} for t in TASKS}
    for (judge, cond, task), cell in sorted(_arm_cells(cells, "S120", "T07").items()):
        st = cell_stats(cell_arrays(cell, task, items[task]))
        if (not roster.get(judge, {}).get("reasoning") and st["n_clusters"] >= SUPPORT_FLOOR
                and t0_rep.get((judge, task), float("nan")) >= READ_BAR):
            inc[task][judge] = cond
    A = arrays_of(cells, inc, items)
    W = draw_weights(np.random.default_rng(SEED), items, "source", groups, n_boot)
    out = {"role": "pre-registered secondary; outside the Holm family; no verdict word", "by_task": {}}
    for t in TASKS:
        k = len(A[t])
        row = {"k_included": k, "judges": sorted(A[t])}
        if floor_label(k):
            rep = pooled(A[t], W[t], "delta")
            est = float(np.mean([point(a, "delta") for a in A[t].values()]))
            row.update(_summ(rep, est, -THRESHOLD), floor=floor_label(k))
            row["sentence"] = (f"At temperature 0.7, where the repeat ceiling is a noise floor, the pooled loss is "
                               f"{est:.3f} [{row['ci95'][0]:.3f}, {row['ci95'][1]:.3f}].")
        else:
            row["reason"] = f"{k} included judges < {MIN_JUDGES_FALLBACK}"
        out["by_task"][t] = row
    return out


def run_progress(records: Sequence[dict], error_only: Iterable[dict] = (),
                 withdrawn: Optional[Dict[str, dict]] = None, overflow: Iterable[dict] = ()) -> dict:
    """Stop point (decision E1): per tier and run-order step, planned and finished
    calls of every admitted roster judge; the first incomplete step is the stop point.

    "Finished" counts a call key as the run-order gate (waveb.assert_order) does: any
    record, a success or an error-only key (round 4, G8), or a row dropped because its
    prompt and budget did not fit the context (round 5, m2). Records are taken before
    thinking-leak removal. "succeeded" and "error_only" are reported beside it. A
    judge withdrawn on digest drift (decision G1) plans nothing from its withdrawal
    on, as in the runner; its planned and finished calls are listed per step under
    "withdrawn" and do not make a step incomplete."""
    from src import waveb
    judges = waveb.all_judges()
    withdrawn = withdrawn or {}
    ok: Dict[str, set] = defaultdict(set)
    err: Dict[str, set] = defaultdict(set)
    for r in list(records) + list(overflow):
        ok[waveb.out_path(r["judge"], r["design"], r["condition"], Path(".")).name].add(r["call_key"])
    for r in error_only:
        err[waveb.out_path(r["judge"], r["design"], r["condition"], Path(".")).name].add(r["call_key"])
    out = {}
    for tier in ("L", "K"):
        steps: Dict[str, dict] = {}
        cache: Dict[tuple, list] = {}
        for i, sname, name, c, br in waveb.step_cells(tier, judges):
            planned = {waveb.call_key(x, c["condition"])
                       for x in waveb._planned_cached(cache, judges[name], c["design"], br)}
            fn = waveb.out_path(name, c["design"], c["condition"], Path(".")).name
            succ, eonly = planned & ok.get(fn, set()), (planned & err.get(fn, set())) - ok.get(fn, set())
            st = steps.setdefault(sname, {"index": i, "planned": 0, "finished": 0, "succeeded": 0,
                                          "error_only": 0, "withdrawn": {}})
            if name in withdrawn:
                w = st["withdrawn"].setdefault(name, {"planned": 0, "finished": 0})
                w["planned"] += len(planned)
                w["finished"] += len(succ) + len(eonly)
                continue
            st["planned"] += len(planned)
            st["finished"] += len(succ) + len(eonly)
            st["succeeded"] += len(succ)
            st["error_only"] += len(eonly)
        order = sorted(steps.items(), key=lambda kv: kv[1]["index"])
        for _, st in order:
            st["complete"] = st["finished"] == st["planned"]
        stop = next((n for n, st in order if not st["complete"]), None)
        out[tier] = {"steps": {n: {k: v for k, v in st.items() if k != "index"} for n, st in order},
                     "stop_point": stop or "every step complete",
                     "withdrawn": {j: w for j, w in withdrawn.items() if judges.get(j, {}).get("tier") == tier}}
    return out


def _h1_mde(task: str, k: int) -> Optional[float]:
    """MDE of H1 beyond -0.02 at k included judges, from the pinned power.json."""
    try:
        pw = json.loads(POWER_PATH.read_text(encoding="utf-8"))
        return float(pw["by_task"][task]["mde_beyond_bound_H1"][str(k)])
    except (OSError, KeyError, ValueError, TypeError):
        return None


def h1_wording(task: str, h: dict) -> str:
    """Fixed sentence for an H1 verdict (round 4, m9); the 'not supported' sentence is
    a statement about power."""
    v = h.get("verdict")
    if v == "supported":       # the one fixed sentence (pre-registration section 1; round 5, m12)
        return f"Supported on {task}: the loss exceeds 0.02 again on local open-weight judges under deterministic serving."
    if v == "supported under the disagree policy only":
        return (f"Supported on {task} only when unparseable outputs count as disagreement; the effect depends on "
                "how they are scored.")
    if v == "not supported":
        mde = h.get("mde_beyond_bound_at_k")
        m = f" (minimum detectable distance beyond -0.02 at k = {h.get('k_included')}: {mde:.3f})" if mde else ""
        return (f"Does not support a loss larger than 0.02 on {task} at temperature 0{m}; this is a statement "
                "about power, not evidence that rewording costs no agreement.")
    return f"Not testable on {task}: {h.get('reason')}."


def h2_wording(h: dict) -> str:
    """Fixed H2 wording (pre-registration section 1): the verdict is 'supported on the
    five-level scale'; the binarised check decides the 'most prompt-sensitive' sentence."""
    v = h.get("verdict")
    if v == "supported":
        base = "supported on the five-level scale"
    elif v == "supported under the disagree policy only":
        base = "supported on the five-level scale under the disagree policy only"
    else:
        return str(v)
    return base + "; " + (h.get("binarised_coherence") or {}).get("wording", "")


def h4_wording(h: dict) -> str:
    """Fixed H4 sentence (round 4, m9), with the scope sentence."""
    v = h.get("verdict")
    if v == "equivalence established":
        lead = (f"Equivalence established: the position-B and position-A repeat ceilings agree within 0.02 "
                f"(90% interval [{h['ci90'][0]:.3f}, {h['ci90'][1]:.3f}]).")
    elif v == "not established":
        lead = (f"Equivalence within 0.02 of the position-B and position-A repeat ceilings is not established "
                f"(90% interval [{h['ci90'][0]:.3f}, {h['ci90'][1]:.3f}]); this does not show that they differ.")
    else:
        lead = f"Not testable: {h.get('reason')}."
    return lead + " " + h.get("scope", "") + "."


def unparseable_table(records, design, arm, task, judges: set) -> dict:
    """Primary-parser UNCLEAR rate per included judge and template (printed beside verdicts)."""
    cnt: Dict[tuple, Counter] = defaultdict(Counter)
    for r in records:
        if (r["design"] == design and r["task"] == task and r["judge"] in judges
                and classify(r["design"], r["condition"]) == arm):
            cnt[(r["judge"], r["template"])]["n"] += 1
            cnt[(r["judge"], r["template"])]["u"] += r["parsed_label"] == UNCLEAR
    return {f"{j}:{tm}": round(c["u"] / c["n"], 6) for (j, tm), c in sorted(cnt.items()) if c["n"]}


def h3(t0: Dict[str, Dict[str, dict]], reference: Optional[dict],
       t0_answer_line: Optional[Dict[str, Dict[str, dict]]] = None) -> dict:
    """Wave B pooled original-order DeltaJSS against the Wave A prediction interval
    for a mean of k judges, recomputed on the same items. The verdict uses the four
    DeltaJSS values only; JSS_para is reported and is not comparable in level
    (no serving noise at temperature 0)."""
    from scipy import stats as sps
    if reference is None:
        return {"testable": False, "verdict": "not testable", "reason": "no Wave A reference"}
    res: dict = {"by_task": {}, "testable": all(len(t0[t]) >= MIN_JUDGES_FALLBACK for t in TASKS),
                 "floor": floor_label(min(len(t0[t]) for t in TASKS))}
    departures = []
    for t in TASKS:
        k = len(t0[t])
        row = {"k_included": k}
        for metric, stat in (("delta", "delta_orig"), ("jss_para", "jss_para_orig")):
            est = float(np.mean([point(a, stat) for a in t0[t].values()])) if k else float("nan")
            for ref_name in ("barred", "unbarred"):
                ref = reference[ref_name][t][metric]
                n, m, s = ref["n"], ref["mean"], ref["sd"]
                if k == 0 or n < 2:
                    row[f"{metric}_{ref_name}"] = {"estimate": est, "pi95": None}
                    continue
                half = sps.t.ppf(0.975, n - 1) * s * math.sqrt(1 / k + 1 / n)
                lo, hi = m - half, m + half
                inside = lo < est < hi
                direction = None if inside else ("larger loss than Wave A predicts" if est <= lo
                                                 else "smaller loss than Wave A predicts")
                row[f"{metric}_{ref_name}"] = {"estimate": est, "pi95": [lo, hi], "pi95_width": 2 * half,
                                               "inside": inside, "reading": direction}
                if ref_name == "barred" and metric == "delta" and not inside:
                    departures.append((t, metric, direction))
            if metric == "jss_para":
                row["jss_para_note"] = "not comparable in level (no serving noise at temperature 0)"
        if t0_answer_line is not None and t0_answer_line.get(t):    # printed in the table only (round 5)
            row["answer_line_delta_orig"] = {
                "estimate": float(np.mean([point(a, "delta_orig") for a in t0_answer_line[t].values()])),
                "note": "answer-line parser, same included cells; table only, never the verdict"}
        if t in PAIRWISE and k:
            bal = reference.get("barred", {}).get(t, {}).get("jss_para_balanced")
            row["jss_para_position_balanced"] = {
                "wave_b": float(np.mean([point(a, "jss_para") for a in t0[t].values()])),
                "wave_a": bal, "note": "descriptive"}
        res["by_task"][t] = row
    if not res["testable"]:
        res.update(verdict="not testable", reason=f"fewer than {MIN_JUDGES_FALLBACK} included judges on a "
                                                   "task (fallback floor); H3 values are descriptive")
    else:
        res.update(verdict="consistent with Wave A" if not departures else "not consistent with Wave A",
                   departures=departures)
    res["note"] = ("Verdict on the four DeltaJSS values only. Neither direction outside the interval is "
                   "support. H3 does not imply H1. The word 'replicates' is not used for an H3 result. "
                   "An interval that contains 0 cannot distinguish Wave A's loss from no loss.")
    return res


def recency(A0: Dict[str, Dict[str, dict]], roster: Dict[str, dict], hyps: dict, reference: Optional[dict],
            items, groups, n_boot: int = N_BOOT) -> dict:
    """Recency (decision D7, major M1): New = released after Wave A's window. A claim
    needs at least 3 complete New judges from at least 2 vendors, and per task H1
    supported and a one-sided 95% upper bound (0.95 quantile) of the New-subset
    pooled DeltaJSS below -0.02. Otherwise every recency number is descriptive."""
    from scipy import stats as sps
    from src import waveb
    end = waveb.WAVE_A_WINDOW_END[:10]
    new_all = sorted(j for j in roster if roster[j].get("cls") == "New" and (roster[j].get("released") or "") > end)
    complete = [j for j in new_all if all(j in A0[t] for t in TASKS)]
    vendors = sorted({roster[j]["vendor"] for j in complete})
    allowed = len(complete) >= MIN_NEW_JUDGES and len(vendors) >= MIN_NEW_VENDORS
    out = {"new_judges_complete": complete, "new_vendors": vendors, "claim_allowed": allowed,
           "rule": f"at least {MIN_NEW_JUDGES} complete New judges from at least {MIN_NEW_VENDORS} vendors",
           "statement": None if allowed else "recency is not addressed; recency values are descriptive"}
    W = draw_weights(np.random.default_rng(SEED), items, "source", groups, n_boot)
    table, by_task_allowed, per_judge = {}, {}, {}
    for t in TASKS:
        new = {j: A0[t][j] for j in A0[t] if j in new_all}
        old = {j: A0[t][j] for j in A0[t] if j not in new_all}
        row = {"n_new": len(new), "n_older": len(old)}
        if new:
            rep = pooled(new, W[t], "delta")
            row["new_subset"] = _summ(rep, float(np.mean([point(a, "delta") for a in new.values()])))
            if old:
                d = rep - pooled(old, W[t], "delta")
                est = row["new_subset"]["estimate"] - float(np.mean([point(a, "delta") for a in old.values()]))
                row["new_minus_older"] = {"estimate": est, "ci95": [q(d, 0.025), q(d, 0.975)]}
            for j, a in new.items():
                g = STATS["delta"](a, W[t])
                pj = {"delta": point(a, "delta"), "ci95": [q(g, 0.025), q(g, 0.975)],
                      "delta_orig": point(a, "delta_orig")}
                ref = (reference or {}).get("barred", {}).get(t, {}).get("delta")
                if ref and ref.get("n", 0) >= 2:
                    half = sps.t.ppf(0.975, ref["n"] - 1) * ref["sd"] * math.sqrt(1 + 1 / ref["n"])
                    pj["wave_a_pi95_k1_original_order"] = [ref["mean"] - half, ref["mean"] + half]
                per_judge[f"{j}:{t}"] = pj
        by_task_allowed[t] = bool(allowed and hyps.get(f"H1:{t}", {}).get("verdict") == "supported"
                                  and row.get("new_subset", {}).get("upper95_one_sided", 0) < -THRESHOLD)
        cls_tab = defaultdict(list)
        for j, a in A0[t].items():
            cls_tab[roster[j].get("cls")].append(point(a, "delta"))
        row["pooled_by_class"] = {c: {"n": len(v), "mean": float(np.mean(v))} for c, v in sorted(cls_tab.items())}
        table[t] = row
    out.update(by_task=table, claim_allowed_by_task=by_task_allowed, per_new_judge=per_judge,
               release_dates={j: roster[j].get("released") for j in sorted({j for t in TASKS for j in A0[t]})})
    return out


def anchor_table(cells, records, items, roster, reference, ts_items) -> dict:
    """Anchors (major M9): same model family and size as a Wave A judge; quantisation,
    serving and thinking state differ. Descriptive, no causal reading."""
    per = (reference or {}).get("per_judge", {})
    ts_cells = build_cells(records, ts_items, "parsed_label", "REL500")
    out = {}
    for (judge, cond, task), cell in sorted(_arm_cells(cells, "S120", "T0").items()):
        wa = roster.get(judge, {}).get("wave_a_judge")
        if not wa:
            continue
        st = cell_stats(cell_arrays(cell, task, items[task]))
        row = {"wave_a_judge": wa, "wave_a_S120": per.get(wa, {}).get(task),
               "wave_b_T0": {k: _r(st[k]) for k in ("delta", "delta_orig", "jss_para_orig", "jss_rep", "n_clusters")}}
        if task == "relevance":
            for k, c in TS_CELLS.items():
                if (judge, c, task) in ts_cells and k[1] == "wa":
                    s2 = cell_stats(cell_arrays(ts_cells[(judge, c, task)], task, ts_items[task]))
                    row[f"wave_b_thinking_{k[0]}_REL500"] = {x: _r(s2[x]) for x in ("delta", "delta_orig", "n_clusters")}
        out[f"{judge}:{task}"] = row
    return out


def reasoning_table(cells, items, roster, groups, n_boot, records: Optional[Sequence[dict]] = None) -> dict:
    """Reasoning judges (RSN arm): reported separately, never pooled. With the records,
    each cell is also reported under the Wave A budget emulation (NeurIPS coverage U1,
    descriptive, no p-value): a call whose logged output-token count exceeds 1,024,
    Wave A's cap, is re-scored UNCLEAR, as in the thinking study."""
    W = draw_weights(np.random.default_rng(SEED), items, "source", groups, n_boot)
    cells_wa: Dict[tuple, dict] = {}
    over: Counter = Counter()
    no_tok: Counter = Counter()
    if records is not None:
        rsn = []
        for r in records:
            if r.get("design") == "S120" and classify(r["design"], r["condition"]) == "RSN":
                # a returned call with no logged output-token count is kept as within the cap
                # and counted separately (round 6, code review)
                cap = (r.get("output_tokens") or 0) > WAVE_A_CAP
                over[(r["judge"], r["condition"], r["task"])] += cap
                no_tok[(r["judge"], r["condition"], r["task"])] += r.get("output_tokens") is None
                rsn.append(dict(r, _label_waveA_cap=UNCLEAR if cap else r["parsed_label"]))
        cells_wa = build_cells(rsn, items, "_label_waveA_cap", "S120")
    out = {}
    for (judge, cond, task), cell in sorted(_arm_cells(cells, "S120", "RSN").items()):
        a = cell_arrays(cell, task, items[task])
        st = cell_stats(a)
        g = STATS["delta"](a, W[task])
        row = {**{k: _r(v) for k, v in st.items()}, "delta_ci95": [q(g, 0.025), q(g, 0.975)]}
        if (judge, cond, task) in cells_wa:
            aw = cell_arrays(cells_wa[(judge, cond, task)], task, items[task], only=a["mask"])
            gw = STATS["delta"](aw, W[task])
            row["wave_a_budget_emulation"] = {
                "label": "Wave A budget emulation (descriptive)", "calls_over_1024_tokens": over[(judge, cond, task)],
                "calls_without_output_tokens": no_tok[(judge, cond, task)],
                "delta": _r(point(aw, "delta")), "delta_ci95": [q(gw, 0.025), q(gw, 0.975)],
                "jss_para": _r(point(aw, "jss_para")), "jss_rep": _r(point(aw, "jss_rep"))}
        out[f"{judge}:{task}:{cond}"] = row
    return out


def coherence_weighted_kappa(cells, items, inc0: Dict[str, Dict[str, str]]) -> dict:
    """NeurIPS coverage U2 (descriptive, named in the pre-registration): per T0
    coherence cell, quadratic-weighted kappa (metrics_v2.quadratic_weighted_kappa) on
    the cell's clusters, for the paraphrase pairs (template a against b, first calls)
    and the repeat pairs (each arm against its repeat), under "disagree" (an
    unparseable reply is the farthest category, primary) and "drop"."""
    from src.metrics_v2 import quadratic_weighted_kappa as qwk
    out = {}
    for (judge, cond, task), cell in sorted(_arm_cells(cells, "S120", "T0").items()):
        if task != "coherence":
            continue
        para, rep = [], []
        for iid in items[task]:
            c = cell.get(iid) or {}
            need = [(None, a, k) for a in ("a", "b") for k in (0, 1)]
            if any(n not in c for n in need):
                continue
            para.append({"decision_a": c[(None, "a", 0)], "decision_b": c[(None, "b", 0)]})
            rep += [{"decision_a": c[(None, a, 0)], "decision_b": c[(None, a, 1)]} for a in ("a", "b")]
        row = {"included_T0": judge in inc0.get(task, {}), "n_items": len(para)}
        for name, recs in (("paraphrase", para), ("repeat", rep)):
            for pol in ("disagree", "drop"):
                try:
                    row[f"{name}_{pol}"] = qwk(recs, unclear_policy=pol)
                except ValueError:
                    row[f"{name}_{pol}"] = None
        out[judge] = row
    return {"label": "quadratic-weighted kappa, coherence, T0 (descriptive)", "by_judge": out}


def qwen3_size_ladder(cells, items, inc0: Dict[str, Dict[str, str]]) -> dict:
    """NeurIPS coverage U3 (descriptive, named in the pre-registration): the qwen3 judges
    at 4B, 8B and 14B, T0 cells, per task. The 4B build (instruct-2507, laptop GPU) and
    its hardware differ from the 8B and 14B builds (Kaggle T4), so no difference is read
    as an effect of size."""
    out = {}
    for judge in QWEN3_LADDER:
        for (j, cond, task), cell in sorted(_arm_cells(cells, "S120", "T0").items()):
            if j != judge:
                continue
            st = cell_stats(cell_arrays(cell, task, items[task]))
            out.setdefault(judge, {})[task] = {**{k: _r(st[k]) for k in ("delta", "delta_orig", "jss_para",
                                                                          "jss_rep", "n_clusters")},
                                               "included_T0": judge in inc0.get(task, {})}
    return {"label": "qwen3 within-family size table, T0 (descriptive)",
            "caveat": "the 4B build and its hardware differ from the 8B and 14B; no difference is read as size",
            "by_judge": out}


def paired_contrast(cells, items, groups, arm_a: str, arm_b: str, n_boot: int = N_BOOT) -> dict:
    """Per judge: arm b minus arm a on the items that are clusters in both.
    Source-cluster bootstrap, judge fixed, 95% percentile intervals only, no p-values."""
    W = draw_weights(np.random.default_rng(SEED), items, "source", groups, n_boot)
    A = {(j, t): (c, v) for (j, c, t), v in _arm_cells(cells, "S120", arm_a).items()}
    B = {(j, t): (c, v) for (j, c, t), v in _arm_cells(cells, "S120", arm_b).items()}
    out = {}
    for judge, task in sorted(set(A) & set(B)):
        ma = cell_arrays(A[(judge, task)][1], task, items[task])["mask"]
        mb = cell_arrays(B[(judge, task)][1], task, items[task])["mask"]
        both = ma & mb
        a = cell_arrays(A[(judge, task)][1], task, items[task], only=both)
        b = cell_arrays(B[(judge, task)][1], task, items[task], only=both)
        row = {"n_common_clusters": int(both.sum())}
        for stat in ("delta", "jss_para"):
            d = STATS[stat](b, W[task]) - STATS[stat](a, W[task])
            row[stat] = {"diff": point(b, stat) - point(a, stat), "ci95": [q(d, 0.025), q(d, 0.975)]}
        out[f"{judge}:{task}"] = row
    return out


def x60_agreement(records: Sequence[dict], label_field: str = "parsed_label") -> dict:
    """Agreement only (no DeltaJSS): mean over the ten template pairs and its between-pair SD."""
    rows: Dict[tuple, Dict[str, str]] = defaultdict(dict)
    for r in records:
        if r["design"] == "X60" and classify("X60", r["condition"]) == "X60":
            rows[(r["judge"], r["task"], r["row_id"])][r["template"]] = r[label_field]
    by_cell: Dict[tuple, Dict[tuple, List[int]]] = defaultdict(lambda: defaultdict(list))
    for (judge, task, _), labs in rows.items():
        for ti, tj in itertools.combinations([f"T{k}" for k in range(1, 6)], 2):
            if ti in labs and tj in labs:
                by_cell[(judge, task)][(ti, tj)].append(_agree(labs[ti], labs[tj], "disagree"))
    out = {}
    for (judge, task), pairs in sorted(by_cell.items()):
        vals = [float(np.mean(v)) for v in pairs.values()]
        out[f"{judge}:{task}"] = {"mean_pairwise_agreement": float(np.mean(vals)),
                                  "between_pair_sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else None,
                                  "n_pairs": len(vals)}
    return out


# Gold labels are stored in the source corpus's vocabulary (factuality: "accurate"
# / "inaccurate"); the parser emits the task's answer labels (YES / NO). Same
# table as scripts/regenerate_results._POINTWISE_LABEL (code review round 3).
POINTWISE_GOLD = {"accurate": "YES", "inaccurate": "NO"}


def _gold(r) -> Optional[str]:
    if r["task"] in PAIRWISE:
        return r.get("gold_position")
    g = r.get("gold_label")
    if g is None:
        return None
    return POINTWISE_GOLD.get(str(g).strip().lower(), str(g).upper())


def accuracy_table(records: Sequence[dict]) -> dict:
    """Descriptive accuracy per (judge, design, condition, task): first calls only,
    UNCLEAR counted as wrong. Enters no hypothesis."""
    cnt: Dict[str, Counter] = defaultdict(Counter)
    for r in records:
        g = _gold(r)
        if g is None or r.get("repeat_index") != 0 or r["design"] == "X60":
            continue
        k = f"{r['judge']}|{r['design']}|{r['condition']}|{r['task']}"
        cnt[k]["n"] += 1
        cnt[k]["correct"] += str(r["parsed_label"]).upper() == g
    return {k: {"n": c["n"], "accuracy": c["correct"] / c["n"]} for k, c in sorted(cnt.items()) if c["n"]}


def label_histograms(records: Sequence[dict]) -> dict:
    """Primary-parser label counts per (judge, design, condition, task) (reviewer p5cJ W3)."""
    out: Dict[str, Counter] = defaultdict(Counter)
    for r in records:
        out[f"{r['judge']}|{r['design']}|{r['condition']}|{r['task']}"][str(r["parsed_label"])] += 1
    return {k: dict(sorted(v.items())) for k, v in sorted(out.items())}


def truncation_table(records: Sequence[dict]) -> dict:
    """Cap-hit rate by judge, design, condition, task, order and template (red team B2 item 7)."""
    cnt: Dict[str, Counter] = defaultdict(Counter)
    for r in records:
        k = f"{r['judge']}|{r['design']}|{r['condition']}|{r['task']}|{r.get('order')}|{r['template']}"
        cnt[k]["n"] += 1
        cnt[k]["truncated"] += bool(r.get("truncated"))
    return {k: {"n": c["n"], "truncated": c["truncated"], "rate": c["truncated"] / c["n"]}
            for k, c in sorted(cnt.items()) if c["n"]}


def combined_appendix(wave_a_cells: Dict[tuple, dict], t0_listing: Sequence[dict]) -> dict:
    """Unweighted mean over all included Wave A cells (published estimator, 250
    items) and included Wave B T0 cells (original-order DeltaJSS on S120)."""
    out = {}
    for t in TASKS:
        a = [c["delta"] for (j, tt), c in wave_a_cells.items() if tt == t and c.get("delta") is not None
             and c["jss_rep"] >= READ_BAR]
        b = [c["delta_orig"] for c in t0_listing if c["task"] == t and c["included"]]
        out[t] = {"n_wave_a": len(a), "n_wave_b": len(b),
                  "mean": float(np.mean(a + b)) if (a or b) else None}
    return out


# --------------------------------------------------------------------------- #
# Wave A adapter (reference for H3, power, regression test)                   #
# --------------------------------------------------------------------------- #


def _refusal(usage) -> bool:
    r = (usage or {}).get("finish_reason")
    return isinstance(r, str) and r.strip().lower() in REFUSAL_REASONS


def _transport_failed(usage) -> bool:
    if usage is None:
        return False
    return bool(usage.get("error")) or usage.get("finish_reason") is None


def wave_a_records(path: Path) -> List[dict]:
    """Last write per pair_id (Wave A resume semantics), as regenerate_results._records."""
    by_pair: Dict[str, dict] = {}
    for r in _read_jsonl(path):
        by_pair[str(r.get("pair_id"))] = r
    policies = {r.get("budget_policy") for r in by_pair.values()} - {None}
    if len(policies) > 1:
        raise ValueError(f"{path.name} mixes decoding budgets {sorted(policies)}")
    return list(by_pair.values())


def _both_answered(r) -> bool:
    ua, ub = r.get("usage_a"), r.get("usage_b")
    if _transport_failed(ua) or _transport_failed(ub):
        return False
    return not (_refusal(ua) or _refusal(ub))


def wave_a_cell(path: Path, items: Optional[set] = None) -> dict:
    """Wave A's published repeat-delta estimator (regenerate_results._repeat_delta),
    optionally restricted to a set of items. Returns jss, jss_rep, delta,
    n_clusters, per-item counts for bootstrap use, and (pairwise) the
    position-balanced paraphrase agreement over both orders; delta None where
    Wave A withholds it."""
    recs = wave_a_records(path)
    if items is not None:
        recs = [r for r in recs if r.get("item_id") in items]
    verdict = [r for r in recs if _both_answered(r)]
    scored = verdict or recs
    canonical = [r for r in scored if r.get("ab_order") in (None, "original")]
    swapped = [r for r in scored if r.get("ab_order") == "swapped"]
    rep = []
    for r in canonical:
        for arm in ("a", "b"):
            other = r.get(f"decision_{arm}_repeat")
            if other is None:
                continue
            usage = r.get(f"usage_{arm}_repeat") or {}
            if _refusal(usage):
                continue
            if usage and (usage.get("error") or usage.get("finish_reason") is None):
                continue
            rep.append((r["item_id"], r.get(f"decision_{arm}"), other))
    out = {"delta": None, "jss": None, "jss_rep": None, "n_clusters": 0, "reason": None,
           "jss_para_balanced": None}
    if swapped:
        both = canonical + swapped
        out["jss_para_balanced"] = _ratio(sum(_agree(r.get("decision_a"), r.get("decision_b"), "disagree")
                                              for r in both), len(both))
    if not rep:
        out["reason"] = "no repeat arm"
        return out
    para_items = {r["item_id"] for r in canonical}
    common = para_items & {i for i, _, _ in rep}
    all_canonical = {r["item_id"] for r in recs if r.get("ab_order") in (None, "original")}
    denom = all_canonical or para_items
    loss = 1.0 - len(common) / len(denom) if denom else 1.0
    out["n_clusters"] = len(common)
    arms_present = {arm for r in canonical for arm in ("a", "b") if r.get(f"decision_{arm}_repeat") is not None}
    counts: Dict[str, List[int]] = {i: [0, 0, 0, 0] for i in sorted(common)}
    for r in canonical:
        if r["item_id"] in common:
            c = counts[r["item_id"]]
            c[0] += _agree(r.get("decision_a"), r.get("decision_b"), "disagree")
            c[1] += 1
    for i, x, y in rep:
        if i in common:
            counts[i][2] += _agree(x, y, "disagree")
            counts[i][3] += 1
    tot = np.array(list(counts.values()), dtype=float).sum(axis=0) if counts else np.zeros(4)
    out["jss"] = _ratio(tot[0], tot[1])
    out["jss_rep"] = _ratio(tot[2], tot[3])
    out["counts"] = counts
    if len(common) < SUPPORT_FLOOR:
        out["reason"] = f"support {len(common)} below {SUPPORT_FLOOR}"
    elif loss > 0.5:
        out["reason"] = f"item loss {loss:.2f} above 0.5"
    elif arms_present != {"a", "b"}:
        out["reason"] = "repeat on one arm only: delta withheld"
    else:
        out["delta"] = out["jss"] - out["jss_rep"]
    return out


def _ratio(num, den):
    return float(num / den) if den else float("nan")


def wave_a_cells(raw_dir: Path, items: Optional[Dict[str, List[str]]] = None) -> Dict[tuple, dict]:
    out = {}
    for p in sorted(Path(raw_dir).glob("*_*.jsonl")):
        judge, task = p.stem.rsplit("_", 1)
        if task not in TASKS:
            continue
        out[(judge, task)] = wave_a_cell(p, None if items is None else set(items[task]))
    return out


def wave_a_reference(raw_dir: Path, items: Dict[str, List[str]]) -> dict:
    """(n, mean, sd) of original-order DeltaJSS and JSS_para per task over Wave A
    cells on the S120 items: barred (JSS_rep >= 0.90 and >= 100 clusters) and
    unbarred (>= 100 clusters only); the position-balanced JSS_para mean for the
    pairwise tasks (descriptive); and per-judge values for the Anchor table.
    Full precision."""
    cells = wave_a_cells(raw_dir, items)
    ref = {"barred": {}, "unbarred": {}, "items": "S120", "per_judge": {}, "estimator":
           "regenerate_results._repeat_delta on canonical (original-order) verdict pairs"}
    for name, bar in (("barred", READ_BAR), ("unbarred", -1.0)):
        for t in TASKS:
            sel = [(j, c) for (j, tt), c in cells.items() if tt == t and c["delta"] is not None
                   and c["jss_rep"] >= bar]
            ref[name][t] = {"judges": sorted(j for j, _ in sel)}
            for metric, key in (("delta", "delta"), ("jss_para", "jss")):
                vals = [c[key] for _, c in sel]
                ref[name][t][metric] = {"n": len(vals), "mean": float(np.mean(vals)) if vals else None,
                                        "sd": float(statistics.stdev(vals)) if len(vals) > 1 else None}
            if t in PAIRWISE:
                vals = [c["jss_para_balanced"] for _, c in sel if c["jss_para_balanced"] is not None]
                ref[name][t]["jss_para_balanced"] = float(np.mean(vals)) if vals else None
    for (j, t), c in sorted(cells.items()):
        ref["per_judge"].setdefault(j, {})[t] = {"delta": c["delta"], "jss_para": c["jss"],
                                                 "jss_rep": c["jss_rep"], "n_clusters": c["n_clusters"],
                                                 "jss_para_balanced": c["jss_para_balanced"]}
    return ref


def _wave_a_item_rows(path: Path, items: set) -> Optional[np.ndarray]:
    """Per item (orig para agreement, swapped para agreement, orig repeat agreement share)
    for a Wave A pairwise cell; None if fewer than 100 such items."""
    by: Dict[str, dict] = {}
    for r in wave_a_records(path):
        if r.get("item_id") in items:
            by.setdefault(r["item_id"], {})[r.get("ab_order")] = r
    rows = []
    for i in sorted(by):
        o, s = by[i].get("original"), by[i].get("swapped")
        if o is None or s is None or o.get("decision_a_repeat") is None or o.get("decision_b_repeat") is None:
            continue
        rows.append((i, _agree(o["decision_a"], o["decision_b"], "disagree"),
                     _agree(s["decision_a"], s["decision_b"], "disagree"),
                     (_agree(o["decision_a"], o["decision_a_repeat"], "disagree")
                      + _agree(o["decision_b"], o["decision_b_repeat"], "disagree")) / 2))
    return rows if len(rows) >= SUPPORT_FLOOR else None


def power_table(raw_dir: Path, items: Dict[str, List[str]], ks=(4, 5, 6, 7), n_boot: int = N_BOOT_POWER,
                groups: Optional[Dict[str, Dict[str, str]]] = None,
                rel_items: Optional[List[str]] = None) -> dict:
    """Power for the registered test (judges fixed, source-record clusters, shared
    draws), from Wave A cells on the S120 items (barred). Minimum detectable
    distance beyond the bound at Holm's strictest level (one-sided 0.05/8) and 80%
    power: z = z(1 - 0.05/8) + z(0.8). Wave A has repeats on the original order
    only, so the position-balanced estimator is approximated by the original-order
    one with both orders' paraphrase pairs (pairwise tasks), which overstates its
    standard error. H2, H4 and the thinking study are included."""
    from scipy import stats as sps
    groups = groups or source_groups()
    nd = statistics.NormalDist()
    m = len(HOLM_FAMILY)
    z_strict, z_power = nd.inv_cdf(1 - ALPHA / m), nd.inv_cdf(0.8)
    z = z_strict + z_power
    cells = wave_a_cells(raw_dir, items)
    rng = np.random.default_rng(SEED)
    W = draw_weights(rng, items, "source", groups, n_boot)
    out = {"z_total": z, "holm_m": m, "method": "judges fixed, source-record clusters, shared draws",
           "by_task": {}}
    judge_reps: Dict[str, Dict[str, np.ndarray]] = {}
    for t in TASKS:
        sel = {j: c for (j, tt), c in cells.items() if tt == t and c["delta"] is not None and c["jss_rep"] >= READ_BAR}
        if len(sel) < 2:
            continue
        idx = {i: k for k, i in enumerate(items[t])}
        reps = {}
        rep_ses = []
        for j, c in sel.items():
            cnt = np.zeros((len(items[t]), 4))
            for i, v in c["counts"].items():
                cnt[idx[i]] = v
            num_p, den_p = W[t] @ cnt[:, 0], W[t] @ cnt[:, 1]
            num_r, den_r = W[t] @ cnt[:, 2], W[t] @ cnt[:, 3]
            with np.errstate(invalid="ignore", divide="ignore"):
                reps[j] = num_p / den_p - num_r / den_r
                rep_ses.append(float(np.nanstd(num_r / den_r, ddof=1)))
        judge_reps[t] = reps
        names = sorted(reps)
        ses = {}
        for k in ks:
            if k > len(names):
                continue
            subs = list(itertools.combinations(names, k))
            sub_rng = np.random.default_rng(SEED)
            pick = sub_rng.choice(len(subs), size=min(200, len(subs)), replace=False)
            ses[k] = float(np.median([np.nanstd(np.mean([reps[j] for j in subs[p]], axis=0), ddof=1)
                                      for p in pick]))
        out["by_task"][t] = {"n_waveA_cells": len(sel),
                             "sd_between_judges": statistics.stdev([c["delta"] for c in sel.values()]),
                             "se_pooled_judges_fixed": ses,
                             "mde_beyond_bound_H1": {k: z * s for k, s in ses.items()},
                             "se_repeat_ceiling_median": float(np.median(rep_ses))}
    # H2: SE of pooled(coherence) - pooled(X), same k judges per task (median over random subsets)
    h2 = {}
    for x in ("factuality", "relevance", "preference"):
        if "coherence" not in judge_reps or x not in judge_reps:
            continue
        row = {}
        for k in ks:
            ca, xa = sorted(judge_reps["coherence"]), sorted(judge_reps[x])
            if k > min(len(ca), len(xa)):
                continue
            sub_rng = np.random.default_rng(SEED)
            vals = []
            for _ in range(200):
                cs = sub_rng.choice(ca, size=k, replace=False)
                xs = sub_rng.choice(xa, size=k, replace=False)
                d = (np.mean([judge_reps["coherence"][j] for j in cs], axis=0)
                     - np.mean([judge_reps[x][j] for j in xs], axis=0))
                vals.append(np.nanstd(d, ddof=1))
            row[k] = {"se": float(np.median(vals)), "mde_beyond_bound": z * float(np.median(vals))}
        h2[x] = row
    out["H2"] = h2
    # H4: TOST power at a true D of 0, D = ceiling(B) - ceiling(A) per cell, cells
    # independent with Var(D) = 2 Var(ceiling); k judges on each of the two tasks.
    h4 = {}
    se_c = [out["by_task"][t]["se_repeat_ceiling_median"] for t in PAIRWISE if t in out["by_task"]]
    if se_c:
        s_cell = math.sqrt(2) * float(np.median(se_c))
        for k in ks:
            se_D = s_cell / math.sqrt(2 * k)
            pw = {}
            for lab, a in (("holm_strictest", ALPHA / m), ("alpha_0.05", ALPHA)):
                pw[lab] = max(0.0, 2 * nd.cdf(THRESHOLD / se_D - nd.inv_cdf(1 - a)) - 1)
            h4[k] = {"se_pooled_D": se_D, "power_at_D_0": pw}
    out["H4"] = {"by_k": h4, "note": ("Wave A ceilings come from hosted APIs (original order only); the "
                                      "temperature-0.7 local ceilings may be noisier or less noisy. Not "
                                      "re-estimated from DRY outputs: no hypothesis statistic is computed "
                                      "from DRY data before a tag (round 5, H2).")}
    # Thinking study: half-width of the original-minus-swapped gap per cell at 250
    # items (500 rows), from the Wave A relevance cells; swapped repeat proxied by an
    # independent copy of the original repeat term.
    rel_items = rel_items or sorted({json.loads(l)["item_id"] for l in
                                     open(_REPO / "data" / "v2" / "relevance.jsonl", encoding="utf-8")})
    ts = {}
    rng2 = np.random.default_rng(SEED)
    for p in sorted(Path(raw_dir).glob("*_relevance.jsonl")):
        j = p.stem.rsplit("_", 1)[0]
        rows = _wave_a_item_rows(p, set(rel_items))
        if rows is None:
            continue
        X = np.array([r[1:] for r in rows], float)
        g = [groups["relevance"][r[0]] for r in rows]
        W1 = cluster_weights(rng2, g, n_boot)
        W2 = cluster_weights(rng2, g, n_boot)
        tot = W1.sum(axis=1)
        gap = (W1 @ (X[:, 0] - X[:, 1])) / tot - (W1 @ X[:, 2]) / tot + (W2 @ X[:, 2]) / W2.sum(axis=1)
        ts[j] = {"n_items": len(rows), "half_width_cell_gap": 1.96 * float(np.std(gap, ddof=1))}
    hw = [v["half_width_cell_gap"] for v in ts.values()]
    out["thinking_study"] = {
        "per_wave_a_cell": ts,
        "median_half_width_cell_gap": float(np.median(hw)) if hw else None,
        "contrast_half_width_main_effect": "equal to the cell half-width if the four cells are independent "
                                           "((4 s^2) / 4); smaller with the positive within-item correlation",
        "contrast_half_width_simple_effect": "cell half-width x sqrt(2)",
        "mde_beyond_bound_main_effect": {j: z * v["half_width_cell_gap"] / 1.96 for j, v in ts.items()
                                         if j in TS_JUDGES},
    }
    # Power of the thinking main effect M at the strictest Holm level (decision E4),
    # if thinking removes the outside rerun's primary-parser gap at both
    # system-prompt levels (M = -gap), at half of it (the gap exists at one level
    # only: M is half the simple effect), and at the 125 items of step K3a.
    se = {j: v["half_width_cell_gap"] / 1.96 for j, v in ts.items() if j in TS_JUDGES}
    zs = nd.inv_cdf(1 - ALPHA / m)

    def pw(effect, s_):
        return nd.cdf((effect - THRESHOLD) / s_ - zs)
    out["thinking_study"]["power_primary_parser"] = {
        j: {"outside_gap_primary_parser": OUTSIDE_GAP_PRIMARY[j],
            "full_gap_250_items": pw(OUTSIDE_GAP_PRIMARY[j], se[j]),
            "half_gap_250_items": pw(OUTSIDE_GAP_PRIMARY[j] / 2, se[j]),
            "full_gap_125_items": pw(OUTSIDE_GAP_PRIMARY[j], se[j] * math.sqrt(2)),
            "mde_beyond_bound_125_items": z * se[j] * math.sqrt(2)}
        for j in TS_JUDGES if j in se}
    # NeurIPS coverage U4: H1 on relevance with all 250 relevance items in place of the
    # 120 of S120 (same estimator and machinery, its own generator). Descriptive of a
    # design that is not run: it decides only whether extending the T0 arm would help.
    W250 = draw_weights(np.random.default_rng(SEED), {"relevance": rel_items}, "source", groups, n_boot,
                        tasks=("relevance",))["relevance"]
    idx = {i: k for k, i in enumerate(rel_items)}
    reps250 = {}
    for p in sorted(Path(raw_dir).glob("*_relevance.jsonl")):
        c = wave_a_cell(p, set(rel_items))
        if c["delta"] is None or c["jss_rep"] < READ_BAR:
            continue
        cnt = np.zeros((len(rel_items), 4))
        for i, v in c["counts"].items():
            cnt[idx[i]] = v
        with np.errstate(invalid="ignore", divide="ignore"):
            reps250[p.stem.rsplit("_", 1)[0]] = ((W250 @ cnt[:, 0]) / (W250 @ cnt[:, 1])
                                                 - (W250 @ cnt[:, 2]) / (W250 @ cnt[:, 3]))
    names = sorted(reps250)
    ses250 = {}
    for k in ks:
        if k > len(names):
            continue
        subs = list(itertools.combinations(names, k))
        sub_rng = np.random.default_rng(SEED)
        pick = sub_rng.choice(len(subs), size=min(200, len(subs)), replace=False)
        ses250[k] = float(np.median([np.nanstd(np.mean([reps250[j] for j in subs[p_]], axis=0), ddof=1)
                                     for p_ in pick]))
    out["relevance_all_250_items"] = {
        "n_items": len(rel_items), "n_waveA_cells": len(names),
        "n_clusters": len({groups["relevance"][i] for i in rel_items}),
        "se_pooled_judges_fixed": ses250, "mde_beyond_bound_H1": {k: z * v for k, v in ses250.items()},
        "note": "NeurIPS coverage U4: H1 relevance MDE if the T0 arm used all 250 relevance items; not run"}
    return out


# --------------------------------------------------------------------------- #
# CLI                                                                         #
# --------------------------------------------------------------------------- #

def assert_run_closed(raw_dir: Path) -> dict:
    """Decision G3: no confirmatory output is computed before the run is closed by the
    owner or a pre-registered mechanical trigger (RUN_CLOSED.json, written by
    `python -m src.waveb --close-run`)."""
    from src import waveb
    closed = waveb.run_closed([Path(raw_dir)])
    if closed is None:
        raise SystemExit(f"{Path(raw_dir) / waveb.RUN_CLOSED_FILE} is missing: the run is not closed, so no "
                         "confirmatory output is computed (pre-registration section 5, stopping authority)")
    return closed


REFERENCE_PATH = _REPO / "docs" / "wave_b" / "waveA_reference.json"
POWER_PATH = _REPO / "docs" / "wave_b" / "power.json"
RAW_A = _REPO / "data" / "results_v2" / "raw"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Wave B analysis (run once after the stop instant).")
    ap.add_argument("--raw", default=str(_REPO / "data" / "results_waveB" / "raw"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--write-reference", action="store_true")
    ap.add_argument("--power", action="store_true")
    a = ap.parse_args(argv)
    items = s120_items()
    if a.write_reference:
        ref = wave_a_reference(RAW_A, items)
        REFERENCE_PATH.write_text(json.dumps(ref, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
        print(json.dumps({t: ref["barred"][t]["delta"] for t in TASKS}, indent=1))
        return 0
    if a.power:
        pw = power_table(RAW_A, items)
        POWER_PATH.write_text(json.dumps(pw, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
        print(json.dumps(pw, indent=1))
        return 0
    from src import waveb
    closed = assert_run_closed(Path(a.raw))
    waveb.assert_frozen(require_analysis_inputs=True)   # every file read below is pinned (round 4)
    records, report = load_calls(sorted(Path(a.raw).glob("*.jsonl")), closed_utc=closed.get("closed_utc"))
    ref = json.loads(REFERENCE_PATH.read_text(encoding="utf-8"))
    wa = wave_a_cells(RAW_A)
    res = analyse(records, items, reference=ref, wave_a_cells=wa, load_report=report,
                  withdrawn=waveb.withdrawn_judges([Path(a.raw)]))
    res["run_closed"] = closed
    import platform
    import scipy
    res["environment"] = {"python": platform.python_version(), "numpy": np.__version__,   # round 5, m14
                          "scipy": scipy.__version__}
    res["load_report"] = {k: (v if not isinstance(v, list) else {"n": len(v), "keys": v[:50]})
                          for k, v in report.items()}
    text = json.dumps(res, indent=1, sort_keys=True, default=float)
    if a.out:
        Path(a.out).write_text(text + "\n", encoding="utf-8")
    print(text[:4000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
