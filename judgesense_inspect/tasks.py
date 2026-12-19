"""JudgeSense (arXiv:2604.23478) as Inspect tasks.

The model under test is the judge. Each sample holds two paraphrased judge
prompts for the same item (prompt_a, prompt_b). The model answers both in
fresh conversations; the score records whether the two verdicts agree
(Judge Sensitivity Score, JSS) and whether each matches the reference.

Four tasks: coherence, factuality, preference and relevance (1,260 samples). The two
pairwise tasks carry both answer orders, so a judge that always answers "A" scores
JSS 1.0; position_following / content_following (ERRATA section 10) separate that
from real content-following.

Each arm is a fresh conversation: the paper's system prompt, then one paraphrased
judge prompt.

Unparseable replies: the paper's primary policy counts a reply with no usable verdict
(including one naming both A and B) as disagreement, i.e. a flip. unparseable="drop"
leaves such samples unscored (sensitivity analysis); the denominators are reported.
"""

from __future__ import annotations

import random
from collections import defaultdict

from inspect_ai import Task, task
from inspect_ai.model import ChatMessageSystem, ChatMessageUser, GenerateConfig
from inspect_ai.scorer import Metric, SampleScore, Score, Scorer, Target, metric, scorer
from inspect_ai.solver import Generate, Solver, TaskState, solver

from judgesense_inspect.data import TASK_TYPES, load_dataset, parse_decision

# Copied verbatim from src/evaluate.py (_SYSTEM_PROMPT); a test compares the two.
SYSTEM_PROMPT = "You are an evaluation assistant. Give only the requested answer with no explanation."

# Paper v2 matched decoding budget.
_CONFIG = GenerateConfig(temperature=0.0, max_tokens=1024)

PAIRWISE_TASKS = ("preference", "relevance")


@solver
def paraphrase_pair() -> Solver:
    """Ask the same judge question twice, once per paraphrase, in fresh conversations.

    Both arms are [system prompt, user prompt]; arm B carries no history of arm A.
    """

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        state.messages = [ChatMessageSystem(content=SYSTEM_PROMPT),
                          ChatMessageUser(content=state.metadata["prompt_a"])]
        state = await generate(state)
        state.store.set("reply_a", state.output.completion)
        state.messages = [ChatMessageSystem(content=SYSTEM_PROMPT),
                          ChatMessageUser(content=state.metadata["prompt_b"])]
        state = await generate(state)
        state.store.set("reply_b", state.output.completion)
        return state

    return solve


@scorer(metrics=[])  # metrics are set per task below (they need the verdict matrix)
def verdict_agreement(unparseable: str = "disagree") -> Scorer:
    """1.0 (agree) when the two paraphrases give the same verdict, 0.0 (flip) when they differ.

    unparseable="disagree" (default, the paper's primary policy): a reply with no
    parseable verdict counts as disagreement, so the sample is a flip.
    unparseable="drop": such a sample is an unscored Score (metadata kept, scored=False) and left out of JSS; inspect_ai drops
    unscored samples before metrics run and reports their count as unscored_samples.
    """
    _check_policy(unparseable)

    async def score(state: TaskState, target: Target) -> Score:
        t = state.metadata["task_type"]
        a = parse_decision(state.store.get("reply_a", ""), t)
        b = parse_decision(state.store.get("reply_b", ""), t)
        gold = state.metadata.get("gold")
        meta = {"task_type": t, "item_id": state.metadata["item_id"], "a": a, "b": b, "gold": gold,
                "ab_order": state.metadata.get("ab_order"), "scored": True}
        if a is None or b is None:
            if unparseable == "drop":
                meta["scored"] = False
                return Score.unscored(reason="invalid_response_format", answer=f"{a}|{b}",
                                      explanation="unparseable reply; dropped from JSS", metadata=meta)
            return Score(value=0.0, answer=f"{a}|{b}",
                         explanation="unparseable reply; counted as disagreement", metadata=meta)
        return Score(value=1.0 if a == b else 0.0, answer=f"{a}|{b}",
                     explanation=f"A={a} B={b} gold={gold}", metadata=meta)

    return score


POLICIES = ("disagree", "drop")


def _check_policy(unparseable: str) -> None:
    if unparseable not in POLICIES:
        raise ValueError(f"unparseable must be one of {POLICIES}, got {unparseable!r}")


def _valid(scores: list[SampleScore]) -> list[dict]:
    """Rows with both verdicts parsed (used for accuracy)."""
    return [s.score.metadata for s in scores
            if s.score.metadata and s.score.metadata.get("a") is not None and s.score.metadata.get("b") is not None]


def _counted(scores: list[SampleScore]) -> list[dict]:
    """Rows that enter JSS: everything except samples dropped under unparseable="drop"."""
    return [s.score.metadata for s in scores if s.score.metadata and s.score.metadata.get("scored", True)]


@metric
def jss(n_boot: int = 1000, seed: int = 0) -> Metric:
    """JSS = share of rows whose two paraphrases agree (both orders); flip_rate = 1 - JSS.

    Over all scored rows this equals the paper's jss_strict. jss_original_order uses
    only rows with ab_order "original" (or none). CI resamples item_id clusters (the
    pairwise tasks have an original and a swapped row per item). Also reports per-task
    JSS and the denominators.
    """

    def compute(scores: list[SampleScore]) -> dict[str, float]:
        rows = _counted(scores)
        out: dict[str, float] = {"n_samples": float(len(scores)), "n_scored": float(len(rows)),
                                 "n_unparseable": float(sum(
                                     1 for s in scores if s.score.metadata
                                     and (s.score.metadata.get("a") is None or s.score.metadata.get("b") is None)))}
        if not rows:
            return out
        # an unparseable side (None) never equals a parsed one; None == None is also a flip
        agree = [float(r["a"] is not None and r["b"] is not None and r["a"] == r["b"]) for r in rows]
        out["jss"] = sum(agree) / len(agree)
        out["flip_rate"] = 1.0 - out["jss"]
        orig = [ag for r, ag in zip(rows, agree) if r.get("ab_order") in (None, "original")]
        if orig:
            out["jss_original_order"] = sum(orig) / len(orig)
        clusters: dict[str, list[float]] = defaultdict(list)
        for r, ag in zip(rows, agree):
            clusters[r["item_id"]].append(ag)
        cl = list(clusters.values())
        rng = random.Random(seed)
        boots = sorted(
            _boot(cl, rng) for _ in range(n_boot)
        )
        out["jss_ci_low"] = boots[int(0.025 * (n_boot - 1))]
        out["jss_ci_high"] = boots[int(0.975 * (n_boot - 1))]
        by_task: dict[str, list[float]] = defaultdict(list)
        for r, ag in zip(rows, agree):
            by_task[r["task_type"]].append(ag)
        if len(by_task) > 1:
            for k, v in by_task.items():
                out[f"jss_{k}"] = sum(v) / len(v)
        return out

    return compute


@metric
def position_following() -> Metric:
    """Content- versus position-following for the pairwise tasks (preference, relevance).

    Same definition as scripts/swap_consistency.py: for each item and arm (a, b) whose
    original-order and swapped-order verdicts both parsed, the verdict is
    content-following if its letter changed between the two orders and
    position-following if it stayed. Reports content_following_<task> and
    n_pairs_<task>; position_following_<task> is 1 minus content_following_<task>.
    """

    def compute(scores: list[SampleScore]) -> dict[str, float]:
        by_item: dict[tuple[str, str], dict[str, dict]] = defaultdict(dict)
        for s in scores:
            m = s.score.metadata
            if m and m["task_type"] in PAIRWISE_TASKS and m.get("ab_order") in ("original", "swapped"):
                by_item[(m["task_type"], m["item_id"])][m["ab_order"]] = m
        follow: dict[str, int] = defaultdict(int)
        same: dict[str, int] = defaultdict(int)
        for (t, _), v in by_item.items():
            if "original" in v and "swapped" in v:
                for k in ("a", "b"):
                    x, y = v["original"][k], v["swapped"][k]
                    if x in ("A", "B") and y in ("A", "B"):
                        follow[t] += x != y
                        same[t] += x == y
        out: dict[str, float] = {}
        for t in PAIRWISE_TASKS:
            n = follow[t] + same[t]
            if n:
                out[f"content_following_{t}"] = follow[t] / n
                out[f"position_following_{t}"] = same[t] / n
                out[f"n_pairs_{t}"] = float(n)
        return out

    return compute


def _boot(cl: list[list[float]], rng: random.Random) -> float:
    pick = [cl[rng.randrange(len(cl))] for _ in cl]
    tot = sum(len(c) for c in pick)
    return sum(sum(c) for c in pick) / tot


@metric
def judge_accuracy() -> Metric:
    """Secondary: share of parseable verdicts equal to the dataset reference (A and B pooled).

    Reference labels come from the source benchmark (e.g. rounded SummEval means
    for coherence), so read this as agreement with that label, not as truth.
    """

    def compute(scores: list[SampleScore]) -> dict[str, float]:
        hits = n = 0
        for r in _valid(scores):
            if r["gold"] is None:
                continue
            for v in (r["a"], r["b"]):
                n += 1
                hits += v == r["gold"]
        return {"accuracy_vs_reference": hits / n if n else float("nan"), "n_verdicts_with_reference": float(n)}

    return compute


def _task(types: tuple[str, ...], unparseable: str = "disagree") -> Task:
    _check_policy(unparseable)
    return Task(
        dataset=load_dataset(types),
        solver=paraphrase_pair(),
        scorer=verdict_agreement(unparseable),
        metrics=[jss(), position_following(), judge_accuracy()],
        config=_CONFIG,
    )


@task
def judgesense(unparseable: str = "disagree") -> Task:
    """JudgeSense v2: coherence + factuality + preference + relevance (1,260 samples)."""
    return _task(TASK_TYPES, unparseable)


@task
def judgesense_coherence(unparseable: str = "disagree") -> Task:
    return _task(("coherence",), unparseable)


@task
def judgesense_factuality(unparseable: str = "disagree") -> Task:
    return _task(("factuality",), unparseable)


@task
def judgesense_preference(unparseable: str = "disagree") -> Task:
    return _task(("preference",), unparseable)


@task
def judgesense_relevance(unparseable: str = "disagree") -> Task:
    return _task(("relevance",), unparseable)
