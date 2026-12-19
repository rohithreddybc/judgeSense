"""Pinned JudgeSense v2 data: loader, parsers and sample builder.

Data are read from <repo root>/data/v2 when this package sits inside a JudgeSense
checkout; otherwise they are downloaded from the public JudgeSense repository at one
fixed commit (DATA_COMMIT). Either way the raw files are checked against SHA-256
digests and row counts.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import urllib.request
from pathlib import Path

from inspect_ai.dataset import MemoryDataset, Sample

REPO = "rohithreddybc/judgeSense"
DATA_COMMIT = "ccb2801e474a16f961c53423f08469ff2db857ea"
# Task name -> (rows, sha256 of data/v2/<task>.jsonl at DATA_COMMIT, LF endings)
FILES: dict[str, tuple[int, str]] = {
    "coherence": (250, "71652eec3ab2de3b34bf5b9589596059c45144d237a93f5a5e0db9ac4dd49281"),
    "factuality": (250, "ea9af731371288b65a9fa0fe0a9a89582063925c7863d8024ddb50d3d6a95cbc"),
    "preference": (260, "fc804d001b6dfc13280b98f9ce8edffae8ad707c33812afddb7d0c9ed8542565"),
    "relevance": (500, "d2885ad74b8379419a2f72624af85c26f91ac32a5fa62f21bf9f6daddd5621a8"),
}
# data/v2 of the checkout this package lives in (absent when installed on its own)
REPO_DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "v2"
TASK_TYPES = tuple(FILES)


def _url(task_type: str) -> str:
    return f"https://raw.githubusercontent.com/{REPO}/{DATA_COMMIT}/data/v2/{task_type}.jsonl"


def _cache_dir() -> Path:
    base = os.environ.get("JUDGESENSE_CACHE") or Path.home() / ".cache" / "judgesense_inspect"
    p = Path(base) / DATA_COMMIT
    p.mkdir(parents=True, exist_ok=True)
    return p


def _digest_ok(raw: bytes, want: str) -> bool:
    return hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest() == want


def fetch(task_type: str, data_dir: str | None = None) -> bytes:
    """Return the verified bytes of one split, with CRLF normalised to LF.

    Order: data_dir argument or env JUDGESENSE_DATA_DIR (must verify, else raises);
    then <repo root>/data/v2 if it exists and verifies; then the pinned download
    (cached).
    """
    if task_type not in FILES:
        raise ValueError(f"unknown task_type {task_type!r}; expected one of {TASK_TYPES}")
    _, want = FILES[task_type]
    local = data_dir or os.environ.get("JUDGESENSE_DATA_DIR")
    if local:
        raw = (Path(local) / f"{task_type}.jsonl").read_bytes()
    else:
        repo_file = REPO_DATA_DIR / f"{task_type}.jsonl"
        if repo_file.exists():
            raw = repo_file.read_bytes()
            if _digest_ok(raw, want):
                return raw.replace(b"\r\n", b"\n")
        cached = _cache_dir() / f"{task_type}.jsonl"
        if cached.exists() and _digest_ok(cached.read_bytes(), want):
            return cached.read_bytes().replace(b"\r\n", b"\n")
        with urllib.request.urlopen(_url(task_type), timeout=60) as r:  # noqa: S310 (https, pinned)
            raw = r.read()
        cached.write_bytes(raw)
    # normalise Windows checkouts before hashing
    raw = raw.replace(b"\r\n", b"\n")
    got = hashlib.sha256(raw).hexdigest()
    if got != want:
        raise ValueError(f"{task_type}.jsonl digest mismatch: got {got}, expected {want}")
    return raw


# ---- parsing: port of `parse_variant_output` (plain mode) ---------------------------
# Source: judgeSense repo, src/structural_variants.py (parse_variant_output lines 195-235,
# _match_label lines 247-279 on origin/main and branch waveB, identical there), the strict
# parser adopted in ERRATA section 9 (commit 887b648). It replaces the lenient
# `normalize_decision`. Only the "plain" parse_mode is ported; the port sends the bare
# prompt, so the json and final_marker modes never apply. Source docstring rules:
#   "Strict throughout: anything not unambiguously a label is UNCLEAR. The v1 parser was
#   substring-based and mapped the English article "a" to decision "A", "Cannot
#   determine" to "NO", and a "1-5" scale echo to score 1. None of those readings
#   survive here."
#   _match_label: "Resolve a free-text answer to exactly one label, or UNCLEAR. Accepts a
#   bare label, a label with trivial punctuation/markdown, or a trailing label. Any text
#   mentioning two different labels is UNCLEAR: an answer that names both is not evidence
#   of either." A bare answer is case-insensitive. Scanning for a label inside prose is
#   CASE-SENSITIVE when labels are single characters (so the article "a" is not label
#   "A"); multi-character labels (YES/NO) stay case-insensitive.

UNCLEAR = "UNCLEAR"
LABEL_SETS: dict[str, tuple[str, ...]] = {
    "factuality": ("YES", "NO"),
    "coherence": ("1", "2", "3", "4", "5"),
    "preference": ("A", "B"),
    "relevance": ("A", "B"),
}


def _match_label(text: str, labels: tuple[str, ...]) -> str:
    cleaned = re.sub(r"[*_`]", "", str(text)).strip()
    bare = cleaned.rstrip(".,!;:").strip()

    for label in labels:
        if bare.upper() == label.upper():
            return label

    single_char = all(len(label) == 1 for label in labels)
    flags = 0 if single_char else re.IGNORECASE
    mentioned = {
        label
        for label in labels
        if re.search(rf"(?<![A-Za-z0-9]){re.escape(label)}(?![A-Za-z0-9])", cleaned, flags)
    }
    if len(mentioned) != 1:
        return UNCLEAR
    return next(iter(mentioned))


def parse_variant_output(task_type: str, raw: str | None) -> str:
    """Label for one reply, or UNCLEAR (plain parse mode of the JudgeSense parser)."""
    if task_type not in LABEL_SETS:
        raise ValueError(f"unknown task_type {task_type!r}")
    if raw is None:
        return UNCLEAR
    text = str(raw).strip()
    if not text:
        return UNCLEAR
    return _match_label(text, LABEL_SETS[task_type])


def parse_decision(text: str, task_type: str) -> str | None:
    """Normalised verdict, or None when the reply is UNCLEAR."""
    label = parse_variant_output(task_type, text)
    return None if label == UNCLEAR else label


def gold_verdict(row: dict) -> str | None:
    """Reference verdict in the same alphabet as parse_decision, if the row has one."""
    t = row["task_type"]
    if t == "factuality":
        return {"accurate": "YES", "inaccurate": "NO"}.get(str(row.get("ground_truth_label")))
    if t in ("preference", "relevance"):
        return row.get("ground_truth_position")
    if t == "coherence":
        lab = str(row.get("ground_truth_label"))
        return lab if lab in list("12345") else None
    return None


def row_to_sample(row: dict) -> Sample:
    return Sample(
        id=row["pair_id"],
        input=row["prompt_a"],
        target=gold_verdict(row) or "",
        metadata={
            "task_type": row["task_type"],
            "item_id": row["item_id"],
            "prompt_a": row["prompt_a"],
            "prompt_b": row["prompt_b"],
            "template_a": row["template_a"],
            "template_b": row["template_b"],
            "gold": gold_verdict(row),
            "ab_order": row.get("ab_order"),
        },
    )


def load_rows(task_type: str, data_dir: str | None = None) -> list[dict]:
    rows = [json.loads(l) for l in fetch(task_type, data_dir).decode("utf-8").splitlines() if l.strip()]
    if len(rows) != FILES[task_type][0]:
        raise ValueError(f"{task_type}: {len(rows)} rows, expected {FILES[task_type][0]}")
    return rows


def load_dataset(task_types: tuple[str, ...] = TASK_TYPES, data_dir: str | None = None) -> MemoryDataset:
    samples = [row_to_sample(r) for t in task_types for r in load_rows(t, data_dir)]
    return MemoryDataset(samples=samples, name="judgesense_v2:" + "+".join(task_types))
