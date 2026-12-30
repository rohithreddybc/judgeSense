"""Flag v2 relevance passages that look alike after formatting changes.

Run with python -B scripts/check_relevance_pairs.py [path/to/relevance.jsonl].
This is a read-only review aid, not a scoring rule. Spacing and punctuation
can change meaning (for example, 1.5 and 15). Findings do not fail the audit.
"""

from __future__ import annotations

import argparse
import html
import json
import unicodedata
from pathlib import Path
from typing import NamedTuple

if __package__:
    from .data_audit import _split_candidates
else:
    from data_audit import _split_candidates


DEFAULT = Path(__file__).resolve().parents[1] / "data/v2/relevance.jsonl"


def _key(text: str) -> str:
    # Decode once before filtering so e.g. &nbsp; counts as whitespace.
    return "".join(c for c in html.unescape(text)
                   if not c.isspace() and not unicodedata.category(c).startswith("P"))


def matches(a: str, b: str) -> bool:
    key = _key(a)
    return bool(key) and key == _key(b)


class Row(NamedTuple):
    line: int
    pair_id: str
    passages: tuple[str, str]
    grades: tuple[str, str]


def _passages(prompt: str) -> tuple[str, str]:
    markers = [line[:2] for line in prompt.split("\n") if line.startswith(("A:", "B:"))]
    a, b = _split_candidates(prompt)
    if markers != ["A:", "B:"] or not a or not b:
        raise ValueError("expected one nonempty A and B passage")
    return a, b


def audit(path: Path) -> tuple[int, list[str]]:
    """Compare the displayed passages, counting original and swapped rows together."""
    pairs: dict[str, dict[str, Row]] = {}
    seen: set[str] = set()
    with path.open(encoding="utf-8") as source:
        for line, text in enumerate(source, 1):
            if not text.strip():
                continue
            try:
                row = json.loads(text)
                pair_id, group = row["pair_id"], row["prompt_pair_id"]
                if not all(isinstance(k, str) and k.strip() for k in (pair_id, group)):
                    raise ValueError("missing pair_id or prompt_pair_id")
                if pair_id in seen:
                    raise ValueError(f"duplicate pair_id {pair_id}")
                seen.add(pair_id)
                order = row["ab_order"]
                variants = pairs.setdefault(group, {})
                if order not in ("original", "swapped") or order in variants:
                    raise ValueError(f"unexpected or duplicate order {order!r}")
                passages = _passages(row["prompt_a"])
                if passages != _passages(row["prompt_b"]):
                    raise ValueError("passages differ across prompt wordings")
                fields = row["source"]["source_fields"]
                grades = fields["relevant_human_grade"], fields["nonrelevant_human_grade"]
                variants[order] = Row(line, pair_id, passages, grades)
            except (KeyError, TypeError, AttributeError, ValueError) as exc:
                raise ValueError(f"line {line}: {exc}") from exc

    if not pairs:
        raise ValueError("no relevance pairs found")
    findings = []
    for variants in pairs.values():
        if len(variants) != 2:
            only = next(iter(variants.values()))
            raise ValueError(f"line {only.line}: missing counterpart for {only.pair_id}")
        original, swapped = variants["original"], variants["swapped"]
        if original.passages != swapped.passages[::-1] or original.grades != swapped.grades:
            raise ValueError(f"line {original.line}: inconsistent swap on line {swapped.line}")
        if matches(*original.passages):
            findings.append(f"{original.pair_id} (line {original.line}), "
                            f"{swapped.pair_id} (line {swapped.line}) "
                            f"grades {original.grades[0]} and {original.grades[1]}")
    return len(pairs), findings


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?", type=Path, default=DEFAULT)
    args = parser.parse_args()
    try:
        count, findings = audit(args.path)
    except (OSError, ValueError) as exc:
        parser.error(f"{args.path}: {exc}")
    for finding in findings:
        print(finding)
    print(f"Flagged {len(findings)} of {count} pairs for manual review.")


if __name__ == "__main__":
    main()
