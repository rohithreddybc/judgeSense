"""Swap consistency for the pairwise tasks (relevance, preference).

For each judge and item, compare the label given on the original-order row with
the label given on the swapped-order row, per template arm (a and b). A label
that changes letter follows the content; a label that keeps the same letter
follows the position. Only pairs where both labels parse to A or B count.
Paraphrase JSS (both orders, both labels valid) is reported alongside.

Reads data/results_v2/raw; writes data/results_v2/swap_consistency.json.
Added 16 Dec 2026 in response to the public review (ERRATA section 10).
"""
import io
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RAW = REPO / "data" / "results_v2" / "raw"
OUT = REPO / "data" / "results_v2" / "swap_consistency.json"
LABELS = {"A", "B"}


def cell(path):
    by = {}
    for line in io.open(path, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            by.setdefault(r["item_id"], {})[r["ab_order"]] = r  # last write wins
    follow = same = agree = n = 0
    for v in by.values():
        for row in v.values():
            a, b = row.get("decision_a"), row.get("decision_b")
            if a in LABELS and b in LABELS:
                agree += a == b
                n += 1
        if "original" in v and "swapped" in v:
            for k in ("decision_a", "decision_b"):
                x, y = v["original"].get(k), v["swapped"].get(k)
                if x in LABELS and y in LABELS:
                    follow += x != y
                    same += x == y
    pairs = follow + same
    return {
        "jss_both_orders": round(agree / n, 4) if n else None,
        "content_following": round(follow / pairs, 4) if pairs else None,
        "position_following": round(same / pairs, 4) if pairs else None,
        "n_pairs": pairs,
    }


def main():
    out = {}
    for task in ("relevance", "preference"):
        out[task] = {}
        for f in sorted(RAW.glob(f"*_{task}.jsonl")):
            judge = f.name[: -len(f"_{task}.jsonl")]
            out[task][judge] = cell(f)
    io.open(OUT, "w", encoding="utf-8", newline="\n").write(json.dumps(out, indent=1) + "\n")
    for task, cells in out.items():
        cf = sorted(c["content_following"] for c in cells.values() if c["content_following"] is not None)
        print(f"{task}: judges={len(cf)} content-following median={cf[len(cf) // 2]:.3f} "
              f"min={cf[0]:.3f} max={cf[-1]:.3f}")
    print(f"wrote {OUT.name}")


if __name__ == "__main__":
    main()
