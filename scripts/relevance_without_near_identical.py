"""Relevance results without the four pairs whose two passages are the same text (ERRATA section 12).

Runs scripts/relevance_position_balanced.py unchanged, minus those four items, and
writes to the file you name. The published results are not touched.

    python scripts/relevance_without_near_identical.py out.json

The topic bootstrap in that script reads its own snapshot, so its rows still include
all 250 items.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import relevance_position_balanced as R  # noqa: E402

# rele_v2_0067, 0146, 0232 and 0244; list them with scripts/check_relevance_pairs.py
ITEMS = {"relv_treccovid_19_1", "relv_treccovid_25_2", "relv_treccovid_39_4", "relv_treccovid_25_4"}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", type=Path, help="a new file for the results")
    a = p.parse_args()
    if a.out.exists():
        p.error(f"{a.out} already exists")
    load = R.RR._records

    def without(path, mode):
        rows = load(path, mode)
        kept = [r for r in rows if r["item_id"] not in ITEMS]
        if len(rows) - len(kept) != 2 * len(ITEMS):
            raise SystemExit(f"{path}: expected {2 * len(ITEMS)} rows to leave out, found {len(rows) - len(kept)}")
        return kept

    R.RR._records = without
    R.OUT = a.out
    return R.main()


if __name__ == "__main__":
    sys.exit(main())
