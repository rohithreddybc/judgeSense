"""Derive the per-item SummEval rater spread for the JudgeSense coherence items.

One-off builder (not part of `regenerate_results.py --all`). Reads SummEval's
official `model_annotations.aligned.jsonl` (Fabbri et al. 2021; 1,600 records,
100 CNN/DailyMail documents by 16 systems; three expert and five crowd ratings
per summary) and writes, for the 250 coherence items of data/v2/coherence.jsonl,
the individual coherence ratings and their spread. Only this small derived file
is kept in the repository; the 5.8 MB source is not vendored.

    python -I scripts/build_summeval_spread.py PATH/TO/model_annotations.aligned.jsonl

Mapping. Each item's summary text is matched exactly against SummEval's
`decoded` text; that fixes the document (every match lies in one document). The
system is the k-th record of that document in file order, where k is the item's
`machine_summaries[k]` index in mteb/summeval; the k-th record's text must equal
the item's text. The mean of the three expert ratings must equal the item's
`ground_truth_raw`. The builder stops if any check fails.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
ITEMS = REPO / "data" / "v2" / "coherence.jsonl"
OUT = REPO / "data" / "summeval_coherence_spread.csv"
PROV = REPO / "data" / "summeval_coherence_spread.provenance.json"
SOURCE_URL = ("https://storage.googleapis.com/sfr-summarization-repo-research/"
              "model_annotations.aligned.jsonl")
EXPECTED_SHA256 = "f0d4166e0cdeb439b387c4449634b067b7e9f721b9ef4c2b722f6b7550d3d6ab"


def spread(vals):
    return statistics.stdev(vals), max(vals) - min(vals)


def build(ann_path: Path):
    raw = ann_path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    if sha != EXPECTED_SHA256:
        raise SystemExit(f"sha256 {sha} does not match the recorded source file")
    ann = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
    by_doc = defaultdict(list)
    for a in ann:
        by_doc[a["id"]].append(a)
    rows, n_text_unique, n_text_multi = [], 0, 0
    for line in ITEMS.read_text(encoding="utf-8").splitlines():
        it = json.loads(line)
        text = it["response_being_judged"]
        k = int(re.fullmatch(r"test\[\d+\]\.machine_summaries\[(\d+)\]",
                             it["source"]["source_record_id"]).group(1))
        hits = [a for a in ann if a["decoded"] == text]
        docs = {a["id"] for a in hits}
        if len(docs) != 1:
            raise SystemExit(f"{it['item_id']}: summary text matches {len(docs)} documents")
        n_text_unique += len(hits) == 1
        n_text_multi += len(hits) > 1
        rec = by_doc[docs.pop()][k]
        if rec["decoded"] != text:
            raise SystemExit(f"{it['item_id']}: record {k} of the document has other text")
        ex = [int(x["coherence"]) for x in rec["expert_annotations"]]
        tu = [int(x["coherence"]) for x in rec["turker_annotations"]]
        if len(ex) != 3 or len(tu) != 5:
            raise SystemExit(f"{it['item_id']}: {len(ex)} expert, {len(tu)} crowd ratings")
        if abs(statistics.mean(ex) - float(it["ground_truth_raw"])) > 1e-9:
            raise SystemExit(f"{it['item_id']}: expert mean differs from ground_truth_raw")
        esd, erange = spread(ex)
        tsd, trange = spread(tu)
        rows.append([it["item_id"], rec["id"], rec["model_id"], *ex,
                     round(statistics.mean(ex), 6), round(esd, 6), erange,
                     *tu, round(statistics.mean(tu), 6), round(tsd, 6), trange])
    header = ["item_id", "summeval_id", "model_id", "expert_1", "expert_2", "expert_3",
              "expert_mean", "expert_sd", "expert_range", "crowd_1", "crowd_2", "crowd_3",
              "crowd_4", "crowd_5", "crowd_mean", "crowd_sd", "crowd_range"]
    with open(OUT, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(header)
        w.writerows(sorted(rows))
    prov = {
        "source_url": SOURCE_URL,
        "source_readme": "https://github.com/Yale-LILY/SummEval",
        "source_file": "model_annotations.aligned.jsonl",
        "source_bytes": len(raw),
        "source_sha256": sha,
        "source_records": len(ann),
        "reference": "Fabbri et al. (2021), SummEval: Re-evaluating Summarization "
                     "Evaluation, TACL 9",
        "items": len(rows),
        "items_matched_by_exact_text": len(rows),
        "items_text_unique_record": n_text_unique,
        "items_text_shared_by_systems_resolved_by_index": n_text_multi,
        "expert_mean_equals_ground_truth_raw": len(rows),
        "sd": "sample standard deviation (n - 1)",
        "builder": "scripts/build_summeval_spread.py",
    }
    PROV.write_text(json.dumps(prov, indent=2) + "\n", encoding="utf-8")
    return prov


if __name__ == "__main__":
    print(json.dumps(build(Path(sys.argv[1])), indent=2))
