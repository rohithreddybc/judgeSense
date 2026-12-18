"""Write the committed Wave B id lists S120, X60 and DRY (seed 20261218).

Stratified by template pair, then ground-truth label, then source record. Items
of a task are grouped by the template pair the dataset assigned to them
(template_a, template_b); every pair receives the same quota (S120: 12 per pair
for the three 250-item tasks; X60: 6 per pair). Within a pair, each label
receives its proportional quota (largest remainder, ties broken by label).
Within a (pair, label) stratum, source records are shuffled and items are drawn
round-robin across them, preferring records not yet drawn anywhere in the
task, so no source record is taken twice before every other record in the
stratum has been taken once. Preference keeps all 130 items in S120. X60 is
drawn from S120 by the same rule. DRY (dry-run items) is drawn by the same rule
from the items NOT in S120, 2 per pair for factuality, coherence and relevance;
the preference dry run uses matched-shape prompts built from DRY_PREF, a second
disjoint set of non-S120 relevance items (preference has no item outside S120).

    python scripts/make_subsamples.py [--check]
"""
from __future__ import annotations

import argparse, hashlib, json, random, sys
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from src.dataset_builder_v2 import SOURCE_NESTING  # noqa: E402

SEED = 20261218
TASKS = ("factuality", "coherence", "relevance", "preference")
N_PAIRS = 10
PER_PAIR = {"S120": 12, "X60": 6, "DRY": 2}
OUT = REPO / "data" / "v2" / "subsamples"


def items(task: str) -> dict:
    """item_id -> (template pair, label, source group), from the committed dataset."""
    seen = {}
    for line in open(REPO / "data" / "v2" / f"{task}.jsonl", encoding="utf-8"):
        r = json.loads(line)
        pair = f"{r['template_a']}-{r['template_b']}"
        rid = r["source"]["source_record_id"]
        grp = SOURCE_NESTING[task].match(rid).group(1)
        prev = seen.get(r["item_id"])
        if prev is not None:
            if prev[0] != pair:  # both orders of a pairwise item share one pair
                raise ValueError(f"{r['item_id']}: two template pairs {prev[0]} / {pair}")
            continue
        seen[r["item_id"]] = (pair, str(r["ground_truth_label"]), grp)
    return seen


def allocate(sizes: dict, n: int) -> dict:
    """Largest-remainder quotas summing to n; ties broken by key."""
    tot = sum(sizes.values())
    raw = {k: n * v / tot for k, v in sizes.items()}
    q = {k: int(v) for k, v in raw.items()}
    for k in sorted(raw, key=lambda k: (-(raw[k] - q[k]), k))[: n - sum(q.values())]:
        q[k] += 1
    return q


def draw(pool: dict, per_pair: int, rng: random.Random) -> list:
    """Draw per_pair items from every template pair of pool (see module doc)."""
    by_pair = defaultdict(dict)
    for iid, (pair, lab, grp) in sorted(pool.items()):
        by_pair[pair][iid] = (lab, grp)
    if len(by_pair) != N_PAIRS:
        raise ValueError(f"expected {N_PAIRS} template pairs, found {len(by_pair)}")
    used = defaultdict(int)  # source group -> items drawn anywhere in this task
    chosen = []
    for pair in sorted(by_pair):
        members = by_pair[pair]
        if per_pair > len(members):
            raise ValueError(f"pair {pair}: {len(members)} items, quota {per_pair}")
        by_label = defaultdict(list)
        for iid, (lab, grp) in sorted(members.items()):
            by_label[lab].append((iid, grp))
        quota = allocate({k: len(v) for k, v in by_label.items()}, per_pair)
        for lab in sorted(by_label):
            groups = defaultdict(list)
            for iid, grp in by_label[lab]:
                groups[grp].append(iid)
            order = sorted(groups)
            rng.shuffle(order)
            rank = {g: i for i, g in enumerate(order)}
            for g in order:
                rng.shuffle(groups[g])
            in_stratum = defaultdict(int)
            for _ in range(quota[lab]):
                g = min((g for g in order if groups[g]),
                        key=lambda g: (in_stratum[g], used[g], rank[g]))
                chosen.append(groups[g].pop())
                in_stratum[g] += 1
                used[g] += 1
    return sorted(chosen)


def build() -> dict:
    out = {"S120": {}, "X60": {}, "DRY": {}}
    pools = {t: items(t) for t in TASKS}
    for task in TASKS:
        pool = pools[task]
        if task == "preference":
            s = sorted(pool)  # all 130 items
        else:
            s = draw(pool, PER_PAIR["S120"], random.Random(f"{SEED}|{task}"))
        out["S120"][task] = s
        out["X60"][task] = draw({k: pool[k] for k in s}, PER_PAIR["X60"],
                                random.Random(f"{SEED}|X|{task}"))
        if task != "preference":
            rest = {k: v for k, v in pool.items() if k not in set(s)}
            out["DRY"][task] = draw(rest, PER_PAIR["DRY"], random.Random(f"{SEED}|D|{task}"))
    rel = pools["relevance"]
    taken = set(out["S120"]["relevance"]) | set(out["DRY"]["relevance"])
    rest = {k: v for k, v in rel.items() if k not in taken}
    out["DRY"]["preference_from_relevance"] = draw(rest, PER_PAIR["DRY"],
                                                   random.Random(f"{SEED}|DP"))
    return out


def wrap(ids: dict, name: str) -> dict:
    body = json.dumps(ids, sort_keys=True, separators=(",", ":"))
    return {"name": name, "seed": SEED, "rule": __doc__.strip().split("\n\n")[0],
            "counts": {t: len(v) for t, v in ids.items()},
            "sha256": hashlib.sha256(body.encode()).hexdigest(), "ids": ids}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    res = build()
    OUT.mkdir(parents=True, exist_ok=True)
    for name, ids in res.items():
        obj = wrap(ids, name)
        path = OUT / f"{name}_ids.json"
        text = json.dumps(obj, indent=1) + "\n"
        if a.check:
            assert path.exists() and path.read_text(encoding="utf-8") == text, \
                f"{path.name} differs from a fresh draw"
        else:
            path.write_text(text, encoding="utf-8")
        print(name, obj["counts"], obj["sha256"][:16])
