import json
import sys
from pathlib import Path
from urllib.request import urlopen

from judgesense_community import batch, core

folder = Path(__file__).parent
rows = core.load_rows("share", 1)
ids, _ = batch.plan(rows, 1)
pairs = {row["pair_id"]: row for row in rows}
options = {"temperature": 0.2, "seed": 12, "num_ctx": 16384, "num_predict": 1600}


def prompts(size):
    for key in ("prompt_a", "prompt_b", "prompt_a", "prompt_b"):
        items = [{"id": i, "prompt": pairs[p][key]} for i, p in ids.items()]
        for start in range(0, len(items), size):
            group = items[start:start + size]
            yield [item["id"] for item in group], batch.build_batch_prompt(group)


def generate(prompt):
    request = dict(model="smollm2:135m", prompt=prompt, options=options, stream=False)
    with urlopen("http://127.0.0.1:11456/api/generate", json.dumps(request).encode(), timeout=600) as response:
        result = json.load(response)
    return result["response"]


for size in (1, 10, 50):
    path = folder / f"batch-{size}.jsonl"
    if sys.argv[1:] == ["--run"]:
        with path.open("x") as output:
            for keys, prompt in prompts(size):
                print(size, keys[0], flush=True)
                print(json.dumps({"ids": keys, "reply": generate(prompt)}), file=output, flush=True)

    replies = {p: {} for p in ids.values()}
    for line, (keys, _) in zip(path.read_text().splitlines(), prompts(size), strict=True):
        record = json.loads(line)
        assert keys == record["ids"]
        answers, _ = batch.parse(record["reply"], keys)
        for i in keys:
            row = replies[ids[i]]
            row[core.REPLY_KEYS[len(row)]] = answers[i]

    for task, scores in core.agreement(rows, replies).items():
        labels = [label for p, row in replies.items() if pairs[p]["task_type"] == task
                  for label in core.labels(task, row)]
        print(size, task, scores, "unreadable", labels.count(core.UNCLEAR), flush=True)
