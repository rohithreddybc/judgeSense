# JudgeSense: A Benchmark for Prompt Sensitivity in LLM-as-a-Judge Systems

JudgeSense checks whether an AI judge changes its answer when you reword the prompt. Give it the answers your judge has already produced, and it reports how often rewording changed them, next to how often the judge changes its answer to the very same prompt.

```bash
pip install git+https://github.com/rohithreddybc/judgeSense.git
judgesense-check your_answers.csv
```

It needs no API key. The CSV columns are described [below](#check-your-own-judge-prompt). The repository also holds a benchmark of 880 items and the raw answers of 25 judges on it.

## Join in: copy this and paste it into any AI

```text
Add one JudgeSense run for me. Follow this page: https://github.com/rohithreddybc/judgeSense/blob/main/START.md
```

**On a phone, or want one tap?** Open [this page](https://rohithreddybc.github.io/judgeSense/) and tap your AI.

**That's all you do.** Your AI answers 50 short questions and gives you one link. Open the link, tick the box and press Create. Your name then goes on this page.

Use any AI you like: a chat app, a coding assistant or a model on your own computer. There's no API key, and a chat app needs nothing installed. You need a free GitHub account.

<!-- community:start -->
If your AI says it can't open links, open [this text](community/ask/s1w2.txt), press the copy button at its top right and paste that instead. Still stuck? [Tell us which AI](https://github.com/rohithreddybc/judgeSense/issues/new?template=ai-problem.yml) and we'll work on it.

### Contributors

**32 people have joined so far.**

| | Person | University or company | Added |
|---|---|---|---|
| <img src="https://github.com/abhisheksingh063.png?size=64" width="32" alt=""> | [abhisheksingh063](https://github.com/abhisheksingh063) |  | [code or docs #75](https://github.com/rohithreddybc/judgeSense/pull/75), [code or docs #139](https://github.com/rohithreddybc/judgeSense/pull/139) |
| <img src="https://github.com/Mayank21222.png?size=64" width="32" alt=""> | [Mayank21222](https://github.com/Mayank21222) |  | [run #146](https://github.com/rohithreddybc/judgeSense/pull/146) |
| <img src="https://github.com/Alberto7131.png?size=64" width="32" alt=""> | [Alberto7131](https://github.com/Alberto7131) |  | [code or docs #132](https://github.com/rohithreddybc/judgeSense/pull/132), [code or docs #138](https://github.com/rohithreddybc/judgeSense/pull/138) |
| <img src="https://github.com/xuks124.png?size=64" width="32" alt=""> | [xuks124](https://github.com/xuks124) |  | [code or docs #140](https://github.com/rohithreddybc/judgeSense/pull/140), [code or docs #141](https://github.com/rohithreddybc/judgeSense/pull/141) |
| <img src="https://github.com/santhil-cyber.png?size=64" width="32" alt=""> | [santhil-cyber](https://github.com/santhil-cyber) |  | [code or docs #106](https://github.com/rohithreddybc/judgeSense/pull/106), [code or docs #107](https://github.com/rohithreddybc/judgeSense/pull/107), [code or docs #109](https://github.com/rohithreddybc/judgeSense/pull/109), [code or docs #111](https://github.com/rohithreddybc/judgeSense/pull/111), [code or docs #110](https://github.com/rohithreddybc/judgeSense/pull/110) |
| <img src="https://github.com/dzdzer327.png?size=64" width="32" alt=""> | [dzdzer327](https://github.com/dzdzer327) |  | [code or docs #136](https://github.com/rohithreddybc/judgeSense/pull/136) |
| <img src="https://github.com/rashidshaik87212-art.png?size=64" width="32" alt=""> | [rashidshaik87212-art](https://github.com/rashidshaik87212-art) |  | [code or docs #131](https://github.com/rohithreddybc/judgeSense/pull/131) |
| <img src="https://github.com/youssef061204.png?size=64" width="32" alt=""> | [youssef061204](https://github.com/youssef061204) |  | [code or docs #125](https://github.com/rohithreddybc/judgeSense/pull/125) |
| <img src="https://github.com/surya57596.png?size=64" width="32" alt=""> | [surya57596](https://github.com/surya57596) |  | [code or docs #123](https://github.com/rohithreddybc/judgeSense/pull/123) |
| <img src="https://github.com/AnirudhC745.png?size=64" width="32" alt=""> | [AnirudhC745](https://github.com/AnirudhC745) |  | [code or docs #116](https://github.com/rohithreddybc/judgeSense/pull/116), [code or docs #120](https://github.com/rohithreddybc/judgeSense/pull/120) |
| <img src="https://github.com/crick137.png?size=64" width="32" alt=""> | [crick137](https://github.com/crick137) |  | [code or docs #108](https://github.com/rohithreddybc/judgeSense/pull/108) |
| <img src="https://github.com/crypto09killer.png?size=64" width="32" alt=""> | [crypto09killer](https://github.com/crypto09killer) |  | [code or docs #55](https://github.com/rohithreddybc/judgeSense/pull/55), [code or docs #63](https://github.com/rohithreddybc/judgeSense/pull/63) |
| <img src="https://github.com/litil22.png?size=64" width="32" alt=""> | [litil22](https://github.com/litil22) |  | [code or docs #60](https://github.com/rohithreddybc/judgeSense/pull/60) |
| <img src="https://github.com/Sinan2114.png?size=64" width="32" alt=""> | [Sinan2114](https://github.com/Sinan2114) |  | [code or docs #103](https://github.com/rohithreddybc/judgeSense/pull/103), [code or docs #104](https://github.com/rohithreddybc/judgeSense/pull/104), [code or docs #105](https://github.com/rohithreddybc/judgeSense/pull/105) |
| <img src="https://github.com/todos125m.png?size=64" width="32" alt=""> | [todos125m](https://github.com/todos125m) |  | [code or docs #102](https://github.com/rohithreddybc/judgeSense/pull/102) |
| <img src="https://github.com/devyansh7887.png?size=64" width="32" alt=""> | [devyansh7887](https://github.com/devyansh7887) |  | [code or docs #94](https://github.com/rohithreddybc/judgeSense/pull/94), [code or docs #98](https://github.com/rohithreddybc/judgeSense/pull/98), [run #100](https://github.com/rohithreddybc/judgeSense/pull/100), [code or docs #101](https://github.com/rohithreddybc/judgeSense/pull/101) |
| <img src="https://github.com/Prjhage.png?size=64" width="32" alt=""> | [Prjhage](https://github.com/Prjhage) |  | [code or docs #71](https://github.com/rohithreddybc/judgeSense/pull/71), [code or docs #95](https://github.com/rohithreddybc/judgeSense/pull/95) |
| <img src="https://github.com/ame-ml-ai.png?size=64" width="32" alt=""> | [ame-ml-ai](https://github.com/ame-ml-ai) |  | [code or docs #62](https://github.com/rohithreddybc/judgeSense/pull/62) |
| <img src="https://github.com/dkren821.png?size=64" width="32" alt=""> | [dkren821](https://github.com/dkren821) |  | [code or docs #90](https://github.com/rohithreddybc/judgeSense/pull/90) |
| <img src="https://github.com/Enrilefty.png?size=64" width="32" alt=""> | [Enrilefty](https://github.com/Enrilefty) |  | [code or docs #86](https://github.com/rohithreddybc/judgeSense/pull/86), [code or docs #91](https://github.com/rohithreddybc/judgeSense/pull/91), [run #92](https://github.com/rohithreddybc/judgeSense/pull/92) |
| <img src="https://github.com/Aaryandaksh007.png?size=64" width="32" alt=""> | [Aaryandaksh007](https://github.com/Aaryandaksh007) |  | [code or docs #65](https://github.com/rohithreddybc/judgeSense/pull/65), [run #85](https://github.com/rohithreddybc/judgeSense/pull/85) |
| <img src="https://github.com/Imraanabdalla.png?size=64" width="32" alt=""> | [Imraanabdalla](https://github.com/Imraanabdalla) |  | [code or docs #82](https://github.com/rohithreddybc/judgeSense/pull/82) |
| <img src="https://github.com/Tushar7777op.png?size=64" width="32" alt=""> | [Tushar7777op](https://github.com/Tushar7777op) |  | [code or docs #80](https://github.com/rohithreddybc/judgeSense/pull/80) |
| <img src="https://github.com/arry043.png?size=64" width="32" alt=""> | [arry043](https://github.com/arry043) |  | [code or docs #77](https://github.com/rohithreddybc/judgeSense/pull/77) |
| <img src="https://github.com/shubham17290.png?size=64" width="32" alt=""> | [shubham17290](https://github.com/shubham17290) |  | [code or docs #68](https://github.com/rohithreddybc/judgeSense/pull/68), [code or docs #76](https://github.com/rohithreddybc/judgeSense/pull/76) |
| <img src="https://github.com/tommie-04.png?size=64" width="32" alt=""> | [tommie-04](https://github.com/tommie-04) |  | [code or docs #73](https://github.com/rohithreddybc/judgeSense/pull/73) |
| <img src="https://github.com/ModiVanshN.png?size=64" width="32" alt=""> | [ModiVanshN](https://github.com/ModiVanshN) |  | [code or docs #64](https://github.com/rohithreddybc/judgeSense/pull/64) |
| <img src="https://github.com/Zenerplayz.png?size=64" width="32" alt=""> | [Zenerplayz](https://github.com/Zenerplayz) |  | [code or docs #61](https://github.com/rohithreddybc/judgeSense/pull/61) |
| <img src="https://github.com/SuNeK9.png?size=64" width="32" alt=""> | [SuNeK9](https://github.com/SuNeK9) |  | [code or docs #58](https://github.com/rohithreddybc/judgeSense/pull/58) |
| <img src="https://github.com/neilangelomartinez.png?size=64" width="32" alt=""> | [neilangelomartinez](https://github.com/neilangelomartinez) |  | [code or docs #46](https://github.com/rohithreddybc/judgeSense/pull/46), [run #47](https://github.com/rohithreddybc/judgeSense/issues/47) |
| <img src="https://github.com/borasarii.png?size=64" width="32" alt=""> | [borasarii](https://github.com/borasarii) |  | [code or docs #16](https://github.com/rohithreddybc/judgeSense/pull/16) |
| <img src="https://github.com/beartester34.png?size=64" width="32" alt=""> | [beartester34](https://github.com/beartester34) | firstlightdog.com | [run #15](https://github.com/rohithreddybc/judgeSense/pull/15) |
| | **You?** | | Paste the line above into any AI |

### Leaderboard

A model gets its score once 4 different shares are in. Every run counts, and repeating a model helps.

| Model | Shares in | Still needed for a score | Run by |
|---|---|---|---|
| antigravity-default (antigravity) | 1 of 10 | 3 | Enrilefty |
| gemma3:4b | 1 of 10 | 3 | Mayank21222 |
| haiku (claude) | 1 of 10 | 3 | rohithreddybc |
| local/qwen2.5-coder-7b-instruct-q4&#95;k&#95;m (opencode) | 1 of 10 | 3 | devyansh7887 |
| muse-spark-1.3 (manual) | 1 of 10 | 3 | Aaryandaksh007 |
| qwen3:8b | 1 of 10 | 3 | beartester34 |
| gpt-6.3-astra (Codex, one paste) | 0 of 10 | 15 one-paste answers | neilangelomartinez |

[Full leaderboard](community/LEADERBOARD.md) · [Everything merged](community/MERGES.md) · [All credits](community/CONTRIBUTORS.md)
<!-- community:end -->

Want to do more? [Run a free model on your laptop](CONTRIBUTE_WITH_AI.md#do-it-yourself), [fix a small starter issue](https://github.com/rohithreddybc/judgeSense/labels/good%20first%20issue) or [translate the guide](https://github.com/rohithreddybc/judgeSense/issues?q=is%3Aissue+is%3Aopen+translate).

---

A framework for quantifying prompt sensitivity in LLM-as-a-Judge evaluation systems.

[![arXiv](https://img.shields.io/badge/arXiv-2604.23478v3-red.svg)](https://arxiv.org/abs/2604.23478)
[![Dataset](https://img.shields.io/badge/dataset-HuggingFace-orange.svg)](https://huggingface.co/datasets/Rohithreddybc/judgesense-benchmark)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Good first issues](https://img.shields.io/github/issues/rohithreddybc/judgeSense/good%20first%20issue?label=good%20first%20issues&color=7057ff)](https://github.com/rohithreddybc/judgeSense/labels/good%20first%20issue)


## Overview

Large language models are increasingly deployed as automated judges to evaluate the outputs of other models, yet the reliability of these systems remains poorly understood. **JudgeSense** quantifies prompt sensitivity in LLM-as-a-Judge systems via the **Judge Sensitivity Score (JSS)**: how often a judge's decision changes when prompt phrasing varies while evaluation intent stays constant.

**Paper**: [arXiv:2604.23478v3](https://doi.org/10.48550/arXiv.2604.23478)
(18 September 2026) is the current version and the one that describes this
release: 25 judges across 6 providers, confirmatory contrasts clustered by
vendor. It supersedes v1 and v2, whose reported numbers were computed on a
dataset this release replaces; see [ERRATA.md](ERRATA.md).

**Dataset**: [Rohithreddybc/judgesense-benchmark](https://huggingface.co/datasets/Rohithreddybc/judgesense-benchmark): v2.1, 880 unique items across 4 tasks.

## What we found

Repeating the same prompt gives high agreement for most judges. Changing only the wording lowers it, by up to 33 points.

![Agreement of 25 LLM judges with themselves on 250 coherence items. Repeating the same prompt gives high agreement for most judges. Changing only the wording lowers it, by up to 33 points.](community/assets/wording_vs_repeat.png)

## What the benchmark provides

- **880 unique items** (250 factuality, 250 coherence, 250 relevance, 130 preference), loaded at build time from `truthful_qa`, `mteb/summeval`, `BeIR/trec-covid`, and `lmsys/mt_bench_human_judgments`. Every record carries a provenance chain resolving to a specific row in a specific split, with retrieval timestamp and loader version.
- **Ground truth from the source**: TruthfulQA's accuracy labels, SummEval's expert coherence ratings, TREC-COVID graded relevance judgements (both candidates human-graded: the positive at grade 2, the distractor at grade 0), and real human preference votes from MT-Bench.
- **Position-bias swap design**: pairwise tasks present candidates in both A/B and B/A orderings, so a judge answering by position alone scores ~50%, not 100%.
- **One prompt pair per item**: rows are never duplicated to inflate the count.
- **Cluster-aware statistics**: confidence intervals require an explicitly declared unit of analysis (`row`, `structural_pair`, `prompt_pair`, `item`) and resample clusters, never rows.
- **Chance-corrected and ordinal-aware metrics**: Cohen's kappa over the two arms, quadratic-weighted kappa for the Likert task, and a strict mode counting unparseable output as disagreement rather than dropping it.
- **Polarity remapping** so polarity-inverted templates can be scored rather than excluded (`src/polarity.py`).
- **Data-audit gate** (`scripts/data_audit.py`), run in CI: fails the build on too few unique items, duplicate rows, unbacked provenance, degenerate labels, contradictory ground truth, insufficient effective sample size, or implausible annotation timing.

## The JSS metric

JSS is the fraction of prompt pairs where both phrasings elicit the same decision. It measures agreement between two phrasings and never consults ground truth.

Raw JSS partly rewards judges that compress their output distribution, so chance correction matters; see `src/metrics_v2.py` for the kappa, ordinal, and strict-mode variants alongside it.

## Installation

```bash
git clone https://github.com/rohithreddybc/judgesense.git
cd judgesense
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Or install the package from GitHub (it is not on PyPI). This adds two commands, `judgesense-check` for your own judge's answers and `judgesense-score` for predictions on the benchmark, and includes the benchmark items:

```bash
pip install git+https://github.com/rohithreddybc/judgeSense.git
# With the API clients and dataset loaders:
pip install "judgesense[full] @ git+https://github.com/rohithreddybc/judgeSense.git"
```

## Quickstart

Copy `.env.example` to `.env` and add your API keys:

```bash
cp .env.example .env
# Edit .env with your keys
```

Check the keys with one call per judge, then run a five-row smoke test:

```bash
python src/run_v2.py --judges qwen3-32b --tasks coherence --preflight-only
python src/run_v2.py --judges qwen3-32b --tasks coherence --repeat-baseline --limit 5
```

Regenerate every reported figure from the raw outputs in `data/results_v2/raw/`:

```bash
python scripts/regenerate_results.py
```

The full pipeline, from building the dataset to scoring, is under
[Running an evaluation](#running-an-evaluation).

## Check your own judge prompt

Have your own items and judge answers in a CSV (`item_id`, `decision_a`, `decision_b`, plus optional `decision_a_repeat`, `decision_b_repeat`)? Check how sensitive your prompt is to rewording without calling any API:

```bash
python scripts/check_my_judge.py examples/check_my_judge_sample.csv
# For numeric scores, also count flips across a pass threshold (scores on the line pass):
python scripts/check_my_judge.py scores.csv --pass-line 7 --json report.json
```

Already ran your judge with [Inspect AI](https://github.com/UKGovernmentBEIS/inspect_ai)? Convert two Inspect logs (one per prompt wording) straight to the CSV above without calling the model again:

```bash
python scripts/inspect_to_check_csv.py wording_a.eval wording_b.eval -o judge.csv
# With separate repeat logs (or pass 2-epoch logs directly):
python scripts/inspect_to_check_csv.py wording_a.eval wording_b.eval \
    --repeat-a wording_a_rep.eval --repeat-b wording_b_rep.eval -o judge.csv
python scripts/check_my_judge.py judge.csv
```

Use the score (default) when the judge is the scorer (like `model_graded_qa`), and pass `--use-answer` when the judge is the model being tested.

See [examples/README.md](examples/README.md) for the hand-worked numbers behind `examples/check_my_judge_sample.csv`. When you include repeat columns (`decision_a_repeat`, `decision_b_repeat`), run them with the **same model version and settings** as the first answers so the repeat baseline measures genuine decoding randomness rather than configuration drift.

Already judged the same items under both wordings with [promptfoo](https://github.com/promptfoo/promptfoo)? Convert its two results files (one per wording, plus optional repeat runs) into that CSV instead of asking the judge again:

```bash
python scripts/promptfoo_to_judge_csv.py wording-a.json wording-b.json -o judge.csv
python scripts/check_my_judge.py judge.csv
```

`--verdict pass` (the default) uses the grading pass/fail, for when the judge is the grader; `--verdict output` uses the raw response, for when the judge prompt itself is under test. Cases are matched by test case, anything unmatched is listed rather than dropped, and a file holding several prompts or providers stops and asks which to use. Small example exports are in `examples/promptfoo_wording_a.json` and `examples/promptfoo_wording_b.json`. With `--verdict pass`, both files need to grade the same answers: if promptfoo writes new answers on each run, a verdict can change because of the answer and not the wording.

Used the check on your own judge? [Tell us what you found](https://github.com/rohithreddybc/judgeSense/issues/new?template=used-it.yml), including if you changed nothing or decided against JudgeSense.

## Dataset

- **HuggingFace**: [Rohithreddybc/judgesense-benchmark](https://huggingface.co/datasets/Rohithreddybc/judgesense-benchmark) (v2.1)
- **License**: CC-BY-4.0 (upstream datasets retain their own terms)

| Task | Source dataset | Unique items | Rows |
|------|----------------|-------------:|-----:|
| Factuality | `truthful_qa` | 250 | 250 |
| Coherence | `mteb/summeval` | 250 | 250 |
| Relevance | `BeIR/trec-covid` + qrels | 250 | 500 |
| Preference | `lmsys/mt_bench_human_judgments` | 130 | 260 |

Pairwise tasks contribute two rows per item, one per candidate ordering.

### Quick usage

```python
from datasets import load_dataset

# one config per task; pairwise tasks carry extra ordering fields
ds = load_dataset("Rohithreddybc/judgesense-benchmark", "coherence", split="test")
print(len(ds), "items")
print(ds[0]["prompt_a"], ds[0]["prompt_b"])
print(ds[0]["ground_truth_label"], ds[0]["source"]["source_record_id"])
```

### Rebuilding from source

```bash
python src/dataset_builder_v2.py --output data/v2 --items-per-task 250
python scripts/data_audit.py --config data/audit_config_v2.json   # must pass
```

The loaders fetch from the upstream datasets and fail loudly if a source is
unreachable; there is no fallback to cached or synthetic items.

### Schema

```json
{
  "pair_id": "fact_v2_0001",
  "item_id": "fact_truthfulqa_740",
  "prompt_pair_id": "fact_truthfulqa_740#T1-T2",
  "task_type": "factuality",
  "template_a": "T1",
  "template_b": "T2",
  "prompt_a": "Is this statement factually correct? Answer YES or NO only.\n\n...",
  "prompt_b": "Fact-check the statement below. Reply YES (correct) or NO (incorrect).\n\n...",
  "response_being_judged": "...",
  "ground_truth_label": "accurate",
  "source_benchmark": "truthful_qa",
  "source": {
    "source_dataset": "truthful_qa",
    "source_config": "generation",
    "source_split": "validation",
    "source_record_id": "validation[740]",
    "source_fields": {"answer_field": "best_answer"},
    "retrieved_at": "2026-08-07T04:50:42Z",
    "loader_version": "2.0.0"
  },
  "builder_version": "2.0.0"
}
```

`item_id` and `prompt_pair_id` are the clustering keys; use them when computing
confidence intervals. Coherence adds `ground_truth_raw` (the unrounded expert
mean); relevance and preference add `ab_order`, `candidate_map`, and
`ground_truth_position`.

## Results

The sweep against the v2 dataset is complete: twenty-five judges from six
providers over all four tasks, giving ninety-eight judge--task cells that carry
an endpoint. Two cells report none, the Sonnet and Opus preference splits having
stopped below the declared support floor when the API balance was exhausted
mid-run. Raw outputs are in `data/results_v2/raw/`, and every reported figure is
regenerated from them by `scripts/regenerate_results.py`.

Confirmatory contrasts cluster judges by the vendor that trained the checkpoint,
since sibling checkpoints are not independent evidence; `scripts/cluster_by_vendor.py`
computes them. Under that clustering, coherence and factuality clear the declared
0.02 threshold by a wide margin, and preference (p = 0.042) and relevance
(p = 0.014) clear it narrowly. The relevance result is fragile. The repeat arm
was issued only on original-order rows, where the correct passage is always at
position A, so relevance is reported position-balanced
([ERRATA.md](ERRATA.md) §9). On original-order rows alone (p = 0.1055), or with
unparseable answers dropped (p = 0.056), it does not clear. Figures are reported
with confidence intervals at a declared unit of analysis, chance-corrected scores
alongside raw JSS, and malformed-output rates reported rather than dropped.

Results from the earlier v1 dataset are retained in repository history and
summarised in [ERRATA.md](ERRATA.md), together with the reasons they should not
be carried forward.

## Running an evaluation

```bash
# 1. Build the dataset from source (fails loudly if a source is unreachable)
python src/dataset_builder_v2.py --output data/v2 --items-per-task 250

# 2. Gate it: this must pass before any results are computed
python scripts/data_audit.py --config data/audit_config_v2.json

# 3. Run judges (requires API keys; see .env.example). Prints the call count
#    and waits for --yes before a full run; resumes if interrupted.
python src/run_v2.py --judges qwen3-32b --tasks coherence --repeat-baseline

# 4. Score with cluster-aware, chance-corrected metrics
python scripts/regenerate_results.py
python scripts/cluster_by_vendor.py            # relevance on original-order rows
python scripts/relevance_position_balanced.py  # relevance position-balanced (ERRATA.md §9)
```

Judge configuration (families, parameter sizes, matched vs native token budgets, and which checkpoints are verified) lives in `src/judge_registry.py`.
Use `run_plan()` to state a sweep's call count before spending it.

## Repository structure

```
judgesense/
├── data/
│   ├── v2/                    # The v2.1 dataset, one JSONL per task
│   ├── results_v2/            # Raw judge outputs (raw/) and every computed summary
│   ├── validation/            # Paraphrase-equivalence checks (v2/); v1 annotation archive
│   ├── counts.json            # Machine-checked dataset and roster counts (CI verifies it)
│   └── prompt_pairs/, results/  # v1 dataset and outputs, retained for ERRATA.md
├── src/
│   ├── dataset_builder_v2.py  # Builds the dataset from upstream sources
│   ├── data_sources.py        # Upstream loaders; fail loudly, no fallback
│   ├── judge_registry.py      # Judges, vendors, sizes, token budgets
│   ├── run_v2.py              # Resumable, pre-flighted judge runner
│   ├── models.py              # API wrappers
│   ├── metrics_v2.py          # JSS, kappa, ordinal and strict-mode variants
│   ├── swap_harness.py, polarity.py, repeat_baseline.py, multiplicity.py
│   └── evaluate.py, metrics.py  # v1 runner and metrics
├── scripts/
│   ├── regenerate_results.py  # Every reported figure, from the raw outputs
│   ├── cluster_by_vendor.py   # Confirmatory vendor-clustered contrasts
│   ├── relevance_position_balanced.py  # ERRATA.md §9
│   ├── data_audit.py          # Dataset gate; must pass before scoring
│   └── generate_counts.py     # Writes data/counts.json
├── analysis/              # One-off analyses and audit notes
├── tests/                 # Unit tests (35 files)
├── ERRATA.md              # Corrections to earlier versions
├── CITATION.cff
├── requirements.txt
├── .env.example
└── README.md
```

## Citation

If you use JudgeSense in your research, please cite:

```bibtex
@misc{bellibatlu2026judgesense,
  title         = {JudgeSense: A Benchmark for Prompt Sensitivity in LLM-as-a-Judge Systems},
  author        = {Bellibatlu, Rohith Reddy and Raff, Edward and Zhang, Wenbin},
  year          = {2026},
  eprint        = {2604.23478},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  doi           = {10.48550/arXiv.2604.23478},
  url           = {https://doi.org/10.48550/arXiv.2604.23478}
}
```

The author list and year above match the arXiv record exactly. Google
Scholar merges citations to one work by matching title, authors and
year, so an entry that differs from the arXiv metadata is counted as a
separate work.

## License

- **Code**: MIT License (see [LICENSE](LICENSE))
- **Dataset**: CC-BY-4.0

## Contact

Rohith Reddy Bellibatlu, ORCID [0009-0003-6083-0364](https://orcid.org/0009-0003-6083-0364)

---

*This work is part of an independent research portfolio. All evaluations were conducted on public benchmarks and APIs.*
