# JudgeSense: A Benchmark for Prompt Sensitivity in LLM-as-a-Judge Systems

A framework for quantifying prompt sensitivity in LLM-as-a-Judge evaluation systems.

[![arXiv](https://img.shields.io/badge/arXiv-2604.23478v3-red.svg)](https://arxiv.org/abs/2604.23478)
[![Dataset](https://img.shields.io/badge/dataset-HuggingFace-orange.svg)](https://huggingface.co/datasets/Rohithreddybc/judgesense-benchmark)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## Overview

Large language models are increasingly deployed as automated judges to evaluate the outputs of other models, yet the reliability of these systems remains poorly understood. **JudgeSense** quantifies prompt sensitivity in LLM-as-a-Judge systems via the **Judge Sensitivity Score (JSS)**: how often a judge's decision changes when prompt phrasing varies while evaluation intent stays constant.

**Paper**: [arXiv:2604.23478v3](https://doi.org/10.48550/arXiv.2604.23478)
(18 September 2026) is the current version and the one that describes this
release: 25 judges across 6 providers, confirmatory contrasts clustered by
vendor. It supersedes v1 and v2, whose reported numbers were computed on a
dataset this release replaces; see [ERRATA.md](ERRATA.md).

**Dataset**: [Rohithreddybc/judgesense-benchmark](https://huggingface.co/datasets/Rohithreddybc/judgesense-benchmark): v2.1, 880 unique items across 4 tasks.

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

Or install the package from GitHub (metrics only, minimal dependencies; it is not on PyPI):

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
