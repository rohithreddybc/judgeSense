# JudgeSense for Inspect

JudgeSense measures how stable a model is as a judge. Each sample holds two
paraphrased judge prompts for the same item. The model answers both, each in a
fresh conversation (the paper's system prompt, then one prompt), and the score
records whether the two verdicts agree. 1,260 samples in four tasks: coherence
(1-5), factuality (YES/NO), preference (A/B) and relevance (A/B). Decoding:
temperature 0.0, max_tokens 1024. Paper: arXiv:2604.23478.

The Inspect port needs Python 3.11 or newer. The rest of the judgesense package
installs on 3.10.

## Usage

    uv sync
    uv run inspect eval judgesense_inspect/tasks.py@judgesense --model <model>

Tasks: `judgesense` (all four), `judgesense_coherence`, `judgesense_factuality`,
`judgesense_preference`, `judgesense_relevance`.

Data are read from `data/v2` in this checkout (SHA-256 and row counts checked).
Outside a checkout they are downloaded from a pinned commit. `JUDGESENSE_DATA_DIR`
points at another `data/v2` folder.

## Unparseable replies

`-T unparseable=disagree` (default, the paper's primary policy) counts a reply with
no usable verdict, including one naming both A and B, as a flip. `-T unparseable=drop`
leaves such samples unscored; inspect_ai excludes them before the metrics run, so
`n_samples` and `n_scored` count scored samples only and the dropped count is the
score's `unscored_samples`.

## Metrics

- `jss`: share of rows whose two verdicts agree, over all rows and both answer
  orders (the paper's jss_strict). `flip_rate` is 1 - jss. `jss_ci_low` and
  `jss_ci_high` are an item-clustered bootstrap interval. `jss_<task>` per task.
- `jss_original_order`: JSS on original-order rows only.
- `content_following_<task>`, `position_following_<task>`, `n_pairs_<task>` for
  preference and relevance: for each item and arm with both orders parsed, the
  verdict follows the content if its letter changes between orders and the position
  if it stays. A judge that always answers "A" has JSS 1.0 and zero content
  following (ERRATA section 10).
- `accuracy_vs_reference`: share of parseable verdicts equal to the dataset
  label. Read it as agreement with that label, not as truth.
