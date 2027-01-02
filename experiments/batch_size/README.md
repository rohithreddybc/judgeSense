# Batch size on share 1

[Study plan](https://github.com/rohithreddybc/judgeSense/issues/12#issuecomment-8283234666)

I used SmolLM2 135M (`smollm2:135m`, digest `9077fe9d2ae1`) through Ollama 0.40.26 on Apple M3. Each size used the same shuffled order and item IDs from `batch.plan` on share 1. Each pass split that order into consecutive groups and used `batch.build_batch_prompt` even for single items. The four passes were A, B, A, B. Each request started a fresh conversation with temperature 0.2, seed 12, a requested context of 16,384 tokens (Ollama capped it at 8,192) and a 1,600-token output limit.

Repeat agreement compares each wording with its repeat (50 comparisons per task). Wording agreement compares the first A and B passes (25 comparisons per task). Missing includes absent or duplicate IDs and empty answers. Unreadable includes those plus answers the task parser could not label, out of 100 per task. The community scorer counts comparisons involving unreadable answers as disagreements.

| Batch | Task | Repeat | Wording | Missing | Unreadable |
|---:|---|---:|---:|---:|---:|
| 1 | Factuality | 5/50 (10%) | 1/25 (4%) | 82 | 90 |
| 1 | Coherence | 1/50 (2%) | 0/25 (0%) | 98 | 98 |
| 10 | Factuality | 0/50 (0%) | 0/25 (0%) | 100 | 100 |
| 10 | Coherence | 0/50 (0%) | 0/25 (0%) | 100 | 100 |
| 50 | Factuality | 0/50 (0%) | 0/25 (0%) | 100 | 100 |
| 50 | Coherence | 0/50 (0%) | 0/25 (0%) | 100 | 100 |

Only 12 of 200 requested labels were readable at size 1. At sizes 10 and 50 the parser recovered no labels by ID. The zeros there come entirely from scoring unreadable answers as disagreements. This run cannot establish how batch size affects consistency among valid verdicts. Using the same seed for repeated prompts also limits the repeat comparison.

## Replay

From the repository root, run `python -m experiments.batch_size.compare` to score the saved JSONL files. Each line stores the requested IDs and the raw response for one call, in request order. To collect fresh replies, use a clean copy without the three JSONL files, serve the model on port 11456 and append `--run`. The script refuses to overwrite an existing run.
