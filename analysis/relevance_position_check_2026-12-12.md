# Relevance position check, 2026-12-12

Public review: https://prereview.org/reviews/25028760. Script: `scripts/relevance_position_balanced.py`. Output: `data/results_v2/relevance_position_balanced.json`. Local files only, deterministic, no API calls.

## Finding

In `data/results_v2/raw`, all 25 relevance files hold 250 original rows with the correct passage at A and 250 swapped rows with it at B. That is 6,250 and 6,250 after keeping the last write per pair_id; the raw line counts are 6,273 and 6,271 because retried rows appear twice. Repeat calls exist only on original rows, so the paper's relevance DeltaJSS (`_repeat_delta` in `regenerate_results.py`) used only rows with the answer at A. Section 3.3 said the answer sits at A in half the rows, which is true of the split but not of the rows behind the endpoint. The swapped rows were in the released data and in Table 1's JSS column, but not in DeltaJSS.

## Three readings

All three use the paper's parser and support rule (provider refusals and failed calls excluded, unparseable answers counted as disagreement), the item-clustered bootstrap with 2,000 resamples and seed 42, and the paper's readable set (24 cells; the Sonnet cell is excluded for its 0.789 ceiling).

- original: answer at A. Reproduces the paper exactly (largest difference to `metrics_summary.json` is 0).
- swapped: paraphrase agreement on swapped rows (answer at B) minus the original-row repeat ceiling.
- balanced: per item, the mean of its original-row and swapped-row paraphrase agreement, minus the original-row repeat ceiling; only items usable in both orders are kept. This is the reported result because each item then counts its A row and B row equally, and the bootstrap unit stays the item.

Limit: no repeat call was issued on swapped rows in the API runs, so every reading uses the ceiling measured at A. The ceiling at B is unknown. In the agent-harness data, repeats exist on both orders and Haiku's ceiling is 0.822 at A and 0.836 at B, so a large gap is not expected, but that is one judge.

## Old vs new: pooled relevance, paper parser

| Number | Original (paper) | Swapped only | Balanced (new headline) |
|---|---:|---:|---:|
| Pooled mean DeltaJSS, 24 judges | -0.034 | -0.050 | -0.042 |
| Unclustered p, null of zero | 7.9e-8 | 7.0e-9 | 5.9e-12 |
| Vendor-clustered SE (8 vendors) | 0.0104 | 0.0104 | 0.0080 |
| Clustered SE over unclustered SE | 1.63 | 1.22 | 1.31 |
| Clustered p, null of zero | 0.0131 | 0.0021 | 0.0012 |
| Clustered one-sided p against 0.02 | 0.1055 | 0.0124 | 0.0144 |
| Same, Holm-adjusted over four tasks | 0.1055 | 0.0249 | 0.0288 |
| Verdict against the 0.02 threshold | not established | clears | clears |
| Unclustered test against 0.02: z, p | -2.23, 1.3e-2 | -3.46, 2.7e-4 | -3.60, 1.6e-4 |
| Cells inside the 0.02 threshold (of 24) | 9 | 3 | 4 |
| Cells whose own MDE exceeds their effect (of 24) | 13 | 12 | 7 |
| Same, all 87 readable cells | 36 | 35 | 30 |
| Benjamini-Hochberg 10% FDR, relevance cells | 17 | 18 | 22 |
| Benjamini-Hochberg 10% FDR, all 87 cells | 68 | 69 | 73 |
| Topic-clustered mean, 50 topics, [95% CI] | -0.0385 [-0.0465, -0.0305] | -0.0521 [-0.0622, -0.0425] | -0.0453 [-0.0530, -0.0378] |
| Mean over all 25 cells, no readability bar | -0.039 | -0.058 | -0.048 |
| Within-task spread across judges | 0.122 | 0.202 | 0.130 |
| Within-judge spread over 16 judges: min / median / max | 0.026 / 0.146 / 0.274 | not computed | 0.044 / 0.127 / 0.274 |
| Haiku, direct API, relevance row | -0.058 | -0.062 | -0.060 |

The order gap behind this: paraphrase agreement is higher on original rows for 16 of 25 judges (mean +0.015) under the paper's support rule. The review's 18 of 25 and +0.019 reproduce (18, +0.0186) when provider refusals are also counted as disagreement, which changes the cells that carry provider refusals. With unparseable answers dropped the gap is 14 of 25 and +0.0032, also matching the review.

## Per-judge DeltaJSS

Ceiling is the original-row repeat agreement. The last two columns drop unparseable answers and use items parseable in both orders.

| Judge | Ceiling (A) | Original | Swapped | Balanced [95% CI] | Original, dropped | Balanced, dropped |
|---|---:|---:|---:|---|---:|---:|
| claude-haiku | 0.990 | -0.058 | -0.062 | -0.060 [-0.082, -0.040] | -0.053 | -0.055 |
| claude-opus-4-7 | 0.998 | -0.036 | -0.032 | -0.032 [-0.049, -0.017] | -0.032 | -0.032 |
| claude-sonnet (not read) | 0.789 | -0.158 | -0.250 | -0.206 [-0.250, -0.165] | n/a | n/a |
| deepseek-v4-flash-ds | 0.952 | -0.008 | -0.004 | -0.006 [-0.024, +0.016] | -0.008 | -0.008 |
| deepseek-v4-flash | 0.962 | -0.006 | -0.030 | -0.018 [-0.038, +0.000] | -0.002 | -0.014 |
| deepseek-v4-pro | 0.968 | +0.008 | -0.024 | -0.008 [-0.022, +0.004] | +0.004 | +0.002 |
| gemini-3.7-flash | 0.992 | -0.012 | -0.008 | -0.010 [-0.022, +0.000] | -0.012 | -0.010 |
| gemini-flash | 0.950 | -0.058 | -0.086 | -0.072 [-0.094, -0.050] | -0.040 | -0.045 |
| gemma-4-31b | 0.904 | -0.040 | -0.036 | -0.038 [-0.056, -0.022] | -0.016 | -0.016 |
| glm-5.2 | 0.970 | +0.002 | -0.042 | -0.020 [-0.042, +0.002] | -0.002 | -0.020 |
| kimi-k3 | 0.994 | -0.014 | -0.030 | -0.022 [-0.038, -0.008] | -0.014 | -0.022 |
| llama-3.3-70b | 0.926 | -0.046 | -0.026 | -0.036 [-0.058, -0.016] | -0.025 | -0.023 |
| llama-4-maverick | 0.998 | -0.022 | -0.050 | -0.036 [-0.054, -0.020] | -0.020 | -0.027 |
| llama-4-scout | 0.974 | -0.070 | -0.202 | -0.136 [-0.166, -0.108] | -0.069 | -0.107 |
| llama3-8b | 0.992 | -0.072 | -0.120 | -0.096 [-0.126, -0.072] | -0.069 | -0.092 |
| magistral-small | 0.936 | -0.088 | -0.024 | -0.056 [-0.090, -0.024] | -0.086 | -0.054 |
| mistral-medium | 0.976 | -0.060 | +0.000 | -0.030 [-0.052, -0.010] | -0.062 | -0.032 |
| mistral-small | 0.922 | -0.114 | -0.050 | -0.082 [-0.120, -0.044] | -0.112 | -0.082 |
| qwen-3.6-flash | 0.986 | +0.002 | -0.086 | -0.042 [-0.064, -0.018] | +0.002 | -0.036 |
| qwen3-14b | 0.960 | -0.004 | -0.052 | -0.028 [-0.050, -0.010] | -0.002 | -0.011 |
| qwen3-32b | 0.992 | -0.036 | -0.044 | -0.040 [-0.060, -0.022] | -0.035 | -0.035 |
| qwen3-8b | 0.908 | -0.032 | -0.044 | -0.038 [-0.058, -0.018] | -0.007 | -0.010 |
| qwen3.7-flash | 0.986 | -0.010 | -0.054 | -0.032 [-0.050, -0.016] | -0.010 | -0.030 |
| qwen3.8-27b-hf | 0.980 | -0.024 | -0.044 | -0.034 [-0.058, -0.012] | -0.019 | -0.029 |
| qwen | 0.974 | -0.026 | -0.042 | -0.034 [-0.052, -0.020] | -0.025 | -0.025 |

## Unparseable answers dropped

Relevance only: the other three tasks stay at the paper's parser (they were not re-scored under the drop rule).

| Number | Original | Swapped | Balanced |
|---|---:|---:|---:|
| Pooled mean DeltaJSS, 24 judges | -0.030 | -0.038 | -0.034 |
| Clustered one-sided p against 0.02 | 0.186 | 0.035 | 0.056 |
| Same, Holm-adjusted | 0.186 | 0.070 | 0.083 |
| Verdict | not established | not established | not established |

## Do the conclusions hold

- Rewording costs agreement on relevance: holds. The pooled mean is negative in all readings and the point-null test rejects in all of them.
- Relevance does not clear the 0.02 threshold: does not hold under the paper's parser. Balanced, the clustered p is 0.014 (Holm-adjusted 0.029) and the pooled mean is -0.042. It does hold when unparseable answers are dropped (balanced p 0.056). The claim depends on the parser, and neither reading supports calling relevance a clear null.
- Preference does not clear the threshold: its own numbers are unchanged (mean -0.045, p 0.0416), but Holm over four tasks is a step-down rule, and with relevance now rejecting, preference's adjusted p falls from 0.083 to 0.0416. Under the paper's parser it now clears too. This follows from multiplicity ordering, not from new evidence about preference. If relevance alone is scored with unparseable answers dropped, relevance does not clear and preference's adjusted p returns to 0.083.
- Only coherence and factuality clear the threshold: no longer holds under the paper's parser (four of four). With relevance scored with unparseable answers dropped, relevance and preference do not clear, as before.
- Coherence is the largest and least stable task: holds (-0.181 against -0.057 next, unchanged). The ranking of the sixteen fully readable judges by mean endpoint keeps the same extremes (gemini-3.7-flash most stable, llama-4-scout least) and the same fourth and fifth places; 14 of 16 judges still lose most on coherence.
- Relevance is the smallest pooled effect: holds, barely (-0.042 against preference -0.045). It is no longer the task with the most cells inside the threshold (4 of 24 against 6 of 20 for preference).
- Qwen-3 ladder: the middle model is still the most stable on relevance (-0.038, -0.028, -0.040).
- Agent harness: the harness relevance numbers (JSS 0.800, ceiling 0.829, delta -0.029) were already computed over both orders with repeats on both, so the harness side was balanced while the API side was original-only. With the balanced API delta the contraction is 52% instead of 50%; the stated range of 40 to 86% is unchanged.
- Shortcut controls, accuracy, entropy, refusal and common-support analyses use all rows and are unaffected.

## Not done

- The ceiling at B for the 25 API judges cannot be measured from logs on disk.
- The same check for preference (the review reports 74 canonical rows with the answer at A and 56 at B, and no systematic gap) was out of scope.
- The review's own rerun (Qwen3-8B and Qwen3-14B, 6,080 new calls) was not seen or repeated.
- `regenerate_results.py` and the downstream scripts were not changed; they still emit the original-only relevance numbers.
