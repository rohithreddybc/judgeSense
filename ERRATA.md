# Errata — JudgeSense v1 dataset and results

**Status: the v1 dataset should not be used.** The accompanying paper was
withdrawn from NeurIPS 2026 (Evaluations and Datasets track) in July 2026 after
the defects below were verified against the released artifact.

This document records what is wrong, with the numbers, so that anyone who has
downloaded the dataset or cited the results can assess the impact. Every figure
here is reproducible from the released files using `scripts/data_audit.py`.

---

## 1. The dataset is smaller than described

It is described as 500 hand-validated prompt pairs. It contains **500 rows, but
202 unique prompt pairs over 75 unique underlying items**:

| Task | Rows | Unique items | Unique prompt pairs |
|---|---:|---:|---:|
| Factuality | 125 | 60 | 80 |
| **Coherence** | 125 | **5** | **25** |
| Relevance | 125 | 5 | 49 |
| Preference | 125 | 5 | 48 |
| **Total** | **500** | **75** | **202** |

Coherence carries the headline finding (the JSS range 0.39–0.99 that separates
judges) and rests on **five texts**. Rows are duplicated within each task, and
each was then evaluated in 3 runs and reported as N=375 per judge/task cell.

## 2. Source provenance is not accurate

Every record carries a `source_benchmark` field naming TruthfulQA, SummEval,
BEIR, or MT-Bench. Those strings are **hardcoded constants**. The dataset
builder contains no data-loading code of any kind — no `load_dataset`, no
download, no read from any source file. Every item is a Python literal written
in the builder.

The items are therefore **not drawn from those benchmarks**, and the fields
should not be relied on as provenance.

## 3. Coherence ground-truth labels are not coherence judgments

The `ground_truth_label` for coherence is generated as the enumeration index of
the item (`score_1` through `score_5`), not a rating of the text. Read
literally the labels run close to inverted: the least coherent text in the set
is assigned the highest score.

These labels do not enter the JSS computation — JSS measures agreement between
two prompt phrasings and never consults the ground truth — so the published JSS
numbers are not contaminated by this. But the field is unusable for any accuracy
evaluation, which is a plausible reason to reuse the dataset.

## 4. The second-annotator claim is not supported

The README, the dataset card, and the paper appendix state that all pairs were
validated by a primary annotator and independently re-reviewed by a second
annotator with full agreement.

The repository contains **500 annotation records, all carrying a single
annotator** (`reviewer: "rohit"`). No second annotator's records exist in the
repository. The claim of independent re-review is not supported by the artifact
and is withdrawn.

Annotation timing is also uneven. Per-record UTC timestamps show the factuality
session took 101 minutes and produced 50 non-equivalent labels, consistent with
genuine review. The other three sessions were all-YES at a median of 0.7–1.8
seconds per decision (relevance: 125 decisions in 3.2 minutes), which is not
consistent with reading and judging two prompts per decision.

## 5. Ten items have contradictory ground truth

Identical judged content appears with **opposite correct answers**:

| Split | Contradictions | Duplicated texts |
|---|---:|---:|
| Relevance | 5 | 5 |
| Preference | 5 | 5 |
| Factuality | 0 | 10 |
| Coherence | 0 | 5 |

A judge answering the same displayed text the same way is scored correct on one
and incorrect on the other, so those items measure nothing.

## 6. Confidence intervals understate uncertainty

The bootstrap resampled all 375 rows per judge/task cell independently. Those
rows are repeated measures: 3 runs nested within duplicated prompt pairs, nested
within a handful of unique items. Resampling them as independent observations
understates uncertainty.

Recomputed with a cluster bootstrap over the correct unit, intervals widen by
**2.8x** (clustering on unique prompt pair) to **3.9x** (clustering on unique
item).

**This falsifies a specific published claim.** The paper reports that the
GPT-5.5 and GPT-4o coherence intervals do not overlap, indicating a
statistically distinct reliability tier:

| Clustering | GPT-5.5 | GPT-4o | Verdict |
|---|---|---|---|
| As published (row) | [0.789, 0.864] | [0.885, 0.941] | separated |
| Unique prompt pair | [0.715, 0.923] | [0.795, 1.000] | **overlap** |
| Unique item | [0.597, 1.000] | [0.755, 1.000] | **overlap** |

The claim of a distinct tier is not supported. The qualitative finding that
judge robustness varies widely is not overturned by clustering alone — the
0.39–0.99 spread is far too large for that — but it rests on five items and
should be treated as provisional.

## 7. Reported counts are inconsistent

The paper and checklist variously report 9 and 13 judges, and 500 and 494 pairs.
The 494 figure is 500 minus a 6-pair exclusion list, but **none of those six
pair identifiers appear in the released data** (the factuality split ships 125
rows spanning `fact_001`–`fact_174`, non-contiguous). The exclusion filter never
fires on the released dataset. The released dataset is 500 rows.

## 8. A decision parser defect

The v1 output parser matched substrings, so the uppercased English article "a"
was read as decision "A", "Cannot determine" as "NO", and a "1–5" scale echo as
score 1.

Quantified against all 38,828 raw decisions, **305 (0.79%)** parse differently
under a strict parser. Mean JSS impact: coherence −0.0000, factuality +0.0006,
relevance −0.0099, preference −0.0191. The headline coherence result is
unaffected. The near-universal always-A behaviour on pairwise tasks is **not**
explained by this defect — its real cause is structural: both prompt variants
present the candidates in the same order in 125/125 pairs, so a judge that
answers by position alone agrees with itself on every pair.

## 9. v2 relevance: the headline measure used only rows with the answer at position A

*Added 12 December 2026. This concerns the v2 release and the current paper, not v1.*

In the relevance task, the correct passage is at A in all 250 original-order rows of every judge and at B in all 250 swapped rows (25 files; 6,273 original and 6,271 swapped rows as raw lines, 6,250 each after keeping the last write per `pair_id`). Repeat calls were issued only on original-order rows, so `DeltaJSS` for relevance, and the numbers derived from it, were computed only on rows with the correct passage at A. The paper's Section 3.3 stated that the answer is at A in half the rows, which is true of the split but not of the rows behind the endpoint.

This was reported in a public review: https://prereview.org/reviews/25028760. The review also reports that paraphrase agreement is higher on original rows for 18 of 25 judges (mean difference +0.019). Recomputed from the local logs: 18 of 25 and +0.0186 when refusals and unparseable answers count as disagreement; 16 of 25 and +0.0151 under the paper's support rule (provider refusals excluded); 14 of 25 and +0.0032 with unparseable answers dropped.

Correction: relevance is now reported position-balanced (per item, the mean of its original-row and swapped-row paraphrase agreement, minus the original-row repeat ceiling; the ceiling at B was never measured), with the original-only number alongside. Pooled relevance `DeltaJSS` moves from -0.034 (original only) to -0.042 (balanced; -0.050 on swapped rows alone). Against the 0.02 threshold with judges clustered by vendor, the one-sided p moves from 0.1055 to 0.0144, so relevance clears the threshold under the paper's parser; with unparseable answers dropped it does not (balanced p = 0.056). Because Holm correction is applied over four tasks, preference (own p unchanged at 0.0416) also clears under the paper's parser. The direction of the cost on relevance is unchanged.

Not changed: `scripts/regenerate_results.py` still emits the original-only relevance rows. The position-balanced numbers come from `scripts/relevance_position_balanced.py`; per-judge values and the full old-versus-new comparison are in `analysis/relevance_position_check_2026-12-12.md`. Preference canonical rows are not single-position (the review counts 74 at A and 56 at B) and were not re-examined here.

Independent check of the untested assumption (added 16 December 2026). Sunny Raghvendra Singh (@beartester34), who wrote the review, re-ran Qwen3-8B and Qwen3-14B with the repeat arm issued on both orders (vLLM, bf16, temperature 0, thinking off, the shipped prompts; 6,080 replies; script and replies at https://gist.github.com/beartester34/04dedad14a8359af822f2555136278ee). Re-scored here with the lenient first-label parser (`normalize_decision` in `src/models.py`), the repeat ceiling is the same at both positions in relevance (Qwen3-8B 0.996 at A, 1.000 at B; Qwen3-14B 1.000 at both), and the original-minus-swapped `DeltaJSS` gap comes from paraphrase agreement, which falls when the correct passage is at B (0.836 to 0.664 and 0.960 to 0.868). The paired gaps are +0.176 [0.11, 0.24] and +0.092 [0.04, 0.14]; preference shows none. Under the stricter parser that produced the paper's numbers (`parse_variant_output` in `src/structural_variants.py`, called from `src/run_v2.py`), 17 to 21 percent of his relevance replies are unparseable, because they state the answer and then give a reason that names both passages. The direction of the gap is unchanged (+0.116 [0.07, 0.17] and +0.080 [0.04, 0.12]), and preference still shows none, but the Qwen3-14B repeat ceiling is 0.048 lower at B [0.03, 0.07]. Equal ceilings at both positions are therefore shown only for replies both parsers can read. (Corrected 16 December 2026: an earlier version of this paragraph called `normalize_decision` the paper's parser.) Two limits apply: at temperature 0 on a local server the repeat is close to deterministic, so the rerun cannot test the run-to-run variation seen through hosted APIs, and the paper's Qwen3 runs used thinking on through the Hugging Face inference API with a 1,024-token budget, so only the direction, not the level, is comparable.

Second rerun (added 17 December 2026). Sunny Raghvendra Singh re-ran both models with thinking on, the system prompt sent in every Wave A call (`_SYSTEM_PROMPT` in `src/evaluate.py`; the logged hash prefix 25972df1c2c4 matches) and a 1,024-token cap shared by reasoning and answer, again with vLLM, bf16 and temperature 0 (6,080 replies; https://github.com/rohithreddybc/judgeSense/issues/2#issuecomment-7793507936). Re-scored here on the text after `</think>`, the strict parser (`parse_variant_output`), the lenient parser (`normalize_decision`) and the answer-line parser (`parse_answer_line` in `src/waveb.py` on the `waveB` branch) return the same label for every reply, because nearly every reply that closes its reasoning is a bare label; every unparseable reply is a call that reached the cap. In relevance the repeat ceiling is 0.898 at A and 0.888 at B for Qwen3-8B and 0.938 and 0.928 for Qwen3-14B, paraphrase agreement is 0.876 and 0.868, and 0.916 and 0.904, and the original-minus-swapped `DeltaJSS` gap is -0.002 [-0.030, 0.030] and +0.002 [-0.026, 0.030] (paired item bootstrap, 2,000 resamples), against +0.116 and +0.080 under the same parser in his first rerun. The cap was reached on 7.5% of Qwen3-8B relevance calls and 3.6% of Qwen3-14B relevance calls, against 7.7% and 2.7% in Wave A, and the Qwen3-8B levels are close to the Wave A original-order logs (paraphrase agreement 0.876 in both; ceiling 0.908 in Wave A); Qwen3-14B paraphrase agreement is lower than in Wave A (0.916 against 0.956). In preference, the Qwen3-8B gap of +0.050 [0.004, 0.100] contrasts the two orders rather than answer positions, since original-order rows place the preferred response at A in 74 of 130 items; split by the position of the preferred response it is -0.019 [-0.069, 0.027], and Qwen3-14B shows 0.000 [-0.054, 0.054]. Thinking and the system prompt changed together between the two reruns, so these results do not show which of the two removes the relevance gap. The pre-registered Wave B thinking study (`docs/WAVE_B_PREREGISTRATION.md` on the `waveB` branch, tag `waveB-prereg`, section 1) crosses thinking (off, on) with the system prompt (Wave A prompt, none) on the same two models; it is served differently (Ollama Q4_K_M builds, 4,096-token cap), so it separates the two factors without reproducing either rerun exactly.

## 10. Swap design protects accuracy, not JSS

*Added 16 December 2026, from the same review.*

Section 3.3 states that a judge that always answers "A" scores 0.500 under the swap design. That is true of position-corrected accuracy, not of JSS: a judge that always answers "A" agrees with itself across templates and scores JSS = 1.0. The swap design makes position-following detectable only if it is measured. `scripts/swap_consistency.py` now reports, per judge, the share of item-arm pairs whose label changes letter when the candidates are swapped (content-following) rather than keeping the same letter (position-following); output in `data/results_v2/swap_consistency.json`.

Content-following median across 25 judges: 0.896 in relevance (range 0.711 to 0.967) and 0.915 in preference (range 0.105 to 0.979; the 0.105 is claude-sonnet on 19 readable pairs). Of the 22 relevance cells with JSS of 0.90 or above, three follow content on fewer than 80% of pairs (claude-sonnet 0.771, mistral-medium 0.770, llama3-8b 0.798); in preference, two (claude-sonnet on 19 pairs, llama3-8b 0.798). High JSS in those cells partly reflects position stability rather than content stability.

## 11. Pooled contrasts with claude-opus-4-7 excluded

*Added 16 December 2026, from the same review.*

claude-opus-4-7 ran at the provider's default temperature, while every other judge ran at temperature 0, and its readable cells enter the pooled contrasts. Re-running the pooled, vendor-clustered and threshold tests without it (all raw files and summary rows for that judge removed from a clean copy of the repository) changes no verdict. Factuality: mean `DeltaJSS` -0.0567 to -0.0578, vendor-clustered p against the 0.02 threshold 0.0076 to 0.0072. Coherence: -0.1809 to -0.1810, p 0.0008 to 0.0010. Preference: unchanged (-0.0448, p 0.0416; the judge has no readable preference cell). Relevance, position-balanced: -0.0419 to -0.0423, p 0.0144 to 0.0160. With Holm correction over the four tasks, all four still clear the threshold, as with the judge included.

## 12. Four v2 relevance pairs show the same passage twice

*Added 30 December 2026.*

In 4 of the 250 v2 relevance pairs (8 of 500 rows), the two passages are the same text apart from punctuation, spacing or character encoding, although the source grades one of them 2 (fully relevant) and the other 0 (explicitly non-relevant). A judge has no basis in the text for choosing between them, so the reference label is not meaningful on these pairs.

| Pair | Difference between the two passages |
|---|---|
| `rele_v2_0067` | Six hyphens, ASCII in one and U+2010 in the other |
| `rele_v2_0146` | One en dash against a hyphen |
| `rele_v2_0232` | Two curly double quotes against straight ones |
| `rele_v2_0244` | Three missing spaces, and a Greek alpha written as `&#945;` |

@devyansh7887 reported the first three in https://github.com/rohithreddybc/judgeSense/issues/10 and contributed `scripts/check_relevance_pairs.py`, which lists all four.

Effect: leaving out these four items, with the same code otherwise, changes no pooled verdict. Position-balanced relevance `DeltaJSS` moves from -0.0419 to -0.0408, and its vendor-clustered one-sided p against the 0.02 threshold from 0.0144 to 0.0187; it still clears the threshold after Holm correction. The original-only number moves from -0.0343 to -0.0341 (p 0.1055 to 0.1125) and still does not clear it. With unparseable answers dropped, the balanced p moves from 0.056 to 0.061 and still does not clear it. The largest change in any judge's paraphrase agreement is 0.011. Some single-judge results do change: with false discovery rate control over all 87 readable cells, 19 relevance cells are significant instead of 22 in the position-balanced reading. `scripts/relevance_without_near_identical.py` reproduces these numbers.

Not changed: the v2 data files are frozen and keep all 250 pairs, and the published result files still include them.

---

## What is being done

A rebuilt v2 dataset is in progress on the `v2-rebuild` branch: 250 unique items
per task loaded from the real upstream benchmarks with per-item provenance
records, an A/B–B/A swap design so position-following cannot score as
consistency, cluster-aware and chance-corrected statistics, a strict parser, and
a CI data-audit gate that fails the build on every defect class listed above.
The v1 data fails that gate on 23 of 36 checks. (The two configs run different check sets: v1 emits 36, v2 emits 32 -- eight checks over each of four splits -- and reports 0 of 32 failed.)

The paper reports a completed three-judge sweep (claude-haiku, claude-sonnet, claude-opus-4-7) over the v2 dataset, held in data/results_v2/raw and regenerated into every reported figure by scripts/regenerate_results.py. Factuality, coherence and relevance are complete for all three judges; the preference split is complete for claude-haiku only, the other two having stopped mid-run when the API balance was exhausted. An earlier partial sweep made under a decoding configuration since corrected was discarded and does not enter the results. No human validation has been performed on v2

## Reproducing these findings

```bash
python scripts/data_audit.py --config data/audit_config.json
```

Last verified: August 2026.
