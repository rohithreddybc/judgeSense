# JudgeSense Wave C2: pre-registration of three Wave C judges at the provider's default settings

Status: version C2-2 (21 Dec 2026), frozen at the public tag `waveC2-prereg`. No Wave C2 model call was issued before the tag. Two independent reviews of version C2-1, one of the text and one of the code, found no blocking issue; C2-2 adds only the clarifications of the text that the text review suggested, listed under Amendments. The reviews were made by language model agents. The push and the runs rest on the owner's general approval of 20 Dec 2026, which included the instruction to use the credit before it expires; the owner had not read this text when it was tagged.

This document states only what differs from the Wave C pre-registration (`docs/WAVE_C_PREREGISTRATION.md`, tag `waveC-prereg`). Everything else in that document applies to Wave C2 unchanged, with "Wave C2" read for "Wave C", `python -m src.wavec2 --analyse` for the analysis command, `waveC2-prereg` for the tag, `data/results_waveC2` for the results directory and `docs/wave_c2` for the roster, the hashes, the gate template and the reproduction cost. Where that document counts six runs, Wave C2 has three. The rules for amendments apply too, and the Wave C document itself is not amended by this one.

**Which governs.** The runs are carried out by `src/wavec.py`, which is byte-identical to its version at `waveC-prereg`, with the settings of `src/wavec2.py` and `docs/wave_c2/roster.json`. All three are pinned with the Wave B files in `docs/wave_c2/hashes.json`. Where the text and the code disagree, the code at the tag governs and the disagreement is reported.

## 1. Question and state of knowledge

Wave C runs its judges at low effort, and only its run 6 (Opus 5.5 at medium effort) uses the thinking mode and effort that the provider sets by default. Wave C2 asks how large the position-balanced DeltaJSS of the other three judges is, on the same items, at their defaults. It is exploratory in the sense of Wave C: estimates and intervals only, with no test, no verdict and no weight in decision D7.

**What was known when this was written.** This text was written on 21 Dec 2026 at about 02:05 ET, while Wave C was running. Known by then were:

- the pilot verdicts of Wave C, which admitted all six runs. Each had 48 usable calls of 48, except Fable 5.2 with 46, the smallest number that is admitted;
- the token counts of those pilots. The mean output was 3 tokens for Haiku 5.5 and for both Sonnet 5.5 runs, 8 for Fable 5.2, 20 for Opus 5.5 and 46 for Opus 5.5 at medium effort. The two Sonnet 5.5 runs had the same mean, so allowing thinking at low effort had led to little or no thinking in the pilot;
- the size, times and cost of the Wave C batches collected so far: runs 1 to 5 complete, run 6 in progress, $19.17 in total, and about $24 projected for the whole wave.

No Wave C estimate had been computed, and no answer, label or other content of a Wave C response had been read. The results of the earlier waves that the Wave C document lists were known as described there.

**Why it was added.** Wave C costs less than its budget, and the credit that pays for it expires on 21 Dec 2026. The question was chosen because of the unused credit and the low token counts, and not because of any result.

**Order of the analysis.** No Wave C estimate is computed before the owner's decisions on the three benchmarks of Wave C2 are stored, which happens before the first Wave C2 pilot call. If Wave C2 is not started, the restriction ends when that is decided. The rules of Wave C on when an estimate may be computed apply to each wave separately. This paragraph is a rule for the owner that the runner does not check.

## 2. Runs

| Order | Run | Thinking | Effort | Output limit |
|---|---|---|---|---|
| 1 | `claude-haiku-5-5.default` | allowed (`adaptive`) | medium | 8,192 |
| 2 | `claude-sonnet-5-5.default` | allowed (`adaptive`) | high | 8,192 |
| 3 | `claude-fable-5-2.default` | allowed, cannot be switched off | high | 8,192 |

The settings are the documented defaults of the three models (https://platform.claude.com/docs/en/build-with-claude/effort and https://platform.claude.com/docs/en/build-with-claude/thinking/reference/configuration, read on 20 and 21 Dec 2026). They are sent explicitly, and the provider states that an effort level set to the default behaves like one that is left out. Opus 5.5 is not repeated, because run 6 of Wave C has its default effort.

All three runs are secondary runs in the sense of Wave C, so each needs one hour of submission time to start. The order follows price, lowest first. The owner approves or declines each pilot and each benchmark before the first pilot call.

**Output limit.** The limit is 8,192 tokens in the pilot and in the benchmark. The rule of Wave C that lowers the limit to 2,048 after a pilot with short responses is not used: at higher effort a pilot of 48 calls says less about the longest response, and a truncated response is scored UNCLEAR. Truncation at 8,192 tokens remains possible, and more likely at high effort; the number of truncated calls and the sensitivity value that drops UNCLEAR calls, both reported as in Wave C, show its extent. A run is admitted under the same rule as in Wave C, at least 46 usable calls of 48. Chunks hold 96 calls.

## 3. Interpretation

Each run may be described next to the Wave C runs of the same model, as separate estimates with their intervals and without a test of their difference. Several settings change together. Compared with run 1 of Wave C, the Haiku 5.5 run changes the thinking mode, the effort and the output limit. Compared with runs 5 and 4 of Wave C, the Sonnet 5.5 and Fable 5.2 runs change the effort and the output limit; compared with run 2, the Sonnet 5.5 run changes the thinking mode as well. A difference is therefore not attributed to thinking alone. A default does not guarantee that a model thinks; the share of calls with a thinking block is reported.

The provider's effort levels are set for each model separately, so the default runs do not put the judges at an equal amount of reasoning, and the judges are not ranked or averaged. The comparison and recency rules of section 4 of the Wave C document apply, and its recency sentence is replaced by: "Recency is not addressed by Wave B, Wave R, Wave C or Wave C2; the Wave R, Wave C and Wave C2 judges do not count toward decision D7, alone or together with the Wave B judges."

The fixed sentences are those of Wave C with the opening "Exploratory (Wave C2, <run>, effort <level>, thinking allowed, provider-default sampling)". Every run is reported whatever its result, including a run that is not admitted, not started or not finished. The answer rows, the batch ledger, the stored decisions, the output of the analysis and the reproduction cost are published with the results.

## 4. Budget and window

**Cap.** Wave C2 has its own ledger and its own cap of $70 per credit window, fixed in `src/wavec2.py`. The two runners do not read each other's ledgers. Wave C2 is therefore started only after Wave C is finished, and only if the cost of Wave C is at most $27, so that both together stay below the grant of $100. Wave C is finished when its runner has ended in the state `finished`: no batch is in flight, and every approved run is complete, not admitted, or held after a rejected request. The external script that starts the run checks both conditions; the runner does not. The same two conditions apply to any later window, with the cost of Wave C in that window; there they are a rule for the owner.

**Window.** The dates are those of window 1 of Wave C: from 20 Dec 2026 at 22:00 ET to 21 Dec 2026 at 16:59 ET, with the last submission at 13:59 ET. The stop instant is also the same, 4 Jan 2027 at 18:00 ET. An approved run that does not fit in window 1 is continued or started in the next window. Only the later declines of section 9 of the Wave C document, for reasons of account or cost, change this.

**Expected cost.** At the input counts of the Wave C pilots, the three benchmarks cost about $25, $48 or $85 if every judge writes 200, 500 or 1,000 output tokens per call on average. Their actual output at these settings is not known. The start rule compares the projection from the pilot, plus 25%, with what is left of the cap. If Sonnet 5.5 and Fable 5.2 write equally much, the Fable 5.2 run starts in window 1 only up to about 600 tokens per call. Above that it is held for the next window, and reported as not run if it has not started by the stop instant.

**Time.** `docs/wave_c2/simulate_window.py` runs the scheduler offline. With 5 minutes per batch and 500 output tokens per call (300 for Haiku 5.5), a start at 03:30 ET ends at 05:08 ET and a start at 08:30 ET ends at 10:08 ET, both for $51.23. The Wave C batches collected so far took between 1 and 3 minutes each. With 30 minutes per batch and a start at 08:30 ET, Fable 5.2 is not finished when the submissions end.

## 5. Two waves in one workspace

The batches of both waves appear in the same list of the provider. The runner takes over a batch only if its request identifiers are exactly those of its own open submission. The identifiers are derived from the run name and the call key, no run name occurs in both waves, and a test confirms that no identifier is shared. A batch of the other wave can therefore not be adopted. At most it delays the runner: while a batch of the same size is still in progress, a runner that has lost the reply to a submission waits for it. This also holds if Wave C is resumed later. The behaviour is tested offline with one simulated server, in both orders (`tests/test_wavec2.py`).

## Amendments

None. Changes from draft C2-1, before the tag and in the text only: the analysis command, the source of the thinking defaults, the reporting of truncation, the comparison with run 2 of Wave C, the wording of the recency sentence, what counts as finished, and the continuation in a later window are stated in full, and the basis of the owner's approval is given.
