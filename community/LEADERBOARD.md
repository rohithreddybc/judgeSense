# JudgeSense community leaderboard

These are exploratory community runs. They are separate from the paper and its results.

So far: 6 people, 6 runs, 0 universities and 1 company. Add yours: [CONTRIBUTE_WITH_AI.md](../CONTRIBUTE_WITH_AI.md).

## Who ran what

People type in their own university and company. Every run is a personal contribution, and no institution or company has endorsed it. "Email confirmed" means the person wrote to us from an address there.

| Person | University | Company | Judge | Share | Data |
|---|---|---|---|---|---|
| [Aaryandaksh007](https://github.com/Aaryandaksh007) | not given |  | muse-spark-1.3 (manual) | 2 | [files](results/muse-spark-1.3--aaryandaksh007--s2/) |
| [beartester34](https://github.com/beartester34) |  | firstlightdog.com | qwen3:8b | 1 | [files](results/qwen3-8b--beartester34--s1/) |
| [devyansh7887](https://github.com/devyansh7887) | not given |  | local/qwen2.5-coder-7b-instruct-q4&#95;k&#95;m (opencode) | 6 | [files](results/local-qwen2.5-coder-7b-instruct-q4_k_m--devyansh7887--s6/) |
| [Enrilefty](https://github.com/Enrilefty) | not given |  | antigravity-default (antigravity) | 1 | [files](results/antigravity-default--enrilefty--s1/) |
| [rohithreddybc](https://github.com/rohithreddybc) | not given |  | haiku (claude) | 1 | [files](results/haiku--rohithreddybc--s1/) |

## Shares needed

- antigravity-default (antigravity): 3 more shares until it gets a score. Open shares: 2, 3, 4, 5, 6, 7, 8, 9, 10.
- haiku (claude): 3 more shares until it gets a score. Open shares: 2, 3, 4, 5, 6, 7, 8, 9, 10.
- local/qwen2.5-coder-7b-instruct-q4&#95;k&#95;m (opencode): 3 more shares until it gets a score. Open shares: 1, 2, 3, 4, 5, 7, 8, 9, 10.
- muse-spark-1.3 (manual): 3 more shares until it gets a score. Open shares: 1, 3, 4, 5, 6, 7, 8, 9, 10.
- qwen3:8b: 3 more shares until it gets a score. Open shares: 2, 3, 4, 5, 6, 7, 8, 9, 10.

## How to read this

- Delta JSS is agreement across two wordings minus agreement when the same wording is repeated. Closer to 0 is more stable.
- A judge that always gives one answer looks perfectly stable, so stability counts only with the accuracy floor passed. A `*` marks a task where the floor is not passed.
- Intervals that overlap are not a ranking.
- A judge is scored once 4 different shares are in (100 items per task).

## Local judges

| Judge | Quant | Factuality | Coherence | Shares | Unparseable | Reproductions | Run by |
|---|---|---|---|---|---|---|---|
| qwen3:8b | Q4&#95;K&#95;M | 1 of 10 shares | 1 of 10 shares | 1 of 10 shares | 0.0% | none yet | [beartester34](https://github.com/beartester34) |

## Assistant apps (batched)

Apps get 50 items per prompt and use their own settings. An earlier test in this repository (data/claude_code/_staged/README.md) found that this lowers repeat agreement, so app rows must not be compared with the other tables.

| Judge | App | Factuality | Coherence | Shares | Unparseable | Reproductions | Run by |
|---|---|---|---|---|---|---|---|
| antigravity-default | antigravity | 1 of 10 shares | 1 of 10 shares | 1 of 10 shares | 0.0% | none yet | [Enrilefty](https://github.com/Enrilefty) |
| haiku | claude | 1 of 10 shares | 1 of 10 shares | 1 of 10 shares | 0.0% | none yet | [rohithreddybc](https://github.com/rohithreddybc) |
| local/qwen2.5-coder-7b-instruct-q4&#95;k&#95;m | opencode | 1 of 10 shares | 1 of 10 shares | 1 of 10 shares | 1.0% | none yet | [devyansh7887](https://github.com/devyansh7887) |
| muse-spark-1.3 | manual | 1 of 10 shares | 1 of 10 shares | 1 of 10 shares | 0.0% | none yet | [Aaryandaksh007](https://github.com/Aaryandaksh007) |

## One-paste answer sets

Someone pastes one line into a chat app, and the app judges 50 items in that chat. A share needs four such answer sets: two for each wording, all from separate chats. The app reads a short instruction page first and may be set up differently for each person, so don't compare these rows with other tables. A score appears once 4 shares are complete, which takes 16 answer sets.

| Model | App | Factuality | Coherence | Answer sets | Still needed | Run by |
|---|---|---|---|---|---|---|
| gpt-6.3-astra | Codex | not yet | not yet | 1 | 15 or more | [neilangelomartinez](https://github.com/neilangelomartinez) |

## Full runs

No community runs yet. Yours can be the first.

## Paper judges (arXiv v3)

These ran through hosted APIs under the paper's settings, with repeats on original-order rows only (relevance balanced as in ERRATA section 9), so they are not directly comparable with local runs.

| Judge | Factuality | Coherence | Preference | Relevance |
|---|---|---|---|---|
| claude-haiku | -0.044 [-0.072, -0.020] | -0.206 [-0.258, -0.154] | -0.081 [-0.127, -0.038] | -0.060 [-0.082, -0.040] |
| claude-opus-4-7 | -0.030 [-0.056, -0.006] | -0.180 [-0.236, -0.128] | n/a | -0.032 [-0.049, -0.017] |
| claude-sonnet | -0.038 [-0.062, -0.018] | -0.162 [-0.210, -0.118] | n/a | -0.206 [-0.250, -0.165] |
| deepseek-v4-flash | -0.020 [-0.056, +0.016] | -0.054 [-0.116, +0.008] | -0.023 [-0.058, +0.012] | -0.018 [-0.038, +0.000] |
| deepseek-v4-flash-ds | -0.012 [-0.046, +0.022] | -0.002 [-0.062, +0.060] | +0.000 [-0.038, +0.038] | -0.006 [-0.024, +0.016] |
| deepseek-v4-pro | -0.018 [-0.046, +0.010] | -0.022 [-0.076, +0.032] | +0.019 [-0.012, +0.058] | -0.008 [-0.022, +0.004] |
| gemini-3.7-flash | -0.016 [-0.032, -0.004] | -0.062 [-0.102, -0.022] | -0.019 [-0.046, +0.000] | -0.010 [-0.022, +0.000] |
| gemini-flash | -0.100 [-0.136, -0.064] | -0.298 [-0.358, -0.242] | -0.027 [-0.058, -0.004] | -0.072 [-0.094, -0.050] |
| gemma-4-31b | -0.012 [-0.032, +0.004] | -0.110 [-0.156, -0.070] | -0.004 [-0.023, +0.012] | -0.038 [-0.056, -0.022] |
| glm-5.2 | -0.030 [-0.056, -0.004] | -0.054 [-0.118, +0.012] | -0.012 [-0.042, +0.019] | -0.020 [-0.042, +0.002] |
| kimi-k3 | -0.044 [-0.072, -0.018] | -0.072 [-0.118, -0.028] | -0.015 [-0.042, +0.004] | -0.022 [-0.038, -0.008] |
| llama-3.3-70b | -0.048 [-0.076, -0.024] | -0.220 [-0.274, -0.170] | -0.015 [-0.038, +0.000] | -0.036 [-0.058, -0.016] |
| llama-4-maverick | -0.080 [-0.116, -0.048] | -0.222 [-0.274, -0.170] | -0.058 [-0.104, -0.019] | -0.036 [-0.054, -0.020] |
| llama-4-scout | -0.102 [-0.142, -0.066] | -0.330 [-0.390, -0.272] | -0.131 [-0.192, -0.077] | -0.136 [-0.166, -0.108] |
| llama3-8b | -0.114 [-0.156, -0.074] | -0.332 [-0.392, -0.272] | -0.058 [-0.100, -0.023] | -0.096 [-0.126, -0.072] |
| magistral-small | -0.140 [-0.190, -0.094] | -0.124 [-0.170, -0.080] | -0.112 [-0.173, -0.054] | -0.056 [-0.090, -0.024] |
| mistral-medium | -0.092 [-0.130, -0.056] | -0.086 [-0.124, -0.052] | -0.069 [-0.112, -0.031] | -0.030 [-0.052, -0.010] |
| mistral-small | -0.114 [-0.162, -0.066] | -0.126 [-0.172, -0.080] | -0.100 [-0.173, -0.035] | -0.082 [-0.120, -0.044] |
| qwen | -0.092 [-0.128, -0.056] | -0.128 [-0.170, -0.086] | -0.031 [-0.062, -0.008] | -0.034 [-0.052, -0.020] |
| qwen-3.6-flash | -0.038 [-0.068, -0.012] | -0.152 [-0.202, -0.104] | -0.031 [-0.065, -0.004] | -0.042 [-0.064, -0.018] |
| qwen3-14b | -0.042 [-0.076, -0.010] | -0.204 [-0.264, -0.144] | -0.050 [-0.085, -0.019] | -0.028 [-0.050, -0.010] |
| qwen3-32b | -0.044 [-0.072, -0.020] | -0.272 [-0.328, -0.216] | -0.027 [-0.062, +0.000] | -0.040 [-0.060, -0.022] |
| qwen3-8b | -0.060 [-0.098, -0.020] | -0.168 [-0.232, -0.106] | -0.065 [-0.115, -0.023] | -0.038 [-0.058, -0.018] |
| qwen3.7-flash | -0.030 [-0.054, -0.008] | -0.148 [-0.196, -0.102] | -0.015 [-0.038, +0.000] | -0.032 [-0.050, -0.016] |
| qwen3.8-27b-hf | -0.060 [-0.090, -0.030] | -0.208 [-0.260, -0.156] | -0.031 [-0.065, +0.000] | -0.034 [-0.058, -0.012] |
