# Wave B tag log

Every creation or deletion of a Wave B pre-registration tag in this repository, in order. Times are US Eastern.

| Date and time | Action | Tag | Object | Commit it pointed to | Reason |
|---|---|---|---|---|---|
| 2026-12-17 19:46 | created and pushed | `waveB-prereg-K` | d14ef61 | 25329b9 | Created in error. Under section 2 of `docs/WAVE_B_PREREGISTRATION.md`, this tag comes after the Tier K dry run, on the commit that records the Tier K roster decisions. No such run had taken place. |
| 2026-12-17 ~20:00 | created and pushed | `waveB-prereg` | 9ec7326 | 1be4c2a | The pre-registration freeze, revision R8 (`docs/wave_b/hashes.json` sha256 218aaf39b2ddfed7ed6e469cb0e5fc1976c904611fcb76b2dfd9a64ffbec17e6). |
| 2026-12-17 21:38 | deleted (remote and local) | `waveB-prereg-K` | d14ef61 | 25329b9 | Removes the tag created in error, with the owner's approval. No Wave B benchmark call was issued while it existed: no judge was admitted, and `tier_k_gpu_hours` was unset, so the runner refused every Tier K benchmark call. `waveB-prereg-K` will be created once, after the Tier K dry run, under the rules of section 2. |

## Amendment A1, 17 Dec 2026, 23:58 ET

The Tier L DRY run required before `waveB-prereg` (pre-registration section 7) was not run, so no Tier L judge could be admitted under the frozen rules. Amendment A1 (pre-registration, after the rules for `waveB-prereg-K`) lets `waveB-prereg-K` also record Tier L admission, digest, status and gemma4-e4b's `ts_testable`, by the same pinned functions, from a Tier L DRY run on the `waveB-prereg` code. It was written before any DRY call on the R8 code and before any benchmark call. No code, budget, item set, hypothesis, estimator, threshold or rule changes.
