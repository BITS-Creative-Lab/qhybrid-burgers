# Report: Review of PR #148 (Addendum 2 noise-mitigation code) — arjun-laptop

Task: #157. Independent read-only code review of PR #148, branch
`task/147-vaibhav-laptop`, against `experiment/PREREGISTRATION_ADDENDUM_2.md` on
`main`.

- Worker: `arjun-laptop`
- Branch worked on: `task/157-arjun-laptop` (based on `main` at `cbb3b5e`)
- PR branch reviewed: `origin/task/147-vaibhav-laptop` at `4a7b4b3`
- Environment: Windows, Python 3.12.10, torch 2.11.0+cu128 (tests only; no arm run)
- Scope: read-only review and `python -m unittest` on a detached temporary worktree.
  No arm was run, no real data experiment was run, nothing was written under
  `results/exp/` or `results/mitigation/`, and no result or hypothesis claim is made.
- New file: `results/REPORT_review_pr148_arjun-laptop.md` only.

## Commands run

1. `git fetch origin task/147-vaibhav-laptop`
2. `git log --oneline origin/main..origin/task/147-vaibhav-laptop` and
   `git diff --stat origin/main...origin/task/147-vaibhav-laptop`
3. `git show origin/task/147-vaibhav-laptop:<path>` (with line numbers) for:
   `experiment/noise_mitigation.py`, `experiment/mitigation_run.py`,
   `experiment/mitigation_analyze.py`, `tests/test_noise_mitigation.py`,
   `results/REPORT_mitigation_code_vaibhav-laptop.md`,
   `results/smoke/*.json`, and `journal/2026-12-30_vaibhav-laptop_issue147.md`.
4. Read on `main`: `experiment/PREREGISTRATION_ADDENDUM_2.md`,
   `experiment/noise_channels.py`, `experiment/models.py`, `experiment/train.py`,
   `experiment/analyze.py`, `experiment/headroom.py`, `experiment/noise_eval.py`,
   `experiment/data.py`, `docs/NOISE_TEST_PLAN.md`,
   `experiment/PREREGISTRATION_ADDENDUM_1.md`, and
   `results/exp/real/analysis.json`.
5. Read-only consistency check on `results/exp/real/analysis.json`: all 10 seeds
   are present and each `best_classical` equals
   `min(lora_fm, fourier_fm, mlp_fm)` for that seed. No new statistics computed.
6. `git worktree add --detach .review_pr148 origin/task/147-vaibhav-laptop`
7. In `.review_pr148` (PR HEAD `4a7b4b3`):
   - `python -m unittest discover tests` -> **Ran 206 tests in 59.363s, OK (skipped=2)**
   - `python -m unittest tests.test_noise_mitigation -v` -> **Ran 11 tests in 0.961s, OK**
8. `git worktree remove .review_pr148` (temporary worktree removed afterwards).

No arm (A0/A1a/A1b/A2/A3) was executed. Only unit tests were run.

## Requirement table (Addendum 2)

Line numbers are in the PR branch (`origin/task/147-vaibhav-laptop`).

| # | Requirement in Addendum 2 | Status | Implementation / evidence |
|---|---|---|---|
| 1 | Noise model: stochastic-Pauli approximation after each gate layer (X/Y/Z with p/3 each, identity otherwise) and `p_eval` values `{0, 1e-3, 3e-3, 1e-2, 5e-2}` | **matches** | `experiment/noise_mitigation.py:66` defines `P_EVAL`; `experiment/noise_mitigation.py:184-240` (`StochasticPauliSimulator.run`) applies `stochastic_depolarizing` after each rotation/CNOT layer at line 236; `p = 0` delegates unchanged at lines 208-209. Uses the existing primitive from `experiment/noise_channels.py:118-170`. Same placement as existing noise tests in `experiment/noise_eval.py:219-251`. |
| 2 | `R = 5` independent noise draws with fixed noise seeds derived from `(seed, p_eval, draw index)`, same R and seeds for every arm | **matches** | `R_DRAWS = 5` (`noise_mitigation.py:67`); deterministic hash `derive_noise_seed(seed, p, index)` (`noise_mitigation.py:125-129`); `evaluate_mean_r` loops draws and derives `derive_noise_seed(seed, p_eval, draw)` (`noise_mitigation.py:302-316`); called with the same `seed` for every arm in `mitigation_run.py:186-189`, `197-206`, `307-313`. A3 validation factors use the same seed derivation (`noise_mitigation.py:452-463`). |
| 3 | Arms A0, A1a, A1b, A2, A3 | **matches** | `ARMS` tuple (`noise_mitigation.py:65`); arm handling in `mitigation_run.py:254` (`p_train` mapping A0=0, A1a=1e-3, A1b=1e-2, A2=0), A2 builder `noise_mitigation.py:345-382,516-520`, A3 branch `mitigation_run.py:270-344` and `RescalingSimulator` / `least_squares_rescaling` (`noise_mitigation.py:243-264,390-403,421-468`). A0 is retrained by this driver under the same protocol (not loaded from `results/exp/real/checkpoints`); the addendum wording "existing `quantum_fm`" could be read as reusing those checkpoints, but the code treats A0 as the noise-free arm checkpointed under `results/mitigation/`. Minor A2 record gap is listed separately in row 13. |
| 4 | Learning-rate grid `{1e-4, 3e-4, 1e-3, 3e-3}` selected per seed on TARGET validation shock-region relative L2 (under `p_train` for A1a/A1b) | **matches** | `LR_GRID`/`LEARNING_LRS` (`noise_mitigation.py:68`, `mitigation_run.py:84`); `_sweep_lr_arm` trains each LR and evaluates `data["val"]` (`mitigation_run.py:168-194`), selecting `min` by `val_score` at line 193; `load_target_data` uses `load_all("target", ...)` (`noise_mitigation.py:476-484`); A1a/A1b validation uses `p_eval=p_train` (`mitigation_run.py:186-189`). |
| 5 | Equal budget / shared protocol: 300-parameter budget (A2 within 5%), same data/splits, seeds 0..9, 500 steps, batch 16, Adam with no weight decay, same LR grid | **matches** | Budget default 300 (`noise_mitigation.py:71`, `mitigation_run.py:426`); `DEFAULT_STEPS = 500`, `DEFAULT_BATCH_SIZE = 16` (`noise_mitigation.py:69-70`, `mitigation_run.py:423,455`); `torch.optim.Adam(params, lr=lr, weight_decay=0.0)` (`mitigation_run.py:143`); every LR candidate is trained with the same `order` and `steps` (`mitigation_run.py:173-185`); A2 = 2 qubits / 12 layers / 294 parameters (2.0% from 300) per `a2_config` (`noise_mitigation.py:345-382`) and test `tests/test_noise_mitigation.py:211-227`. `mitigation_analyze.py` defaults to seeds 0..9 (`mitigation_analyze.py:259`). |
| 6 | Test split used once per arm, seed and `p_eval`, never for tuning | **matches** | LR selection uses only `data["val"]` (`mitigation_run.py:168-194`); A3 factors use `data["val"]` (`mitigation_run.py:299-302`); test profile is evaluated once after selection/training via `_evaluate_test_profile` (`mitigation_run.py:197-206,346-356`) and for A3 once per `p_eval` (`mitigation_run.py:307-313`). No test data is read in `_sweep_lr_arm` or `a3_rescaling_factors`. |
| 7 | `Degradation`, `Gain`, `Margin` definitions and signs | **matches** | `mitigation_analyze.py:129-157`: `Degradation = E(1e-2) - E(0)` (lines 133-135 and 142-144), `Gain = Degradation(arm) - Degradation(A0)` (line 145, A0 degradation from the same seed at lines 129-135), `Margin = E(arm, 1e-2) - best_classical(seed)` (line 146). E values are the mean-over-R records field `e` via `_e` (`mitigation_analyze.py:91-96`). |
| 8 | Paired bootstrap, 10,000 resamples over seeds, RNG seed 2026 | **matches** | `N_RESAMPLES = 10_000`, `RNG_SEED = 2026` (`mitigation_analyze.py:39-40`); per-seed values are built first and passed to the pinned `experiment.analyze.bootstrap_ci` (`mitigation_analyze.py:36,161-172`); bootstrap function resamples per-seed values with `np.random.default_rng(rng_seed)` (`experiment/analyze.py:137-150`). Pairing is by seed: Gain subtracts A0 at the same seed and Margin subtracts `best_classical` at the same seed; the same RNG seed gives the same resample index matrix across arms/quantities. |
| 9 | 95% percentile CI | **matches** | `CI_LEVEL = 0.95` (`mitigation_analyze.py:41`); `bootstrap_ci` in `experiment/analyze.py:137-150` uses `CI_LEVEL = 0.95` (`experiment/analyze.py:39`) and `np.percentile` at 2.5/97.5 percent. Note: `mitigation_analyze.py`'s local `CI_LEVEL` is recorded in output metadata but the actual call relies on `experiment.analyze.CI_LEVEL`; both are 0.95. |
| 10 | Classical best-of-three read from `results/exp/real/analysis.json`, nothing hand-computed | **matches** | `DEFAULT_ANALYSIS = os.path.join(REPO_ROOT, "results", "exp", "real", "analysis.json")` (`mitigation_analyze.py:44`); `load_best_classical` reads `analysis["per_seed"][*]["best_classical"]` with missing-seed error (`mitigation_analyze.py:74-88`); no hand arithmetic for classical values in the analyze script. Verified on the current `analysis.json` that `best_classical` is the minimum of `lora_fm`, `fourier_fm`, `mlp_fm` for all seeds 0..9. |
| 11 | Secondary quantities reported for all `p_eval`: same three quantities at each `p_eval`, `E(arm, seed, 0)`, and parameter count per arm | **deviates** | `mitigation_analyze.py` computes/reports Degradation, Gain, Margin only at `p_eval = 1e-2` (`mitigation_analyze.py:137-186`); per-seed output has only `E0` and `E_1e-2` (lines 147-153), not the other `p_eval` values, and the summary does not include parameter counts even though raw records contain the full `e` profile and `params_trainable`. Raw records do contain all `p_eval` values (`mitigation_run.py:197-206,336,380`); the analyzer omits them. |
| 12 | A2 economics/record: worker reads primary layer count and records it | **deviates (minor)** | `a2_config` reads primary layers via `primary_config` (`noise_mitigation.py:324-382`) and `mitigation_run.py` stores A2's `actual_layers = 12` in the run record (`mitigation_run.py:350-351,372-373`), but the per-run JSON record does not contain the primary layer count (13), the A2-vs-primary relation, `within_5pct`, or the A2 reason; `build_arm_adapter` discards the `a2_config` report (`noise_mitigation.py:516-520`). The primary layers appear in the PR's Markdown report, not in the JSON record. The addendum says the worker reads the primary layer count and records it. |
| 13 | A2 one-layer fallback: "if primary already has one layer, A2 instead removes one qubit" | **deviates (edge case only)** | `noise_mitigation.py:360-363` uses `a2_n_qubits = max(2, n_qubits - 1)`; when `n_qubits == 2` (the minimum allowed by `StatevectorSimulator`) it silently keeps 2 qubits but still returns `reason = "primary has one layer; removed one qubit"`. The new test encodes this unchanged count and label (`tests/test_noise_mitigation.py:203-209`). Not triggered by the real primary configuration (2 qubits, 13 layers), so no effect on the actual A2 arm. |
| 14 | Working rule "new code goes in new files only" | **matches** | `git diff --name-status origin/main...origin/task/147-vaibhav-laptop` lists only new files (`experiment/noise_mitigation.py`, `experiment/mitigation_run.py`, `experiment/mitigation_analyze.py`, `tests/test_noise_mitigation.py`, plus journal/report/smoke records from #147); no existing file is modified. |
| 15 | Base checkpoint checksum verified before/after every run; every record states which hash verification used; record fields (git SHA, config, seeds, versions, hardware, wall time) | **matches (minor note)** | `BASE_CHECKPOINT_SHA256` pinned at `noise_mitigation.py:72-74`; `verify_base_checksum` raises on mismatch (`noise_mitigation.py:571-578`); before/after checks at `mitigation_run.py:234-235,314-320,357-363`; record template has `git_sha`, `config`, `seed`, torch/CUDA/Python, hardware, device (`mitigation_run.py:239-268`), wall time and checksum fields added in records (`mitigation_run.py:321-338,364-383`). Record stores `base_checksum_before`/`after` (both must equal pinned) but does not have a separate explicit `pinned_base_sha256` field; the effective hash used is visible as the recorded before/after value. |
| 16 | Execution discipline: each arm's seeds 0..9 on one machine; no change of metric/seeds/arms/noise grid after first arm run; no claim about results | **cannot tell** | This is a run-time/process requirement not enforced by code. Constants are fixed in code (`ARMS`, `P_EVAL`, `R_DRAWS`, `LR_GRID`, `DEFAULT_STEPS`, `DEFAULT_BATCH_SIZE`), and the analyze CLI defaults to seeds 0..9 (`mitigation_analyze.py:259`), but nothing in the code prevents running seeds on different machines or editing constants between runs. No real arms have been run in the reviewed PR (`results/smoke/` only), so the execution history cannot be checked here. |

## Step 3 specific checks on `mitigation_analyze.py`

1. **Pairing is by seed — matches.**
   `degradation_a0` is keyed by seed from that seed's A0 record
   (`mitigation_analyze.py:129-135`); the main loop iterates seeds once and builds
   `Degradation`, `Gain`, and `Margin` for each arm at the same seed
   (`mitigation_analyze.py:137-157`). Bootstrap input vectors are appended in seed
   order (`mitigation_analyze.py:154-156`) and resampled as per-seed values by
   `experiment.analyze.bootstrap_ci`, using the same `RNG_SEED = 2026` for each
   arm/quantity, so the bootstrap index matrix is shared across arms.
2. **Classical best-of-three comes from `analysis.json` and nothing is hand-computed — matches.**
   `load_best_classical` (`mitigation_analyze.py:74-88`) reads
   `best_classical` from each `per_seed` entry of the analysis JSON and raises if a
   requested seed is missing. The default path is
   `results/exp/real/analysis.json` (`mitigation_analyze.py:44,254-257`).
   No `min(...)` or hand-entered classical number appears in
   `mitigation_analyze.py` or in the report's calculation path.
3. **Margin sign — matches.**
   `m = e1 - bc` at `mitigation_analyze.py:146`, where `e1 = E(arm, seed, 1e-2)`
   and `bc = best_classical(seed)`. Negative means the arm's noisy error is lower
   than the noiseless best classical adapter, exactly as the addendum defines
   (`PREREGISTRATION_ADDENDUM_2.md:37`).
4. **Every arm is reported — matches.**
   `ARMS = ("A0", "A1a", "A1b", "A2", "A3")` (`noise_mitigation.py:65`); the
   analyzer fails fast if any arm/seed record is missing
   (`mitigation_analyze.py:110-121`), loops over all `ARMS` per seed
   (`mitigation_analyze.py:140-157`), writes all arms into `summary`
   (`mitigation_analyze.py:159-186`), and the table iterates `result["arms"]`
   (`mitigation_analyze.py:231-242`). No arm is dropped or filtered by outcome.

## Findings ordered by severity

### F1 (Medium) — Analyzer does not report the addendum's secondary quantities
`experiment/mitigation_analyze.py:137-186,188-207` computes only
`Degradation`, `Gain`, and `Margin` at `p_eval = 1e-2`, and only `E0`/`E_1e-2` per
seed. Addendum 2 (`experiment/PREREGISTRATION_ADDENDUM_2.md:39`) requires the same
three quantities at every `p_eval`, `E(arm, seed, 0)`, and parameter count per arm
to be reported. The raw driver records do store the full `e` profile at all
`p_eval` (`experiment/mitigation_run.py:197-206,336,380`), so this is an analysis
output gap rather than missing data. Recommendation: extend the analyzer/table to
compute and write all `p_eval` summaries and include `params_trainable` per arm
(or explicitly state if a separate report script is intended to do this).

### F2 (Medium) — New tests do not exercise `mitigation_analyze.py` or real record-writing paths
`tests/test_noise_mitigation.py:50,260-268` tests only
`experiment.analyze.bootstrap_ci`, not `experiment/mitigation_analyze.py`
(the analyzer is never imported in the test file). Consequently none of the
addendum's core analysis requirements (pairing by seed, reading
`results/exp/real/analysis.json`, Degradation/Gain/Margin formulas and sign,
all-arm reporting, 10,000/2026/95% settings in `mitigation_analyze.py`) is covered
by a test. Also:
- `test_records_are_never_overwritten` (`tests/test_noise_mitigation.py:272-305`)
  tests a local copy `_write_record_tmp`, not the production
  `mitigation_run._write_record` (`experiment/mitigation_run.py:397-408`).
- `test_run_arm_seed_resumes_and_does_not_overwrite`
  (`tests/test_noise_mitigation.py:312-335`) returns immediately from the
  pre-existing-record shortcut (`mitigation_run.py:219-223`) and never exercises
  path resolution, config validation, training, checkpointing, or record creation.
- `test_p0_equals_noiseless_metric`
  (`tests/test_noise_mitigation.py:109-119`) calls `evaluate_shock_l2` twice with
  the same `p_eval=0.0` arguments and compares the two results to each other; it
  does not compare against an unwrapped noiseless evaluation.
Recommendation: add CPU tests with synthetic records and a temporary analysis
JSON covering the analyzer's arithmetic/CI/table and a test of the real
`_write_record`/`run_arm_seed` write path.

### F3 (Low-Medium) — A2 per-run record omits the primary layer count
`experiment/noise_mitigation.py:345-382` computes `primary_layers`,
`primary_n_qubits`, `primary_params_trainable`, `within_5pct`, and the A2
reason, but `build_arm_adapter` (`noise_mitigation.py:516-520`) only returns the
A2 adapter, discarding that report. `mitigation_run.py:350-351,372-373` records
only A2's `actual_layers` (12) and `actual_n_qubits` (2), not the primary layer
count (13) required to be recorded by addendum line 28. The PR's Markdown report
mentions 13/12/294, but the per-`(arm, seed)` JSON record cannot independently show
the primary value or the 5% check.

### F4 (Low) — A2 one-layer fallback does not remove a qubit at the minimum width and reports otherwise
In `experiment/noise_mitigation.py:360-363`, if the primary has one layer and two
qubits, `a2_n_qubits = max(2, n_qubits - 1)` stays 2 while `reason` says
`"primary has one layer; removed one qubit"`. The new test asserts the unchanged
count and that reason (`tests/test_noise_mitigation.py:203-209`). This branch is
not reached by the real primary (2 qubits, 13 layers), so it does not affect the
actual A2 arm, but the stated fallback is not implemented for the two-qubit
one-layer case.

### F5 (Low) — A3 validation-factor noise generator is reset per validation batch
`a3_rescaling_factors` calls `_z_for_adapter` separately for each validation
feature batch (`experiment/noise_mitigation.py:457-461`), and each call enters
`wrapped_sim` (`noise_mitigation.py:415,267-288`), which creates a fresh
`StochasticPauliSimulator` and fresh generator seeded from the same `noise_seed`
for every batch. Thus if the validation split spans multiple `eval_batch` chunks,
each chunk starts the same RNG stream rather than continuing one draw stream across
batches. With the default validation size (32) and `eval_batch=64` there is one
batch, so this does not affect the default smoke path, but it is a latent
correlation if split/batch sizes change. The code also fits the factor to the mean
noisy Z over the `R` draws (`noise_mitigation.py:452-463`); averaging is a
reasonable reading of the addendum, but the addendum does not state whether the
factor is fit to the mean or per draw.

### F6 (Low) — Analyzer overwrites its output file and hard-codes `r_draws` in metadata
`mitigation_analyze.py:209-214` opens the output path with `"w"`, overwriting an
existing analysis JSON rather than refusing/creating a new filename (AGENTS rule 5
says never overwrite an earlier result file; add an output file). Also line 204
hard-codes `"r_draws": 5` in the output metadata instead of using/reading `R_DRAWS`
or record config, and the local `CI_LEVEL` is not passed to `bootstrap_ci`
(`mitigation_analyze.py:41,161-168`; the called function uses
`experiment.analyze.CI_LEVEL`). Current values happen to match (R=5, CI=0.95), so
this is a maintainability/metadata risk rather than a current numeric mismatch.

## Known issues not re-reported as new

Per task step 4, these are acknowledged from the task text and are **not** counted
as new findings here:
- (a) A3's missing-A0-checkpoint fallback trains A0 at LR `3e-4`
  (`experiment/mitigation_run.py:270-297`, `LEARNING_LRS[1]` at line 294); being
  fixed in #155.
- (b) The noisy path in `StochasticPauliSimulator.run`
  (`experiment/noise_mitigation.py:207-237`) copies the layer loop from
  `experiment/models.py:383-416`; a tiny-p test is being added in #155.

## Test counts

Run on the PR branch in a detached worktree at commit
`4a7b4b33c340b1fd44c30af274b4a5bd256038f6`:

- `python -m unittest discover tests`:
  **Ran 206 tests in 59.363s — OK (skipped=2)**; 0 failures, 0 errors.
- `python -m unittest tests.test_noise_mitigation -v`:
  **Ran 11 tests in 0.961s — OK**; all 11 new tests pass.

The full suite includes the 11 new tests in `tests/test_noise_mitigation.py`
(matches the PR report's 206 OK/skipped=2).

## Problems

- No arm, experiment, or GPU training was run, as required.
- The review found the deviations above; none prevented the test suite from
  passing, because the analyzer is untested (F2).
- The temporary detached worktree created for the test run was removed; no repo
  files other than this report were changed by this review.

## Not tested

- All real mitigation runs: no A0/A1a/A1b/A2/A3 arm at 500 steps, and no seeds
  0..9 on real data, were executed.
- No smoke or real run was repeated; only the checked-in `results/smoke/`
  records/report on the PR branch were read.
- `mitigation_analyze.py` was not executed against real (or fake) mitigation
  records beyond reading the checked-in 1-seed smoke output; its bootstrap output
  was not independently recomputed (statistics must only come from the pinned
  scripts, and the analyzer itself is untested per F2).
- No hypothesis, Degradation/Gain/Margin value, or go/no-go conclusion is
  evaluated or claimed.
- Execution-discipline items (single machine per arm's seeds 0..9, no changes to
  metric/seeds/arms/noise grid after the first arm) cannot be verified from the
  code or smoke artifacts.
