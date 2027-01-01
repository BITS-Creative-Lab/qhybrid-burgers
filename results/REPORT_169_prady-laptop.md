# Report — Task #169 (prady-laptop)

## Specs / task
Task #169: Fix Addendum 2 A3 checkpoint bug and review findings F1-F3, F6 (replaces #155/#156).
Base: PR #148 head at 4a7b4b3. Branch: task/169-prady-laptop (worked on that branch only; no push to main).

Required items addressed:
1. A3 never trains a fallback A0; missing selected A0 checkpoint -> clear error. Test added that fails on old behaviour.
2. F1: analyzer reports metrics at every preregistered p, not only p=1e-2.
3. F2: tests call the real analyzer / real function under test; no copied logic, no comparing a function with itself.
4. F3: the A2 record includes the primary layer count (13).
5. F6: analyzer does not overwrite existing output; number of draws read from the record/parameter, not hardcoded to 5.

Not in scope: F4, F5 (low); any real run; any change to setup, metrics, seeds, splits or the preregistered rule.

## Changes (3 files)
- experiment/mitigation_run.py
  - A3 branch: removed the fallback training that trained A0 at fixed LR 3e-4 (LEARNING_LRS[1]) when the A0 checkpoint was absent. Now raises FileNotFoundError with a clear message ("A3 never trains a fallback A0").
  - F3: A2 record now also records primary_n_qubits and primary_layers (13) via a2_config.
- experiment/mitigation_analyze.py
  - F1: Degradation/Gain/Margin (and E) now computed and reported for every preregistered p_eval in P_EVAL ({0, 1e-3, 3e-3, 1e-2, 5e-2}), not only p=1e-2. per_seed and summary are keyed per p_eval tag; _format_table lists all p_eval columns.
  - F6: output file is never overwritten (skip with "[skip] ... already exists; not overwriting"); r_draws is read from the records' config (falls back to R_DRAWS), no longer hardcoded to 5.
- tests/test_noise_mitigation.py
  - F2: test_records_are_never_overwritten now calls the real experiment.mitigation_run._write_record instead of a local copied helper; the copied _write_record_tmp helper was removed.
  - Item 1: new A3FallbackTests.test_a3_fails_when_a0_checkpoint_missing asserts run_arm_seed("A3", ...) raises FileNotFoundError containing "never trains a fallback A0" when no A0 checkpoint exists (fails on the old fallback-training behaviour).
  - F1/F6: new MitigationAnalyzeTests.test_analyzer_reports_every_p_eval_reads_r_draws_no_overwrite calls the real experiment.mitigation_analyze.analyze on synthetic records and asserts r_draws is read from records (7, not hardcoded 5), every p_eval is reported, and output is not overwritten.

## Machine / versions
- Worker: prady-laptop (Windows)
- Python: 3.12.12
- torch: 2.6.0+cu124 (CUDA available, 1 GPU)
- numpy: 2.4.6

## Commands run
- `python -m unittest discover tests` (full suite)
- `python -m unittest discover -s tests -p "test_noise_mitigation.py" -v` (noise-mitigation tests)

## Results
- Full suite: Ran 208 tests, passed 205, failures=1, skipped=2.
- The single failure is `tests.test_noise_mitigation.NoiseMitigationTests.test_training_noise_changes_gradients_base_frozen` (AssertionError: noise in training should change gradients). This is the pre-existing Prady cross-machine failure (1 of 206 at 4a7b4b3); it is unchanged and was not fixed here, per task instructions.
- All other tests pass, including the new A3 fallback test, the rewritten no-overwrite test, the F1/F6 analyzer test, and the existing F3 test (primary_layers == 13).

## Problems
- None introduced. The one test failure is pre-existing and out of scope for this task.

## Not tested
- Any real arm run / real training on real data (out of scope).
- The A2 record's primary_layers at run time (only reachable via a real A2 run; covered at config level by test_a2_real_primary_configuration).
- F4, F5 (out of scope, low).
- Changes to setup, metrics, seeds, splits or the preregistered rule (out of scope).
