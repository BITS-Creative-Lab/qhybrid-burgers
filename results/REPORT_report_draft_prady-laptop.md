# REPORT_report_draft_prady-laptop

Task #123: Draft methods and results sections for the project report (worker: prady-laptop).
Branch: task/123-prady-laptop.

## Commands run

1. `git pull origin main` — already up to date (HEAD = 4739fc8f3961d9e9f63c79114580ff6793e7fd58).
2. `python -m unittest discover tests` — Ran 195 tests, OK (skipped=2), 0 failures, 0 errors.
   (2 skips are the pre-existing Linux-only RLIMIT_AS hard-limit tests in tests/test_harness.py;
    this worker is on Windows.)
   Wall time: 138.023s.

## Test counts

| Metric | Count |
|--------|-------|
| Ran | 195 |
| Failed | 0 |
| Errors | 0 |
| Skipped | 2 |

## Files read

- AGENTS.md
- TASK.md
- docs/proposal.md
- docs/schedule.md
- experiment/PREREGISTRATION.md
- experiment/PREREGISTRATION_ADDENDUM_1.md
- docs/NOISE_TEST_PLAN.md
- results/exp/real/analysis.json
- results/REPORT_testsuite_torch_prady-laptop.md
- results/REPORT_smoke_read_vaibhav-laptop.md
- results/REPORT_smoke_env_prady-laptop.md
- results/REPORT_repro_seed0_vaibhav-laptop.md
- results/REPORT_redesign_1.md
- results/REPORT_real_run_seeds5-9_vaibhav-laptop.md
- results/REPORT_real_run_seeds0-4_prady-laptop.md
- results/REPORT_real_run_driver_prady-laptop.md
- results/REPORT_quantum_fm_resource_vaibhav-laptop.md
- results/REPORT_quantum_fm_clean_vaibhav-laptop.md
- results/REPORT_quantum_fm_clean_rerun_vaibhav-laptop.md
- results/REPORT_quantum_fm_clean2_vaibhav-laptop.md
- results/REPORT_pilot_1.md
- results/REPORT_noise_run_vaibhav-laptop.md
- results/REPORT_noise_run_prady-laptop.md
- results/REPORT_noise_run_arjun-laptop.md
- results/REPORT_noise_plan_prady-laptop.md
- results/REPORT_noise_eval_arjun-laptop.md
- results/REPORT_noise_channels_prady-laptop.md
- results/REPORT_noise_channels_fix_prady-laptop.md
- results/REPORT_headroom_1.md
- results/REPORT_hardware_spec_draft_adhyahan-laptop.md
- results/REPORT_gpu_sweep_vaibhav-laptop.md
- results/REPORT_gpu_sweep_prady-laptop.md
- results/REPORT_exp_scaffold_1.md
- results/REPORT_checkpoints_prady-laptop.md
- results/REPORT_analyze_vaibhav-laptop.md
- results/REPORT_analysis_seeds0-9_prady-laptop.md
- results/REPORT_analysis_check_vaibhav-laptop.md

## Files created (new files only; no existing file edited)

- docs/REPORT_DRAFT.md — methods and results draft.
- results/REPORT_report_draft_prady-laptop.md — this report.

No existing file, experiment/PREREGISTRATION*.md, burgers/, agent/, or .github/ was edited.
No secrets written; no environment variables printed. No training or GPU use performed by
this task (writing only).

## Problems

- None blocking. All source files were readable; git pull was a no-op (already up to date);
  the test suite is green (195 run, 0 failed, 2 skipped).
- Per TASK.md rule 9 no machine-exhausting work was run; no training, no GPU use, no new
  statistics (all numbers copied from analysis.json, not recomputed).
- No go/no-go conclusion is made in either deliverable (that needs guide sign-off).

## Not tested

- No experiment or training script was executed; no GPU compute performed.
- No independent statistics computed (all numbers copied verbatim from results/exp/real/
  analysis.json per TASK.md step 3(b)).
- The go/no-go decision was deliberately not made (guide sign-off required).
- Nothing under agent/ or .github/ was touched or reviewed (blocked by AGENTS.md rule 12).
- Nothing under burgers/ or experiment/PREREGISTRATION*.md was edited.
- Lint/typecheck: no repo lint/typecheck command was identified for this writing-only task;
  the relevant verification is the test suite (195 tests, OK skipped=2), which passed.
