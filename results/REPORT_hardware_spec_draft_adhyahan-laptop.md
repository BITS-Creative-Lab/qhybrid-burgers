# Report: Task #105 hardware-spec draft (adhyahan-laptop)

## Commands run

1. `git pull origin main` — Already up to date. (main already merged into branch `task/105-adhyayan-laptop`; no `## UPDATE` notes appended to TASK.md.)
2. `python -m unittest discover tests` — **Ran 186 tests, OK (skipped=2)** — 0 failures. (ResourceWarning messages about unclosed files are printed by the tests themselves; harmless, tests pass.)

## git SHA

7034d13d69b7beb45328296954bed272eeef1c86

## Files read

Docs:
- `docs/proposal.md`
- `docs/schedule.md` (weeks 12-15 = noise tests, error-budget and hardware specification)
- `docs/hardware.md` (workstation plan, AED listings)
- `docs/NOISE_TEST_PLAN.md`

Preregistration:
- `experiment/PREREGISTRATION.md`
- `experiment/PREREGISTRATION_ADDENDUM_1.md`

Results:
- `results/exp/real/analysis.json`
- `results/REPORT_analysis_seeds0-9_prady-laptop.md`
- `results/REPORT_gpu_sweep_prady-laptop.md`
- `results/REPORT_gpu_sweep_vaibhav-laptop.md`
- `results/REPORT_quantum_fm_resource_vaibhav-laptop.md`
- `results/REPORT_noise_plan_prady-laptop.md`
- `results/REPORT_noise_channels_fix_prady-laptop.md`

JSON files under `results/exp/` cited by the above:
- `results/exp/quantum_resource_sweep_prady-laptop.json`
- `results/exp/quantum_resource_sweep.json`
- `results/exp/quantum_resource_sweep_vaibhav-laptop.json`
- `results/exp/quantum_fm_resource_vaibhav-laptop.json`
- `results/exp/quantum_resource_extra_prady-laptop.json` (`[]`)
- `results/exp/quantum_resource_extra_vaibhav-laptop.json` (`[]`)

## Files created (new files only; nothing existing edited)

- `docs/HARDWARE_SPEC_DRAFT.md` — hardware / error-budget specification draft: hardware table (qubit count, layers, batch size, step time, VRAM per GPU, each row with its source file), what the simulator needed from the GPU, noise parameters the plan would test and which are not yet measured, missing/unknown numbers, open questions, and a note on PR #101 / Task #100.
- `results/REPORT_hardware_spec_draft_adhyahan-laptop.md` — this report.

No existing file, `experiment/PREREGISTRATION*.md`, `burgers/`, `agent/`, or `.github/` was edited. No secrets written. No environment variables printed.

## Test counts

`python -m unittest discover tests` → Ran 186 tests, OK (skipped=2); 0 failures.

## Problems

- **PR #101 / Task #100 (this laptop's own hardware report) was not reviewed** — reviewing it is not allowed (TASK.md step 5). No Task #100 hardware-report file exists under `results/` for this laptop either. Consequently **no fields from PR #101 / Task #100 were used** for the hardware table in `docs/HARDWARE_SPEC_DRAFT.md`; the table is built solely from the JSON and report files listed in TASK.md step 8, and each row cites its source file. Fields that would be compared if PR #101 becomes available: GPU, total VRAM, driver, torch, CUDA, Python.
- This laptop has no GPU, so per TASK.md goal this was reading, tabulating and writing only — no training, no GPU use, no hypothesis claims. No experiment JSON record was written (rule 5 not applicable: no experiment; consistent with the noise-plan report precedent).
- A plain-unit-conversion-only restriction means no run-time arithmetic (e.g., 500 × step time) was performed; those are listed as open questions in the draft.

## Not tested

- No noise evaluation was run; all (shots, depolarizing p, readout p) combinations in the plan are unmeasured (exploratory, future work; no trained adapter weights persisted by `real_run.py`).
- No GPU use, no training, no hypothesis claim, no success/negative decision.
- 16-qubit and 18-qubit runs were not measured (blocked by `MAX_QUBITS = 14`); `--n-qubits 18` not attempted.
- Per-step time/VRAM for the feature-map noise-test config on the RTX 4060 Laptop GPU was not measured (only on the RTX 5050).
- Statistics beyond what the pinned scripts print; no independent arithmetic claims.
