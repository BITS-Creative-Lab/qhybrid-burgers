# Task #116 Report — noise evaluation matrix on vaibhav-laptop

Worker: vaibhav-laptop
Branch: task/116-vaibhav-laptop
Git SHA: 57b4da4 (HEAD; branch is 9 commits ahead of origin/main, pushed as PR #118)

## Goal

Produce the exploratory noise-test results described in docs/NOISE_TEST_PLAN.md
on this laptop's GPU: regenerate fresh adapter checkpoints, compare their
shock_relative_l2 against results/exp/real/, run the noise harness
(experiment.noise_eval), and summarise the JSON records. Noise results are
exploratory and outside the preregistered decision rule; no hypothesis claim is
made.

## Specs / environment

- Python 3.12.10, torch 2.14.1+cu130, CUDA available
- GPU: NVIDIA GeForce RTX 5050 Laptop GPU (torch reports cuda 13.0)
- Config: budget=300, steps=500, n=128, t_end=1.0, dt=1e-3, eval_batch=64,
  adapters quantum_fm + quantum_ablated_fm, seeds 0..9
- Noise matrix (experiment/noise_eval.py defaults): shots {64,256,1024,4096},
  depolarizing {0,1e-3,1e-2,5e-2}, readout {0,1e-3,1e-2,5e-2}, plus a shared
  noiseless baseline per (adapter, seed)

## Commands run

1. `git pull origin main` — already up to date.
2. `python -m unittest discover tests` — run 1: 195 tests, OK (skipped=2).
3. `python -m experiment.real_run --adapters quantum_fm quantum_ablated_fm
   --seeds 0 1 2 3 4 5 6 7 8 9 --out-dir results/exp/real_ckpt_vaibhav-laptop`
   — ran in 4 chunks because the 10-minute shell timeout interrupted it;
     real_run skips existing records so each resume was safe. All 20 checkpoints
     written to results/exp/real_ckpt_vaibhav-laptop/checkpoints/:
     real_<adapter>_seed<seed>.pt for both adapters, seeds 0..9. (.pt files are
     gitignored and not committed.)
4. Compared results/exp/real_ckpt_vaibhav-laptop/*.json vs results/exp/real/*.json
   (see checkpoint comparison table below).
5. `python -m experiment.noise_eval --checkpoint-dir
   results/exp/real_ckpt_vaibhav-laptop/checkpoints --out-dir
   results/noise/vaibhav-laptop` — first ran seed 0 only (13 records, exit 0),
   then the full matrix with all defaults (exit 0). Wrote 260 JSON records;
     harness finished in 7.0s; base unchanged = True.
6. `python experiment/noise_summary_vaibhav.py` — full table below.
7. `python -m unittest discover tests` — run 2: 195 tests, OK (skipped=2).

## Test counts

| Run | Tests | Result |
|-----|-------|--------|
| 1 (before checkpoint work) | 195 | OK (skipped=2, 0 failures) |
| 2 (after everything) | 195 | OK (skipped=2, 0 failures) |

No test failures in either run.

## Checkpoint comparison (step 4)

shock_relative_l2, new (results/exp/real_ckpt_vaibhav-laptop) vs old
(results/exp/real), with diff = new - old. All diffs are effectively zero.

| adapter | seed | old_shock_l2 | new_shock_l2 | diff (new-old) |
|---|---|---|---|---|
| quantum_fm | 0 | 0.491652 | 0.491652 | +0.000000 |
| quantum_fm | 1 | 0.498545 | 0.498545 | +0.000000 |
| quantum_fm | 2 | 0.501515 | 0.501515 | +0.000000 |
| quantum_fm | 3 | 0.499711 | 0.499711 | +0.000000 |
| quantum_fm | 4 | 0.497956 | 0.497956 | +0.000000 |
| quantum_fm | 5 | 0.504917 | 0.504917 | +0.000000 |
| quantum_fm | 6 | 0.492686 | 0.492686 | +0.000000 |
| quantum_fm | 7 | 0.502911 | 0.502911 | +0.000000 |
| quantum_fm | 8 | 0.495486 | 0.495486 | +0.000000 |
| quantum_fm | 9 | 0.521167 | 0.521167 | +0.000000 |
| quantum_ablated_fm | 0 | 0.500476 | 0.500476 | -0.000000 |
| quantum_ablated_fm | 1 | 0.497798 | 0.497798 | +0.000000 |
| quantum_ablated_fm | 2 | 0.502422 | 0.502422 | +0.000000 |
| quantum_ablated_fm | 3 | 0.510096 | 0.510096 | -0.000000 |
| quantum_ablated_fm | 4 | 0.524345 | 0.524345 | -0.000000 |
| quantum_ablated_fm | 5 | 0.523249 | 0.523249 | +0.000000 |
| quantum_ablated_fm | 6 | 0.522078 | 0.522078 | +0.000000 |
| quantum_ablated_fm | 7 | 0.506954 | 0.506954 | +0.000000 |
| quantum_ablated_fm | 8 | 0.506897 | 0.506897 | +0.000000 |
| quantum_ablated_fm | 9 | 0.502160 | 0.502160 | +0.000000 |

The fresh checkpoints reproduce the original real-run shock_relative_l2 values
to within rounding, confirming the regenerated checkpoints match.

## Noise summary (step 6)

Descriptive numbers only (no confidence intervals, no p-values, no decision
rule). n = number of seeds (10 for every row); mean and sample standard
deviation of shock_relative_l2 across seeds, next to the baseline mean.

| adapter | noise_type | strength | n | mean | sample_std | baseline_mean |
|---|---|---|---|---|---|---|
| quantum_ablated_fm | depolarizing | 0 | 10 | 0.509647 | 0.010019 | 0.509647 |
| quantum_ablated_fm | depolarizing | 0.001 | 10 | 0.533237 | 0.011199 | 0.509647 |
| quantum_ablated_fm | depolarizing | 0.01 | 10 | 0.679542 | 0.055502 | 0.509647 |
| quantum_ablated_fm | depolarizing | 0.05 | 10 | 0.947687 | 0.113180 | 0.509647 |
| quantum_ablated_fm | readout | 0 | 10 | 0.509647 | 0.010019 | 0.509647 |
| quantum_ablated_fm | readout | 0.001 | 10 | 0.509681 | 0.010028 | 0.509647 |
| quantum_ablated_fm | readout | 0.01 | 10 | 0.510031 | 0.010122 | 0.509647 |
| quantum_ablated_fm | readout | 0.05 | 10 | 0.512617 | 0.010794 | 0.509647 |
| quantum_ablated_fm | shots | 64 | 10 | 0.520742 | 0.015398 | 0.509647 |
| quantum_ablated_fm | shots | 256 | 10 | 0.513434 | 0.011387 | 0.509647 |
| quantum_ablated_fm | shots | 1024 | 10 | 0.510380 | 0.010019 | 0.509647 |
| quantum_ablated_fm | shots | 4096 | 10 | 0.509848 | 0.010053 | 0.509647 |
| quantum_fm | depolarizing | 0 | 10 | 0.500655 | 0.008357 | 0.500655 |
| quantum_fm | depolarizing | 0.001 | 10 | 0.514958 | 0.016737 | 0.500655 |
| quantum_fm | depolarizing | 0.01 | 10 | 0.605840 | 0.020495 | 0.500655 |
| quantum_fm | depolarizing | 0.05 | 10 | 0.828333 | 0.042679 | 0.500655 |
| quantum_fm | readout | 0 | 10 | 0.500655 | 0.008357 | 0.500655 |
| quantum_fm | readout | 0.001 | 10 | 0.500651 | 0.008364 | 0.500655 |
| quantum_fm | readout | 0.01 | 10 | 0.500663 | 0.008419 | 0.500655 |
| quantum_fm | readout | 0.05 | 10 | 0.501713 | 0.008628 | 0.500655 |
| quantum_fm | shots | 64 | 10 | 0.510978 | 0.019317 | 0.500655 |
| quantum_fm | shots | 256 | 10 | 0.504402 | 0.010630 | 0.500655 |
| quantum_fm | shots | 1024 | 10 | 0.501286 | 0.009318 | 0.500655 |
| quantum_fm | shots | 4096 | 10 | 0.500985 | 0.008714 | 0.500655 |

## Records written

- results/noise/vaibhav-laptop/: 260 JSON records
  (2 adapters × 10 seeds × 13 conditions: 1 baseline + 4 depolarizing + 4
  readout + 4 shots). Committed on the branch.
- results/exp/real_ckpt_vaibhav-laptop/: 30 metric JSONs (20 adapter + 10
  no_adapter) already tracked/committed on the branch; 20 .pt checkpoints are
  gitignored and not committed.

## New files

- experiment/noise_summary_vaibhav.py — summary script (new file only, no
  existing files edited).

## Problems

- The 10-minute shell timeout interrupted `python -m experiment.real_run`
  three times; it took 4 invocations (resumes) to write all 20 checkpoints.
  real_run skips existing records so each resume was safe and nothing was
  duplicated or overwritten.
- PowerShell does not support `&&`, `||`, or heredoc (`<<`), so some
  commands had to be split or written to temp files.
- `results/exp/compare_ckpt.py`, `results/exp/noise_full.log`,
  `results/exp/noise_seed0.log`, `results/exp/test_run_2.txt` are temporary
  analysis files left untracked (not part of the deliverable commit).
- No pip installs or model downloads were needed; everything was already
  available.

## Not tested

- Density-matrix (true depolarizing) simulation — the harness uses the
  stochastic-Pauli approximation documented in NOISE_TEST_PLAN.md.
- Combinations of noise types (e.g. shots + readout together).
- Adapters beyond quantum_fm and quantum_ablated_fm (original quantum,
  quantum_ablated, fourier_fm, lora_fm, mlp_fm were not noise-tested).
- Seeds beyond 0..9.
- Noise during training (noise-aware training) — noise was applied at
  evaluation time on frozen weights only, per the plan.
- Any hypothesis test / decision rule — noise results are explicitly outside
  the preregistered decision rule.

## Decision-rule statement

All noise results in this report are **exploratory** and **outside the
preregistered decision rule**. The decision rule in
experiment/PREREGISTRATION.md (paired bootstrap 95% CIs on D_classical and
D_ablated, computed by experiment/analyze.py) concerns the noiseless
shock-region relative L2 on TARGET test for seeds 0..9. Noise results do not
enter it and cannot change a go/no-go. They are reported here as descriptive
numbers only, with no confidence intervals, no p-values, and no claim for or
against the primary hypothesis.
