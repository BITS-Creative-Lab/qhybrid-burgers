# Pre-registration addendum 1

Date: 2026-12-24. Written before any real-run seed (0..9) has been executed. `experiment/PREREGISTRATION.md` is unchanged and still governs everything not listed here.

## Why this addendum exists

Pilot diagnostics (`results/REPORT_headroom_1.md`, `results/REPORT_redesign_1.md`) found that the original `quantum`, `quantum_ablated`, `fourier` and `mlp` adapters pool the whole grid into one vector and add the same correction at every grid point, so they cannot learn a shock-localised correction. The feature-map (`_fm`) adapters act pointwise on the base's last hidden feature map and were added to remove that confound.

Disclosure: this design change was made after seeing seed-0 results, including TARGET test-split numbers, from the single-seed pilot sweep. The pilot is not evidence for or against the hypothesis. The real run below uses seeds 0..9, of which only seed 0 was seen in the pilot.

## Changes

1. Primary adapters for the decision rule, replacing the original five: `quantum_fm`, `quantum_ablated_fm`, `mlp_fm`, `fourier_fm`, `lora_fm`.
2. Adapter budget: 300 trainable parameters. Parameter counts at this budget in the pilot: `quantum_fm` 300, `quantum_ablated_fm` 300, `mlp_fm` 311, `fourier_fm` 314, `lora_fm` 264.
3. `lora_fm` cannot reach 300 within 5% because of rank granularity (rank 3 = 264, rank 4 = 352), so it is 12% under budget. It stays in the classical minimum. This disadvantages the classical side, so the analysis also reports `D_classical` computed without `lora_fm`. The decision rule uses the version that includes it.
4. Decision quantities: `D_classical(seed) = quantum_fm(seed) - min(lora_fm, fourier_fm, mlp_fm)(seed)` and `D_ablated(seed) = quantum_fm(seed) - quantum_ablated_fm(seed)`.
5. The original adapters (`quantum`, `quantum_ablated`, `fourier`, `mlp`, `lora`) may be reported as secondary results. They do not affect the decision.

## Unchanged

Data, regimes, splits and split seeds; the primary metric (shock-region relative L2 on TARGET test); seeds 0..9; 500 steps; batch size 16; Adam with no weight decay; the same 4-value learning-rate grid {1e-4, 3e-4, 1e-3, 3e-3} selected per adapter and seed on TARGET validation shock-region relative L2; paired bootstrap with 10,000 resamples over seeds and RNG seed 2026; success only if both 95% CIs lie strictly below zero; otherwise a negative result.

## Frozen base

Base checkpoint `results/exp/checkpoints/base_w44_m12_b3_s1200_seed0.pt`, sha256 `e18705c8227f272a8c595486ae6515f5eb28cf340c7ddc912f72bd01190109a4`, 145,465 parameters. It is verified before and after every adapter run.

## Execution

Seeds may run on different machines and GPUs. Each result record carries git SHA, config, seed, torch/CUDA/Python versions, hardware and wall time. GPU runs are not bit-identical across runs, and this is accepted. The bootstrap and decision are computed only by a pinned script in the repository, never by hand.
