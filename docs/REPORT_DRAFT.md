# Report draft: Methods and Results (issue #123, worker prady-laptop)

This document is a writing-only draft of the methods and results sections for the project
report. It copies numbers from files already on `main`; it does not train, run the GPU,
recompute statistics, or make a go/no-go decision (that needs guide sign-off and is not
made here). Per AGENTS.md rule 4 no secrets or environment variables are printed.

Source files read: AGENTS.md, TASK.md, docs/proposal.md, docs/schedule.md,
experiment/PREREGISTRATION.md, experiment/PREREGISTRATION_ADDENDUM_1.md,
docs/NOISE_TEST_PLAN.md, results/exp/real/analysis.json, and every results/REPORT_*.md
file.

## Methods

### Question and hypothesis (sourced)

Question: do parameter-matched quantum adapters beat LoRA and a classical Fourier-feature
control, mainly in nonlinear regimes? (`docs/proposal.md`, line 3)

Primary hypothesis (pre-registered, written before any real run): on TARGET test data,
the entangled quantum adapter (`QuantumAdapter`) has lower shock-region relative L2 error
than the best classical residual adapter and lower shock-region relative L2 error than its
entanglement-ablated control. (`experiment/PREREGISTRATION.md`, lines 12-15)

No claim about the hypothesis is made in this draft; the decision is reported from
`results/exp/real/analysis.json` only (see Results).

### Data (sourced)

Solver: `burgers.run_burgers.burgers_batch`, existing pseudo-spectral periodic Burgers
solver, not modified. (`experiment/PREREGISTRATION.md`, lines 19-20)

Grid: `n = 128`, periodic domain `[0, 2*pi)`, `t_end = 1.0`, `dt = 1e-3`.
(`experiment/PREREGISTRATION.md`, line 21)

SOURCE regime: `nu = 0.1` (smooth), used only to pretrain the base operator.
(`experiment/PREREGISTRATION.md`, lines 22-23)

TARGET regime: `nu = 0.005` (shock-forming), used for adapter training and evaluation.
(`experiment/PREREGISTRATION.md`, lines 23-24)

Fixed split seeds and default sizes per regime:
- train: 128 samples, seed 101 (SOURCE) / 201 (TARGET)
- validation: 32 samples, seed 102 / 202
- test: 64 samples, seed 103 / 203
(`experiment/PREREGISTRATION.md`, lines 24-27)

Splits generated once and cached as `.npz`; test data never used for hyperparameter
selection or early stopping. (`experiment/PREREGISTRATION.md`, lines 28-29)

### Models and adapters (sourced)

Base operator: small 1D Fourier neural operator (~145k parameters, width 44, 12 Fourier
modes, 3 spectral blocks), pretrained on SOURCE, then frozen for all adapter runs except
the full fine-tune reference. (`experiment/PREREGISTRATION.md`, lines 33-35)

Frozen base checkpoint:
`results/exp/checkpoints/base_w44_m12_b3_s1200_seed0.pt`, sha256
`e18705c8227f272a8c595486ae6515f5eb28cf340c7ddc912f72bd01190109a4`
(`experiment/PREREGISTRATION_ADDENDUM_1.md`, lines 23-25). Adhyahan's fact-check
(`results/REPORT_hardware_spec_check_adhyayan-laptop.md` on main) reports sha256
`53EAEF74DD9352373514D0386D35ACF9CFA3AC6F856B33CA445D40CC8C4EC77B`. `Get-FileHash -Algorithm SHA256`
on the file in this checkout computes `53EAEF74DD9352373514D0386D35ACF9CFA3AC6F856B33CA445D40CC8C4EC77B`.
The two cited values disagree; this draft states both and does not choose which is right.
145,465 parameters.

Adapter parameter budget (original preregistration): 5,000 trainable parameters
(configurable), every matched adapter within 5% at default configuration:
(a) `lora` — LoRA on base 1x1 linear/convolution layers;
(b) `fourier` — classical Fourier-feature residual adapter (learned frequencies);
(c) `quantum` — entangled statevector quantum adapter (10 qubits, 2 variational layers);
(d) `quantum_ablated` — identical quantum structure and parameter count with all ring
    CNOT entanglers removed;
(e) `mlp` — plain two-layer MLP residual adapter.
(`experiment/PREREGISTRATION.md`, lines 37-44)

References: `no_adapter` (frozen base only, zero trainable parameters) and
`full_finetune` (all base parameters trainable). "Best classical adapter" = minimum of the
three classical matched adapters (`lora`, `fourier`, `mlp`) on the primary metric for that
seed; entanglement-ablated adapter is a separate required control.
(`experiment/PREREGISTRATION.md`, lines 46-49)

Addendum 1 changes (design change disclosed as made after seeing pilot seed-0 results;
pilot not evidence for/against hypothesis):
- Primary adapters for the decision rule, replacing the original five:
  `quantum_fm`, `quantum_ablated_fm`, `mlp_fm`, `fourier_fm`, `lora_fm`.
- Adapter budget: 300 trainable parameters.
- Parameter counts at this budget in the pilot: `quantum_fm` 300, `quantum_ablated_fm`
  300, `mlp_fm` 311, `fourier_fm` 314, `lora_fm` 264.
- `lora_fm` cannot reach 300 within 5% (rank 3 = 264, rank 4 = 352), so it is 12% under
  budget; stays in the classical minimum. Analysis also reports `D_classical` computed
  without `lora_fm`; decision rule uses the version that includes it.
- Decision quantities:
  `D_classical(seed) = quantum_fm(seed) - min(lora_fm, fourier_fm, mlp_fm)(seed)`
  `D_ablated(seed) = quantum_fm(seed) - quantum_ablated_fm(seed)`
- Original adapters may be reported as secondary results; they do not affect the decision.
(`experiment/PREREGISTRATION_ADDENDUM_1.md`, lines 11-17)

Unchanged per addendum: data, regimes, splits and split seeds; primary metric
(shock-region relative L2 on TARGET test); seeds 0..9; 500 steps; batch size 16; Adam no
weight decay; same 4-value LR grid `{1e-4, 3e-4, 1e-3, 3e-3}` selected per adapter on
TARGET validation shock-region relative L2; paired bootstrap 10,000 resamples over seeds,
RNG seed 2026; success iff both 95% CIs strictly below zero, otherwise negative result.
(`experiment/PREREGISTRATION_ADDENDUM_1.md`, lines 21-21)

The addendum caps feature-map `n_qubits` at 6 for speed.
(`experiment/PREREGISTRATION_ADDENDUM_1.md` cited by `docs/NOISE_TEST_PLAN.md` line 12;
`results/REPORT_noise_plan_prady-laptop.md` line 10)

Original adapters (`quantum`, `quantum_ablated`, `fourier`, `mlp`, `lora`) operate on a
pooled representation and broadcast a single residual over the whole grid, so they cannot
express spatially-varying corrections; LoRA acts pointwise but at a different placement.
This is the design confound the feature-map adapters remove.
(`results/REPORT_redesign_1.md`, section 1)

### Primary metric (sourced)

Shock-region relative L2 on TARGET test:
1. For each reference sample, compute periodic spatial gradient `du/dx` and mark cells
   with `|du/dx| > 0.5 * max(|du/dx|)` for that sample.
2. Dilate mask by 3 grid cells (periodic).
3. Aggregate over all marked points in test split:
   `sqrt(sum_shock((pred - ref)^2) / sum_shock(ref^2))`.
(`experiment/PREREGISTRATION.md`, lines 54-59)

Overall relative L2 and non-shock relative L2 also reported; secondary, do not determine
success. (`experiment/PREREGISTRATION.md`, lines 61-62)

Implemented in `experiment/metrics.py`: `all_errors` (line 91), `shock_mask` (line 41),
`relative_l2` (line 64). (`docs/NOISE_TEST_PLAN.md`, line 10)

### Training protocol (sourced)

Adapter training uses only TARGET train data; validation for learning-rate selection; test
used once for the final reported metric. (`experiment/PREREGISTRATION.md`, line 67)

For a given seed, all adapters use same optimizer family (Adam), number of steps, batch
size, data order. Only trainable adapter parameters (or all base parameters for
`full_finetune`) receive gradient updates; base parameters stay frozen and checksum-verified
before and after adapter runs. (`experiment/PREREGISTRATION.md`, lines 68-71)

Real-run default: 500 steps, batch size 16, Adam (`lr = 1e-3`, no weight decay), seed list
`0..9` (at least 10 seeds). (`experiment/PREREGISTRATION.md`, line 73)

LR tuning budget equal for every adapter: sweep over same 4 candidate learning rates
`{1e-4, 3e-4, 1e-3, 3e-3}`, selected per adapter using TARGET validation shock-region
relative L2 only. No other adapter-specific tuning allowed. LR selection nested inside each
seed if needed; same number of candidates and selection rule for every adapter.
(`experiment/PREREGISTRATION.md`, lines 75-78)

All chosen LRs in the real run were 3e-3 except quantum_ablated_fm at seed 3 (chosen LR
1e-3); no_adapter has no training/LR.
(`results/REPORT_real_run_seeds0-4_prady-laptop.md` lines 39-40;
`results/REPORT_real_run_seeds5-9_vaibhav-laptop.md` lines 28-34)

Base frozen: `base_unchanged = true` for every real-run record (60 records, seeds 0-9).
(`results/REPORT_real_run_seeds0-4_prady-laptop.md` line 58;
`results/REPORT_real_run_seeds5-9_vaibhav-laptop.md` line 48)

### Seeds (sourced)

Seed list `0..9`, at least 10 seeds. (`experiment/PREREGISTRATION.md` line 73;
`experiment/PREREGISTRATION_ADDENDUM_1.md` line 21)

### Paired analysis and decision rule (sourced)

Per seed: `D_classical(seed) = quantum_fm(seed) - min(lora_fm, fourier_fm, mlp_fm)(seed)`;
`D_ablated(seed) = quantum_fm(seed) - quantum_ablated_fm(seed)`. Negative values favour the
entangled quantum adapter. (`experiment/PREREGISTRATION_ADDENDUM_1.md`, line 16)

Paired bootstrap 95% percentile CI for each mean difference using 10,000 resamples, fixed
RNG seed 2026, resampling over seeds. (`experiment/PREREGISTRATION.md` lines 87-89;
`experiment/PREREGISTRATION_ADDENDUM_1.md` line 21)

Success (positive result) iff both:
1. 95% bootstrap CI for `D_classical` lies strictly below zero;
2. 95% bootstrap CI for `D_ablated` lies strictly below zero.
Otherwise negative result. No alternative metric, seed-dropping, optional stopping, or
post-hoc subgroup may change this decision. (`experiment/PREREGISTRATION.md`, lines 91-99)

Sensitivity `D_classical` (without lora_fm) reported only, never changes the decision.
(`experiment/PREREGISTRATION_ADDENDUM_1.md` lines 15-16;
`results/exp/real/analysis.json` line 62 `D_classical_sensitivity`)

### Noise plan (sourced, exploratory, outside decision rule)

Described in `docs/NOISE_TEST_PLAN.md` (design note; no training, no GPU use, no claims
about results). Noise injection points in `experiment/models.py:StatevectorSimulator`:
- Finite measurement shots: `z_expectations` (line 429) — empirical expectation from
  sampled bitstrings instead of exact.
- Depolarizing noise after each gate layer: `run` (line 383) — stochastic Pauli (X/Y/Z
  each p/3, identity otherwise) per qubit, approximation of true depolarizing channel
  (true channel needs density matrix, not represented by this pure-statevector simulator).
- Readout error: `z_expectations` (line 429) — independent per-bit flip probability
  `p_readout`, systematic bit-flip bias distinct from shot noise.
(`docs/NOISE_TEST_PLAN.md`, section 1)

Noise applied at evaluation time on frozen, already-trained adapter weights, not during
training, so noise tests isolate noise robustness. Whether noise should also appear in
training is an open question. (`docs/NOISE_TEST_PLAN.md`, lines 30-31)

`real_run.py` does not save trained adapter weights (`run_adapter` calls
`sweep_lr_instrumented` with `save=False`; `_write_record` writes JSON only), so noise eval
has no trained weights to load yet; weight persistence must land before noise tests can run.
(`docs/NOISE_TEST_PLAN.md`, section 2; `results/REPORT_noise_eval_arjun-laptop.md` line 112)

Proposed test matrix: 3 noise types x 4 strengths x 10 seeds x 2 adapters = 240 evaluation
records plus a noiseless baseline per (seed, adapter); baseline strength 0 shared across
types. Adapters: `quantum_fm` (primary) and `quantum_ablated_fm` (control).
Metric: shock-region relative L2 on TARGET test via `experiment/metrics.py:all_errors` key
`shock_relative_l2`.
(`docs/NOISE_TEST_PLAN.md`, section 3)

Noise strengths (proposal): shots {64, 256, 1024, 4096} (exact = infinity baseline);
depolarizing p {0, 1e-3, 1e-2, 5e-2}; readout p {0, 1e-3, 1e-2, 5e-2}.
(`docs/NOISE_TEST_PLAN.md`, lines 45-48)

Any noise result is exploratory and outside the preregistered decision rule; noise results
do not enter it and cannot change a go/no-go.
(`docs/NOISE_TEST_PLAN.md`, section 6)

### Hardware (sourced)

prady-laptop (seeds 0-4): NVIDIA GeForce RTX 4060 Laptop GPU, 8188 MiB VRAM, torch
2.6.0+cu124, CUDA 12.4, Python 3.12.12.
(`results/REPORT_smoke_env_prady-laptop.md` lines 46-52;
`results/REPORT_gpu_sweep_prady-laptop.md` lines 7-13;
`results/exp/real/analysis.json` seeds 0-4 `hardware` blocks)

vaibhav-laptop (seeds 5-9): NVIDIA GeForce RTX 5050 Laptop GPU, torch 2.14.1+cu130, CUDA
13.0, Python 3.12.10.
(`results/REPORT_real_run_seeds5-9_vaibhav-laptop.md` lines 12-14;
`results/exp/real/analysis.json` seeds 5-9 `hardware` blocks)

arjun-laptop (noise regeneration): NVIDIA GeForce RTX 5060 Laptop GPU, torch 2.11.0+cu128,
Python 3.12.10.
(`results/REPORT_noise_run_arjun-laptop.md` line 6)

Seeds may run on different machines and GPUs; each result record carries git SHA, config,
seed, torch/CUDA/Python versions, hardware, wall time. GPU runs are not bit-identical
across runs, accepted.
(`experiment/PREREGISTRATION_ADDENDUM_1.md`, line 28)

GPU-time estimates (from `results/exp/quantum_resource_sweep_prady-laptop.json`, RTX 4060
Laptop GPU, torch 2.6.0+cu124, cuda 12.4): `n_qubits=10, layers=2, batch_size=16`
`step_time_mean_ms = 51.93`, `wall_time_per_step_ms = 51.95`; 500-step adapter training run
≈ 26 s; 4-point LR sweep ≈ 104 s per (adapter, seed). The addendum's noise-test config
(`quantum_fm`, budget 300, `n_qubits` ≤ 6) per-step time is unknown — not in either
`quantum_resource_sweep*.json` file.
(`docs/NOISE_TEST_PLAN.md`, lines 51-53)

## Results

### Preregistered comparisons (copied exactly from results/exp/real/analysis.json; not recomputed)

`results/exp/real/analysis.json`: schema `analyze-1`, git SHA
`4739fc8f3961d9e9f63c79114580ff6793e7fd58`, seeds [0..9], n_seeds 10,
adapters [`quantum_fm`, `quantum_ablated_fm`, `lora_fm`, `fourier_fm`, `mlp_fm`],
`exploratory: false`, bootstrap n_resamples 10000, rng_seed 2026, ci_level 0.95,
`decision: success`.

Per-seed test shock-region relative L2 and paired differences (exact values from
`analysis.json`, not recomputed):

| seed | quantum_fm | quantum_ablated_fm | lora_fm | fourier_fm | mlp_fm | best_classical | D_classical | D_ablated |
|------|------------|--------------------|---------|------------|--------|----------------|-------------|-----------|
| 0 | 0.4916521077798113 | 0.5004759015123775 | 0.5462187376284139 | 0.5470547536515341 | 0.5327519364158035 | 0.5327519364158035 | -0.041099828635992264 | -0.008823793732566254 |
| 1 | 0.49854491908149223 | 0.4977978493175119 | 0.5472940779588854 | 0.5497115007339018 | 0.5318097187640449 | 0.5318097187640449 | -0.03326479968255269 | 0.0007470697639803126 |
| 2 | 0.5015151071254583 | 0.5024217155794551 | 0.54476582198841 | 0.547932212668163 | 0.5434504217120872 | 0.5434504217120872 | -0.04193531458662891 | -0.0009066084539968156 |
| 3 | 0.49971072535568367 | 0.5100961667940481 | 0.5469758983176873 | 0.5503496409647112 | 0.5442137150785921 | 0.5442137150785921 | -0.04450298972290839 | -0.010385441438364451 |
| 4 | 0.4979562716855882 | 0.5243452565607062 | 0.5476867763838121 | 0.5476894457193535 | 0.5323167437914748 | 0.5323167437914748 | -0.03436047210588655 | -0.026388984875117982 |
| 5 | 0.5049173892062615 | 0.5232486895044735 | 0.541442130030825 | 0.545894169786901 | 0.5365578975091813 | 0.5365578975091813 | -0.031640508302919756 | -0.01833130029821195 |
| 6 | 0.4926860083273707 | 0.5220783888973175 | 0.5514645572739226 | 0.5518887625969643 | 0.5363084432739744 | 0.5363084432739744 | -0.04362243494660373 | -0.029392380569946808 |
| 7 | 0.5029113368503392 | 0.5069541742593459 | 0.5474023517944184 | 0.5485770567598128 | 0.540391260066213 | 0.540391260066213 | -0.03747992321587379 | -0.004042837409006683 |
| 8 | 0.4954863248308862 | 0.5068969215692668 | 0.5508672525758875 | 0.547365032443507 | 0.5339084492392482 | 0.5339084492392482 | -0.03842212440836196 | -0.011410596738380574 |
| 9 | 0.5211665697052538 | 0.5021599065702982 | 0.5481885706540429 | 0.5476044557531601 | 0.5392408723311904 | 0.5392408723311904 | -0.018074302625936678 | 0.01900666313495558 |

Summary (from `analysis.json`, not recomputed):

- `D_classical`: mean -0.03644026982336647; 95% CI [-0.04048743934085409,
  -0.03147024690504627]; `ci_below_zero: true`
- `D_ablated`: mean -0.008992821061665563; 95% CI [-0.017209131402129794,
  -0.0006995207307381136]; `ci_below_zero: true`
- `D_classical_sensitivity`: mean -0.03644026982336647; 95% CI [-0.04048743934085409,
  -0.03147024690504627]; `ci_below_zero: true`

Decision printed by `experiment/analyze.py` (see `results/REPORT_analysis_seeds0-9_prady-laptop.md`):
"DECISION: success -- both 95% CIs (D_classical and D_ablated) lie strictly below zero."

This draft reports the decision as recorded in `analysis.json`; it does not independently
conclude support or rejection of the hypothesis (no hand-computed statistics; statistics
come only from the pinned script).

`base_unchanged: True` for all 60 result files (seeds 0-9, 6 entries per seed including
`no_adapter`). (`results/REPORT_analysis_seeds0-9_prady-laptop.md` lines 56-58)

Hardware split within the real run: seeds 0-4 on RTX 4060 (torch 2.6.0+cu124, CUDA 12.4);
seeds 5-9 on RTX 5050 (torch 2.14.1+cu130, CUDA 13.0). GPU nondeterminism accepted per
addendum.
(`results/exp/real/analysis.json` `hardware` blocks;
`experiment/PREREGISTRATION_ADDENDUM_1.md` line 28)

### Exploratory noise results (outside the preregistered decision rule)

Noise results are exploratory and outside the preregistered decision rule; they do not
enter it and cannot change a go/no-go. Reported as descriptive numbers only, no confidence
intervals, no p-values, no claim for or against the primary hypothesis.
(`docs/NOISE_TEST_PLAN.md`, section 6)

Noise matrix (defaults): adapters `quantum_fm` and `quantum_ablated_fm`; seeds 0..9; noise
types/strengths shots {64, 256, 1024, 4096}, depolarizing {0, 1e-3, 1e-2, 5e-2}, readout
{0, 1e-3, 1e-2, 5e-2}; plus shared noiseless baseline per (adapter, seed). Total 260
records per full run (2 adapters x 10 seeds x 13 conditions).
(`docs/NOISE_TEST_PLAN.md`, section 3; `results/REPORT_noise_run_prady-laptop.md` lines 13,
104; `results/REPORT_noise_run_arjun-laptop.md` line 52)

Descriptive summary (sample standard deviation ddof=1 across seeds; baseline_mean =
per-adapter noiseless mean across seeds), from `results/REPORT_noise_run_prady-laptop.md`
(RTX 4060 Laptop GPU, torch 2.6.0+cu124):

| adapter | noise_type | strength | n | mean | sample_std | baseline_mean |
|---------|------------|----------|---|------|------------|---------------|
| quantum_ablated_fm | depolarizing | 0 | 10 | 0.5096477382 | 0.0100186320 | 0.5096477382 |
| quantum_ablated_fm | depolarizing | 0.001 | 10 | 0.5320119826 | 0.0096512869 | 0.5096477382 |
| quantum_ablated_fm | depolarizing | 0.01 | 10 | 0.6774473430 | 0.0544495405 | 0.5096477382 |
| quantum_ablated_fm | depolarizing | 0.05 | 10 | 0.9403774454 | 0.1168691826 | 0.5096477382 |
| quantum_ablated_fm | readout | 0 | 10 | 0.5096477382 | 0.0100186320 | 0.5096477382 |
| quantum_ablated_fm | readout | 0.001 | 10 | 0.5096813051 | 0.0100278098 | 0.5096477382 |
| quantum_ablated_fm | readout | 0.01 | 10 | 0.5100310186 | 0.0101223570 | 0.5096477382 |
| quantum_ablated_fm | readout | 0.05 | 10 | 0.5126167750 | 0.0107939208 | 0.5096477382 |
| quantum_ablated_fm | shots | 64 | 10 | 0.5207432591 | 0.0153979493 | 0.5096477382 |
| quantum_ablated_fm | shots | 256 | 10 | 0.5134415629 | 0.0113843477 | 0.5096477382 |
| quantum_ablated_fm | shots | 1024 | 10 | 0.5103780819 | 0.0100190620 | 0.5096477382 |
| quantum_ablated_fm | shots | 4096 | 10 | 0.5098457927 | 0.0100548599 | 0.5096477382 |
| quantum_fm | depolarizing | 0 | 10 | 0.5006546332 | 0.0083574463 | 0.5006546332 |
| quantum_fm | depolarizing | 0.001 | 10 | 0.5128351809 | 0.0125799424 | 0.5006546332 |
| quantum_fm | depolarizing | 0.01 | 10 | 0.6035351739 | 0.0245048047 | 0.5006546332 |
| quantum_fm | depolarizing | 0.05 | 10 | 0.8308429937 | 0.0494166049 | 0.5006546332 |
| quantum_fm | readout | 0 | 10 | 0.5006546332 | 0.0083574463 | 0.5006546332 |
| quantum_fm | readout | 0.001 | 10 | 0.5006508551 | 0.0083636936 | 0.5006546332 |
| quantum_fm | readout | 0.01 | 10 | 0.5006626749 | 0.0084187877 | 0.5006546332 |
| quantum_fm | readout | 0.05 | 10 | 0.5017124740 | 0.0086275975 | 0.5006546332 |
| quantum_fm | shots | 64 | 10 | 0.5109777371 | 0.0193169122 | 0.5006546332 |
| quantum_fm | shots | 256 | 10 | 0.5043990736 | 0.0106291904 | 0.5006546332 |
| quantum_fm | shots | 1024 | 10 | 0.5012873210 | 0.0093178778 | 0.5006546332 |
| quantum_fm | shots | 4096 | 10 | 0.5009845987 | 0.0087140005 | 0.5006546332 |

(`results/REPORT_noise_run_prady-laptop.md`, lines 67-102)

Equivalent summary from `results/REPORT_noise_run_arjun-laptop.md` (RTX 5060 Laptop GPU,
torch 2.11.0+cu128) differs in the last digits; see that report for its table.
260 JSON records written under `results/noise/prady-laptop/`, `results/noise/arjun-laptop/`,
and `results/noise/vaibhav-laptop/` (260 each).
(`results/REPORT_noise_run_prady-laptop.md` line 104;
`results/REPORT_noise_run_arjun-laptop.md` line 52;
`results/REPORT_noise_run_vaibhav-laptop.md` line 122)

Depolarizing harness uses the stochastic-Pauli (statevector) approximation, not a true
density-matrix channel. No combined shot+readout conditions, no training-time noise, no
original `quantum`/`quantum_ablated` adapters noise-tested.
(`docs/NOISE_TEST_PLAN.md` section 1;
`results/REPORT_noise_run_prady-laptop.md` lines 115-116;
`results/REPORT_noise_run_arjun-laptop.md` line 150)

## Deviations and caveats (copied from reports)

1. **Feature-map redesign made after seeing pilot seed-0 results.** Addendum 1 discloses
   this design change was made after seeing seed-0 results, including TARGET test-split
   numbers, from the single-seed pilot sweep; the pilot is not evidence for or against the
   hypothesis. The real run uses seeds 0..9, of which only seed 0 was seen in the pilot.
   (`experiment/PREREGISTRATION_ADDENDUM_1.md`, lines 9-10)

2. **`lora_fm` under budget.** `lora_fm` cannot reach budget 300 within 5% (rank granularity:
   rank 3 = 264, rank 4 = 352), so it is 12% under budget. It stays in the classical
   minimum, which disadvantages the classical side; the analysis also reports `D_classical`
   without `lora_fm`; the decision rule uses the version that includes it.
   (`experiment/PREREGISTRATION_ADDENDUM_1.md`, lines 14-15)

3. **Mixed hardware within the real run.** Seeds 0-4 ran on RTX 4060 (torch 2.6.0+cu124,
   CUDA 12.4); seeds 5-9 on RTX 5050 (torch 2.14.1+cu130, CUDA 13.0). GPU runs are not
   bit-identical across runs, accepted per addendum.
   (`results/exp/real/analysis.json` `hardware` blocks;
   `experiment/PREREGISTRATION_ADDENDUM_1.md` line 28)

4. **Checkpoint regeneration differences.** Re-running seeds 0-9 for `quantum_fm` and
   `quantum_ablated_fm` to persist trained weights (task #102) reproduced seeds 0-4 exactly
   (diff 0.0) but seeds 5-9 differ from the earlier `results/exp/real/` records by up to
   1.94e-06 (max abs difference; all others <= 8.3e-08). Consistent with non-bit-identical
   GPU behavior; cause not further traced in that report.
   (`results/REPORT_checkpoints_prady-laptop.md`, lines 27-50)

5. **Depolarizing differences across GPUs with the same noise_seed (cause untraced).**
   Noise summaries from different GPUs compared at the same decimal precision in
   `docs/NOISE_RESULTS_COMBINED.md` (on main): for `quantum_fm` at strength 0
   (baseline and depolarizing s0 share the noiseless value), prady-laptop mean
   0.5006546332, vaibhav-laptop mean 0.5006547031, arjun-laptop mean 0.5006540865;
   the zero-strength rows differ by about 5e-7 (prady - arjun = +0.0000005467).
   (`docs/NOISE_RESULTS_COMBINED.md`, combined table baseline/depolarizing-0 rows;
   `results/REPORT_noise_run_prady-laptop.md` lines 87-90;
   `results/REPORT_noise_run_arjun-laptop.md` lines 107-109;
   cause untraced: UNSOURCED beyond the observation that they differ)

6. **Original adapters not noise-tested.** Only `quantum_fm` and `quantum_ablated_fm`
   were noise-tested; original `quantum`/`quantum_ablated`/`fourier_fm`/`lora_fm`/`mlp_fm`
   not noise-tested.
   (`results/REPORT_noise_run_prady-laptop.md` line 114;
   `results/REPORT_noise_run_arjun-laptop.md` line 150)

7. **No trained adapter weights persisted originally.** `real_run.py` did not save trained
   adapter weights (JSON only), so noise eval initially had no trained weights to load;
   weight persistence was added later for the two noise-test adapters only.
   (`docs/NOISE_TEST_PLAN.md`, section 2;
   `results/REPORT_noise_eval_arjun-laptop.md` line 112)

8. **Noise results are exploratory.** Any noise result is outside the preregistered decision
   rule and never evidence for or against the primary hypothesis.
   (`docs/NOISE_TEST_PLAN.md`, section 6)

9. **Smoke run scientifically meaningless.** The scaffold smoke run (20 steps, single LR,
   no LR sweep) is an engineering check only; its metrics are scientifically meaningless
   and not evidence for or against the hypothesis.
   (`experiment/PREREGISTRATION.md`, lines 3-4;
   `results/REPORT_exp_scaffold_1.md`, lines 96-100)

## Open items needing the guide

- **Go/no-go decision.** This document must not make the go/no-go decision; it needs guide
  sign-off. (proposal `docs/proposal.md` line 7: proposed rule needs guide sign-off; TASK.md
  step 3(d))
- **Depolarizing cross-GPU differences cause.** The cause of depolarizing differences
  across GPUs with the same noise_seed is untraced; the guide may decide whether to trace it
  before relying on noise numbers. (UNSOURCED as to root cause)
- **Feature-map redesign disclosure.** Guide sign-off on whether the post-pilot design change
  (feature-map adapters, disclosed in Addendum 1) is acceptable for the preregistered decision.
- **Weight persistence scope.** Trained adapter weights persisted for `quantum_fm` and
  `quantum_ablated_fm` only; other adapters lack persisted weights if noise testing is
  extended to them. (UNSOURCED whether extension is desired)
- **Noise-test execution.** results/noise/ holds 260 records for each of prady-laptop, vaibhav-laptop and arjun-laptop (2 adapters x 10 seeds x 13 conditions), per `results/REPORT_noise_run_prady-laptop.md` (prady-laptop), `results/REPORT_noise_run_vaibhav-laptop.md` (vaibhav-laptop) and `results/REPORT_noise_run_arjun-laptop.md` (arjun-laptop). No further execution decision needed from the guide for this matrix.
- **Team composition / guides.** Proposed guides Dr. J. Angel Arul Jothi and Dr. Tamizharasan
  Periyasamy; team of five, names pending. (`docs/proposal.md` line 13)

This draft makes no hypothesis claim: it does not say the hypothesis is supported or
rejected.