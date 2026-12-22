# Pre-registration: quantum adapter vs. parameter-matched classical adapters

Written before any real (non-smoke) training or evaluation run. The smoke run used by the
scaffold tests is an engineering check only and is not evidence for or against the hypothesis.

## Question and hypothesis

We test whether a small, GPU-simulated quantum adapter can adapt a frozen classical neural
operator from a smooth Burgers regime (`nu = 0.1`) to a shock-forming regime (`nu = 0.005`)
better than strong parameter-matched classical residual adapters.

Primary hypothesis: on TARGET test data, the entangled quantum adapter
(`QuantumAdapter`) has lower shock-region relative L2 error than the best classical
residual adapter (defined below), and lower shock-region relative L2 error than its
entanglement-ablated control.

## Data (fixed before runs)

- Solver: `burgers.run_burgers.burgers_batch` (existing pseudo-spectral periodic Burgers
  solver; not modified).
- Grid: `n = 128`, periodic domain `[0, 2*pi)`, `t_end = 1.0`, `dt = 1e-3`.
- SOURCE regime: `nu = 0.1` (smooth), used only to pretrain the base operator.
- TARGET regime: `nu = 0.005` (shock-forming), used for adapter training and evaluation.
- Fixed split seeds and default sizes per regime:
  - train: 128 samples, seed 101 (SOURCE) / 201 (TARGET)
  - validation: 32 samples, seed 102 / 202
  - test: 64 samples, seed 103 / 203
- Splits are generated once and cached as `.npz`. Test data is never used for
  hyperparameter selection or early stopping.

## Models and controls

Base operator: small 1D Fourier neural operator (~145k parameters, width 44, 12 Fourier
modes, 3 spectral blocks), pretrained on SOURCE, then frozen for all adapter runs except
the full fine-tune reference.

Adapter parameter budget: **5,000 trainable parameters** (configurable), with every
matched adapter within 5% of the budget at the default configuration:
(a) `lora` — LoRA on the base 1x1 linear/convolution layers,
(b) `fourier` — classical Fourier-feature residual adapter (learned frequencies),
(c) `quantum` — entangled statevector quantum adapter (10 qubits, 2 variational layers),
(d) `quantum_ablated` — identical quantum structure and parameter count with all ring
    CNOT entanglers removed,
(e) `mlp` — plain two-layer MLP residual adapter.

References: `no_adapter` (frozen base only, zero trainable parameters) and
`full_finetune` (all base parameters trainable). "Best classical adapter" is the minimum
of the three classical matched adapters (`lora`, `fourier`, `mlp`) on the primary metric
for that seed; the entanglement-ablated adapter is a separate required control.

## Primary metric

Shock-region relative L2 error on TARGET test data:

1. For each reference sample, compute the periodic spatial gradient `du/dx` and mark cells
   with `|du/dx| > 0.5 * max(|du/dx|)` for that sample.
2. Dilate the mask by 3 grid cells (periodic).
3. Aggregate over all marked points in the test split:
   `sqrt(sum_shock((pred - ref)^2) / sum_shock(ref^2))`.

We also report overall relative L2 and non-shock relative L2, but they are secondary and
do not determine success.

## Training protocol and equal tuning budgets

- Adapter training uses only TARGET train data; validation is used for learning-rate
  selection; test is used once for the final reported metric.
- For a given seed, all adapters use the same optimizer family (Adam), number of steps,
  batch size, and data order. Only trainable adapter parameters (or all base parameters
  for `full_finetune`) receive gradient updates; base parameters stay frozen and are
  checksum-verified before and after adapter runs.
- Real-run default: 500 steps, batch size 16, Adam (`lr = 1e-3`, no weight decay), seed
  list `0..9` (at least 10 seeds).
- Learning-rate tuning budget is equal for every adapter: a sweep over the same 4
  candidate learning rates `{1e-4, 3e-4, 1e-3, 3e-3}`, selected per adapter using TARGET
  validation shock-region relative L2 only. No other adapter-specific tuning is allowed.
  Learning-rate selection is nested inside each seed if needed; the same number of
  candidates and selection rule applies to every adapter.

## Paired analysis and decision rule

For every seed we compute the paired difference in primary metric:

- `D_classical(seed) = quantum(seed) - min(lora, fourier, mlp)(seed)`
- `D_ablated(seed) = quantum(seed) - quantum_ablated(seed)`

Negative values favour the entangled quantum adapter. With at least 10 seeds we compute
a paired bootstrap 95% percentile confidence interval for each mean difference using
10,000 resamples with a fixed RNG seed (2026). Resampling is over seeds.

**Success (positive result)** iff both:

1. the 95% bootstrap CI for `D_classical` lies strictly below zero (excludes zero in
   favour of quantum), and
2. quantum beats the entanglement-ablated control on the same metric: the 95% bootstrap
   CI for `D_ablated` lies strictly below zero.

Otherwise the result is reported as a **negative result**. No alternative metric,
seed-dropping, optional stopping, or post-hoc subgroup may change this decision.

## Scope of scaffold

The scaffold is limited to plumbing, parameter matching, simulator correctness, gradient
flow, determinism, and a 20-step smoke run. Its smoke metrics are scientifically
meaningless and will be labelled as such. No claim about the hypothesis will be made
from the scaffold.
