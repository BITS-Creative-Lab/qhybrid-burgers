# Design note: noise tests for the quantum adapter (weeks 12-15)

**Status:** design note only. No training, no GPU use, no code changes, no claims about results. Any noise result would be exploratory and outside the preregistered decision rule (see section 6).

**Source of truth:** `experiment/PREREGISTRATION.md`, `experiment/PREREGISTRATION_ADDENDUM_1.md`, `experiment/models.py`, `experiment/train.py`, `experiment/real_run.py`, `experiment/metrics.py`, `docs/proposal.md`, `docs/schedule.md`. Resource numbers are from `results/exp/quantum_resource_sweep.json`, which exists.

## 1. Where in the simulator each noise type could be injected

All three noise types are injected in the statevector simulator in `experiment/models.py`, class `StatevectorSimulator` (models.py:299). The simulator is a pure-statvector, batched, pure-torch simulator (no external quantum library), so it represents pure states exactly; exact mixed-state channels are not natively representable (see risks, section 5).

| Noise type | Injection point (file:line) | How it would be injected |
|---|---|---|
| Finite measurement shots | `StatevectorSimulator.z_expectations`, models.py:429 | `z_expectations` computes exact Pauli-Z expectations from `probs = state.real**2 + state.imag**2` (models.py:430-432) and returns `probs @ signs.t()`. For `S` shots, draw shot counts from a multinomial/binomial over `probs`, form sampled probabilities `counts/S`, and return `sampled_probs @ signs.t()`. Equivalently inject in `QuantumAdapter.forward` after `z_expectations` (models.py:528). |
| Depolarizing noise after each gate layer | `StatevectorSimulator.run`, models.py:383 — layer loop at models.py:403-415, after `apply_gate` (models.py:412) and the ring CNOTs (models.py:414-415) | Exact depolarizing is a mixed-state channel requiring a density matrix; this simulator is pure-state, so it cannot be represented exactly without switching to density matrices. Approximation: after each layer's gate+CNOT, randomly apply a Pauli (I/X/Y/Z) to each qubit with probability `p` (a Pauli-twirl approximation) by composing the corresponding 2x2 matrix into the per-qubit gate before `apply_gate`. |
| Readout error | `StatevectorSimulator.z_expectations`, models.py:429 | Flip each measured bit with probability `p` before forming expectations, i.e. corrupt `probs` via a bit-flip channel (`probs' = (1-p)*probs + p*rolled(probs)`) or flip the `signs` contribution, then compute `probs' @ signs.t()`. Equivalently inject in `QuantumAdapter.forward` after `z_expectations` (models.py:528). |

Note: `QuantumAdapter.forward` (models.py:523-541) pools the field (`adaptive_avg_pool1d`, models.py:525), encodes angles (`self.encode`, models.py:513), runs the simulator (`self.sim.run`, models.py:527), measures `z_expectations` (models.py:528), and applies the head (`self.head`, models.py:529). Noise injected in `z_expectations` or `run` flows through the head identically for every adapter using `StatevectorSimulator` (`QuantumAdapter`, models.py:475; `_QuantumFeatureMapBase`, models.py:698; `quantum` / `quantum_ablated` / `quantum_fm` / `quantum_ablated_fm` via `build_adapter`/`build_feature_map_adapter`, models.py:557/805).

## 2. Whether real_run.py saves the trained adapter weights

No. `experiment/real_run.py`:

- `run_adapter` (real_run.py:201) calls `sweep_lr_instrumented(adapter_name, seed, config, lrs=LEARNING_LRS, base=base, save=False, subdir="")` (real_run.py:202-204), i.e. the sweep explicitly does **not** save records or weights.
- It reads only `best_run["wall_time_s"]`, `best_run["metrics"]`, `best_run["val_metrics"]`, `best_run["params_trainable"]` (real_run.py:213-217) and builds `_adapter_record` (real_run.py:123), which has no adapter state_dict field.
- The only persisted weights are the frozen base checkpoint `results/exp/checkpoints/base_w44_m12_b3_s1200_seed0.pt`, pinned by sha256 `e18705c8227f272a8c595486ae6515f5eb28cf340c7ddc912f72bd01190109a4` (real_run.py:57-59) and verified before/after every run (real_run.py:294-299, 350-356).

What would be needed (do not implement): save `adapter.state_dict()` (or `model.state_dict()` for `full_finetune`) per `(adapter, seed, lr)` to e.g. `results/exp/real/checkpoints/<adapter>_seed<seed>_lr<lr>.pt`, record the path and a weight sha256 in the JSON record, and add a resume/skip check for the weight file alongside the record file (`_record_path`, real_run.py:159).

## 3. Proposed test matrix

**Metric:** preregistered primary metric — shock-region relative L2 on TARGET test, `all_errors(pred, ref, dx=dx)["shock_relative_l2"]` (experiment/metrics.py:91-103; mask built by `shock_mask`, metrics.py:41-61 with `threshold=0.5`, `dilate=3`, metrics.py:99). LR selection stays on TARGET validation shock-region relative L2 as in `PREREGISTRATION.md`; test is used once for the reported metric.

**Matrix:** noise type × strength × seeds.

- Noise types: finite shots, depolarizing (per layer), readout error (section 1).
- Strengths: `{0 (control), low, medium, high}` — exact numeric values to be chosen by the owner (e.g. shots S ∈ {∞/exact, 1024, 256, 64}; depolarizing p ∈ {0, 1e-3, 1e-2, 5e-2}; readout p ∈ {0, 1e-3, 1e-2, 5e-2}). Values unknown until the owner sets them.
- Seeds: preregistered `0..9` (PREREGISTRATION.md:73; PREREGISTRATION_ADDENDUM_1.md:21), at least 10 seeds.

**Count:** 3 noise types × 4 strengths × 10 seeds = 120 full evaluations, each requiring the 4-candidate LR sweep (`{1e-4, 3e-4, 1e-3, 3e-3}`, PREREGISTRATION.md:76) plus one test evaluation. The strength-0 rows for the three noise types are the same no-noise control; dedupe if desired.

**GPU-time estimate:** numbers from `results/exp/quantum_resource_sweep.json` (exists), measured on `NVIDIA GeForce RTX 4060 Laptop GPU`, 8187.5 MiB VRAM, torch 2.14.1+cu130, CUDA 13.0, pre-registered default config (target train split, batch 16, width 44, 2 layers, budget 5000), `step_time_mean_ms`:

| n_qubits | step_time_mean_ms |
|---|---|
| 10 | 175.03 |
| 12 | 202.87 |
| 14 | 238.17 |

Per `(adapter, seed)` sweep estimate at the 10-qubit reference: 4 LR candidates × 500 steps × 175.03 ms ≈ 350 s ≈ 5.8 min. Full matrix at that rate: 120 × 5.8 min ≈ 696 min ≈ 11.6 GPU-hours, plus the no-noise control. **Caveat:** the sweep file measures the 5000-budget 10-14 qubit `quantum` adapter; `real_run.py` default uses budget 300 with feature-map adapters capped at `n_qubits <= 6` (`experiment/models.py:_quantum_fm_dims`, models.py:797). FM-adapter timings are **unknown** and would be faster; measure them before finalizing the GPU budget. Wall time is not bit-identical across GPU runs (PREREGISTRATION_ADDENDUM_1.md:28) and is accepted.

## 4. Proposed file layout (new files only)

New files:

- `experiment/noise_eval.py` — `run_noise_eval(adapter_name, noise_type, strength, shots, seed, config, device, base=None) -> dict`. Reuses `experiment.train.load_base`, `experiment.train._build_trainable`, `experiment.train._eval_metrics` (train.py:152) and the injection points in `experiment/models.py` (section 1). Writes one JSON record per `(adapter, noise_type, strength, seed)` to `results/exp/noise/<adapter>_<noise_type>_s<strength>_seed<seed>.json`, never overwriting an existing file (same skip/resume convention as `real_run._write_record`, real_run.py:163-176). Record carries git SHA, config, seed, torch/CUDA/Python versions, hardware, wall time (PREREGISTRATION_ADDENDUM_1.md:28).
- `tests/test_noise_eval.py` — unit tests for the injection helpers: shot-count scaling toward the exact expectation as shots → ∞, depolarizing/readout strength bounds (`0 <= p <= 1`), deterministic output for fixed seed/RNG, and that the frozen base checksum is unchanged by a noise-eval call (base is never touched).

Existing files that would have to change: **none strictly required**. `noise_eval.py` imports from `experiment.train` and `experiment.models` without modifying them. Optionally (a choice, not a requirement) `experiment/train.py` could add a `noise` kwarg to `run`/`_eval_metrics` to reuse the training loop unchanged; do not do this unless the owner requests it, to keep the change small and reviewable (AGENTS.md rule 10). No changes to `experiment/PREREGISTRATION*.md`, `burgers/`, `agent/`, or `.github/`.

## 5. Risks and open questions for the owner

- `StatevectorSimulator` is pure-state (models.py:299). Exact depolarizing noise is a mixed-state channel and cannot be represented exactly; the Pauli-twirl approximation in section 1 is approximate and its bias is unknown.
- Finite shots add Monte Carlo variance. The interaction between shot count, seed count (10 preregistered), and the bootstrap decision rule (10,000 resamples over seeds, PREREGISTRATION_ADDENDUM_1.md:21) needs the owner to confirm the matrix is powered enough.
- GPU runs are not bit-identical across runs/machines (PREREGISTRATION_ADDENDUM_1.md:28); noise results may carry run-to-run variation unrelated to the noise model.
- Open: apply noise during training, at evaluation only, or both? The preregistered protocol trains on clean TARGET train data (PREREGISTRATION.md:66); injecting noise only at evaluation is the cleaner exploratory design.
- Open: fixed LR (e.g. 1e-3) vs re-run the validation LR sweep for every noise strength? Re-running multiplies GPU cost (section 3).
- Open: exact numeric strengths for shots/depolarizing/readout are not set in the repo; write `unknown` until the owner chooses them.
- Open: FM-adapter GPU timings are unknown (section 3); `models.py:_quantum_fm_dims` caps `n_qubits` at 6 (models.py:797) for speed, so measure before committing the budget.
- The frozen base checksum verification (`real_run.py:294-299`, `350-356`) must still hold: noise must not modify `base` parameters.

## 6. Statement on preregistered decision rule

Any result from these noise tests would be **exploratory** and **outside the preregistered decision rule**. The decision rule (positive iff both 95% bootstrap CIs for `D_classical` and `D_ablated` lie strictly below zero; otherwise a negative result) is fixed in `experiment/PREREGISTRATION.md:91-99` and `experiment/PREREGISTRATION_ADDENDUM_1.md:21`, and is computed only by the pinned analysis script, never by hand (PREREGISTRATION_ADDENDUM_1.md:21). No alternative metric, seed-dropping, optional stopping, or post-hoc subgroup — including any noise-conditioned subgroup — may change that decision.
