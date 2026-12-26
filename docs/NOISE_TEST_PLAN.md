# Noise test plan — design note

**Task #69.** Weeks 12-15 of `docs/schedule.md` are "Noise tests, error-budget and hardware specification, final report". This note is the design for the noise-test portion only: no training, no GPU use, no code changes, and no claims about results. Any noise result would be exploratory and outside the preregistered decision rule (see Section 6).

## Source material read

- `experiment/models.py` — `StatevectorSimulator` (line 299), `StatevectorSimulator.run` (line 383), `StatevectorSimulator.z_expectations` (line 429), `QuantumAdapter.forward` (line 523), `_QuantumFeatureMapBase.forward` (line 737).
- `experiment/train.py` — `run` (line 318), `_eval_metrics` (line 152).
- `experiment/real_run.py` — `run_adapter` (line 201), `_write_record` (line 163), `sweep_lr_instrumented` call with `save=False`.
- `experiment/metrics.py` — `all_errors` (line 91), `shock_mask` (line 41), `relative_l2` (line 64).
- `experiment/PREREGISTRATION.md` — primary metric definition (lines 51-62), seeds and splits.
- `experiment/PREREGISTRATION_ADDENDUM_1.md` — feature-map adapters replace the originals for the decision rule, budget 300, seeds 0..9, `n_qubits` capped at 6 for speed.
- `results/exp/quantum_resource_sweep_prady-laptop.json` and `results/exp/quantum_resource_sweep.json` — per-step timing on the RTX 4060 Laptop GPU.

## 1. Where in the simulator each noise type could be injected

The simulator is `experiment/models.py:StatevectorSimulator`, a pure-torch batched statevector simulator (`experiment/models.py:299`). Two call sites use it:

- `experiment/models.py:QuantumAdapter.forward` (line 523): `self.sim.run(angles, self.rotations)` → `self.sim.z_expectations(state)` → linear head.
- `experiment/models.py:_QuantumFeatureMapBase.forward` (line 737): same `sim.run` / `z_expectations` pattern, pointwise over grid points. This is the adapter actually used in the preregistered decision rule (addendum §1).

Injection points:

1. **Finite measurement shots.** `StatevectorSimulator.z_expectations` (`experiment/models.py:429`) computes exact probabilities `probs = state.real ** 2 + state.imag ** 2` and the exact Pauli-Z expectation `probs @ signs.t()`. Finite shots would replace the exact expectation with an empirical one: draw `shots` bitstrings per batch element from `probs` (categorical/multinomial over `2**n` outcomes), then average `signs` over the sampled bitstrings. Injection point: inside `z_expectations`, after `probs` is computed and before the matmul. Batched over the simulator batch dimension, sampled independently per batch element.

2. **Depolarizing noise after each gate layer.** `StatevectorSimulator.run` (`experiment/models.py:383`) applies, per layer, a combined RZ→RX→RY 2x2 gate per qubit (`experiment/models.py:404-412`) followed by a ring of CNOTs (`experiment/models.py:413-415`). A true depolarizing channel ρ → (1-p)ρ + p·I/2^n turns the pure statevector into a mixed state (density matrix, 2^(2n) memory), which this simulator does not represent. The practical injection point is inside the layer loop in `run`, after each combined gate and/or after the CNOT ring, applying a stochastic Pauli error (X/Y/Z each with prob p/3, identity otherwise) per qubit — an approximation of depolarizing that stays in the pure-statevector representation. `entangle=False` (the ablated control, `experiment/models.py:413`) would still receive the same noise placement so the comparison is fair.

3. **Readout error.** `StatevectorSimulator.z_expectations` (`experiment/models.py:429`), after computing `probs` and before forming the expectation: flip each measured bit independently with probability p_readout (equivalently, mix each outcome's sign with its negation). This is distinct from shot noise: readout error is a systematic bit-flip bias, shot noise is sampling variance. Both can be combined (noisy probs → sampled bitstrings).

Noise should be applied at **evaluation time on frozen, already-trained adapter weights**, not during training, so the noise tests isolate noise robustness rather than re-train under noise. Whether noise should also appear in training is an open question (Section 5).

## 2. Does real_run.py save the trained adapter weights?

**No.** `experiment/real_run.py:run_adapter` (line 201) calls `experiment.headroom.sweep_lr_instrumented(adapter_name, seed, config, lrs=LEARNING_LRS, base=base, save=False, subdir="")` and builds a record dict containing only metrics, wall time, parameter count, and base checksums (`experiment/real_run.py:_adapter_record`, line 136). `experiment/real_run.py:_write_record` (line 163) serializes that record to JSON only (`real_<adapter>_seed<seed>.json`). There is no `torch.save(adapter.state_dict(), ...)` anywhere in `experiment/real_run.py`, and no checkpoint directory for adapters.

**What would be needed** (design only, not implemented): persist the trained adapter's `state_dict` after the best-LR run is selected, e.g. `torch.save(adapter.state_dict(), path)` in `run_adapter` (or in the sweep's best row) under a new directory such as `results/exp/real/checkpoints/real_<adapter>_seed<seed>.pt`, with a filename convention matching the JSON records. The noise eval would then load base + adapter weights before applying noise. This is future work; the noise plan itself does not implement it.

## 3. Proposed test matrix

**Axes:** noise type × strength × seed, evaluated on the preregistered metric.

- **Adapters:** `quantum_fm` (primary, per addendum §1) and `quantum_ablated_fm` (control). Original `quantum`/`quantum_ablated` could be added as secondary but are not in the decision rule.
- **Metric:** shock-region relative L2 on TARGET test, computed by `experiment/metrics.py:all_errors` → key `"shock_relative_l2"`; the mask comes from `experiment/metrics.py:shock_mask` (gradient threshold 0.5 × max, dilate 3, periodic) as fixed in `experiment/PREREGISTRATION.md:51-62`. Test data is used once, never for tuning.
- **Seeds:** 0..9 (preregistered, addendum §"Unchanged").
- **Noise strengths (proposal):**
  - Finite shots: {64, 256, 1024, 4096} (exact = ∞ shots as baseline).
  - Depolarizing p after each gate layer: {0, 1e-3, 1e-2, 5e-2}.
  - Readout p: {0, 1e-3, 1e-2, 5e-2}.
- **Conditions:** 3 noise types × 4 strengths × 10 seeds × 2 adapters = 240 evaluation records, plus a noiseless baseline per (seed, adapter). Baseline strength 0 is shared across types.

**GPU-time estimate.** From `results/exp/quantum_resource_sweep_prady-laptop.json` (NVIDIA GeForce RTX 4060 Laptop GPU, 8187.5 MiB VRAM, torch 2.6.0+cu124, cuda 12.4): the `n_qubits=10, layers=2, batch_size=16` row reports `step_time_mean_ms = 51.93` and `wall_time_per_step_ms = 51.95`. A 500-step adapter training run therefore takes ≈ 500 × 51.95 ms ≈ **26 s** on that GPU; the 4-point LR sweep ≈ **104 s** per (adapter, seed). These numbers are for the original adapters at budget 5000 (`n_qubits` 10-14). The addendum's noise tests target `quantum_fm` at budget 300 with `n_qubits ≤ 6` (`experiment/PREREGISTRATION_ADDENDUM_1.md`; `experiment/models.py:_quantum_fm_dims` caps `n_qubits` at 6 for speed), so per-step time for that config is **unknown** — it is not in either `quantum_resource_sweep*.json` file. Evaluation is a single forward pass on the 64-sample TARGET test split (`eval_batch=64`, one batch), i.e. far less than one training step; shot/depolarizing/readout post-processing adds small CPU/GPU overhead per condition.

Rough envelope (estimates only, using the 10-qubit original-adapter timing above): one 500-step run ≈ 26 s; one (adapter, seed) 4-LR sweep ≈ 104 s; 2 adapters × 10 seeds = 20 sweeps ≈ 2,080 s ≈ 35 min. Evaluating the 240 noise conditions is one forward pass each, seconds in total. That fits in a single GPU session on the RTX 4060 Laptop, but the feature-map-config per-step time must be measured before a firm budget. Numbers from `results/exp/quantum_resource_sweep_vaibhav-laptop.json` (the other worker's machine) were not used; they describe different hardware.

If `quantum_resource_sweep*.json` files did not exist, all GPU-time figures above would be `unknown`.

## 4. Proposed file layout (new files only)

New files:

- `experiment/noise_eval.py` — harness: load frozen base + trained adapter weights, run `forward_with_adapter` with a noise config, compute `shock_relative_l2` on TARGET test via `experiment/metrics.py:all_errors`, write one JSON record per (adapter, seed, noise type, strength). CLI mirrors `experiment/real_run.py` (resume by skipping existing records, never overwrite).
- `experiment/noise_channels.py` — noise primitives applied to simulator outputs: shot sampling in `z_expectations`-style, stochastic Pauli depolarizing after a layer, readout bit-flip. Keeps `experiment/models.py` untouched in the MVP by wrapping noise around simulator calls.
- `tests/test_noise_eval.py` — unit tests: deterministic shot counts bound the Monte-Carlo error; depolarizing p=0 and p=1 behave as identity/maximally mixed limit (within statevector approximation); readout p=0 is unchanged; invalid strengths raise.
- `results/noise/` — output directory for noise JSON records (new directory, no existing file touched).

Existing files that would have to change: **none strictly required** for the MVP if noise wraps the simulator externally. Optional first-class integration would add noise parameters to `experiment/models.py:StatevectorSimulator.run` and `experiment/models.py:StatevectorSimulator.z_expectations`. `experiment/real_run.py` would need a change only if it were also made to persist trained adapter weights (Section 2) — not part of this plan. No changes to `experiment/PREREGISTRATION.md`, `experiment/PREREGISTRATION_ADDENDUM_1.md`, `burgers/`, `agent/`, or `.github/`.

## 5. Risks and open questions for the owner

- `StatevectorSimulator` is a pure statevector simulator (`experiment/models.py:299`). Exact depolarizing noise needs a density matrix (2^(2n) memory, prohibitive past small `n_qubits`); the stochastic-Pauli approximation in `run`'s layer loop is approximate, not a true channel. Decide whether the approximation is acceptable or whether density-matrix simulation is required.
- Shot noise is sampling variance: low shot counts give noisy estimates of `shock_relative_l2`. Decide shots per condition and whether to average repeated shots.
- Readout error and shot noise are confounded at low shots; consider reporting them separately and in combination.
- Noise at evaluation only, on frozen weights. Open: should noise also be injected during adapter training (noise-aware training)? That would change the training protocol and is outside the preregistered protocol.
- `real_run.py` does not save adapter weights (Section 2), so noise eval has no trained weights to load yet. Weight persistence must land before noise tests can run.
- GPU nondeterminism is accepted per the addendum ("GPU runs are not bit-identical across runs"); it compounds with shot noise, so noise results should be reported with variance across seeds, not point estimates.
- The addendum caps feature-map `n_qubits` at 6; the sweep JSONs only cover `n_qubits` 10-14 at budget 5000. Per-step time and VRAM for the actual noise-test config are unknown until measured.
- Decide which adapter(s) get noise-tested: `quantum_fm` only, or also `quantum_ablated_fm` and the original `quantum` for contrast.

## 6. Statement on the decision rule

Any result from these noise tests is **exploratory** and is **outside the preregistered decision rule**. The decision rule in `experiment/PREREGISTRATION.md` (paired bootstrap 95% CIs on `D_classical` and `D_ablated`, computed by the pinned `experiment/analyze.py`, success iff both CIs lie strictly below zero) concerns the noiseless shock-region relative L2 on TARGET test for seeds 0..9. Noise results do not enter it and cannot change a go/no-go. They are reported separately, with numbers and what was not tested, and never as evidence for or against the primary hypothesis.
