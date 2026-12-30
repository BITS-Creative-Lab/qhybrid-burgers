# Report: Addendum 2 noise-mitigation code and tests (worker: vaibhav-laptop)

Task: #147 — Implement Addendum 2 noise-mitigation code and tests, no real runs.
Branch: `task/147-vaibhav-laptop` (worked only on this branch; never touched `main`).

## 1. Commands run and outputs

- `git fetch origin prereg/addendum-2-noise-mitigation` — fetched the addendum branch (README of the addendum is in `experiment/PREREGISTRATION_ADDENDUM_2.md` on that branch; only its date line will change before merging).
- `git pull origin main` — branch was already up to date with `origin/main`.
- `python -m unittest discover tests` (baseline) → **195 tests, OK (skipped=2)**.
- Read the addendum and all governing/plumbing files:
  `experiment/PREREGISTRATION.md`, `experiment/PREREGISTRATION_ADDENDUM_1.md`,
  `docs/NOISE_TEST_PLAN.md`, `experiment/models.py`, `experiment/train.py`,
  `experiment/real_run.py`, `experiment/metrics.py`, `experiment/analyze.py`,
  `experiment/headroom.py`, `experiment/noise_channels.py`,
  `experiment/noise_eval.py`, `experiment/__init__.py`, `experiment/data.py`.
- Wrote 4 new files (see section 3). No existing file was edited, notably not
  `experiment/models.py`.
- `python -m unittest discover tests` (after) → **206 tests, OK (skipped=2)**.
- Smoke runs (20 steps, seed 0, output under `results/smoke/`, an engineering
  check only — not `results/exp/` and not `results/mitigation/`):
  - `python -m experiment.mitigation_run --arm A0 --seed 0 --steps 20 --out-dir results/smoke`
  - same for `--arm A1a`, `--arm A1b`, `--arm A2`, `--arm A3`.
  All five arms ran; every record reports `base_unchanged = True` and the base
  checksum equals the pinned value both before and after.
- `python -m experiment.mitigation_analyze --in-dir results/smoke --seeds 0 --allow-partial --out results/smoke/analysis.json` — the analysis script runs end-to-end (1 seed, labelled EXPLORATORY since < 10), reads `best_classical` from `results/exp/real/analysis.json`, computes Degradation/Gain/Margin per arm with the pinned 10,000-resample bootstrap (RNG 2026), and writes a JSON summary.

No real arm (A0/A1a/A1b/A2/A3) was run on the real data at 500 steps; nothing was written under `results/exp/`; nothing under `results/mitigation/` (the default output root) except via the explicit smoke override under `results/smoke/`. No hypothesis result is claimed.

## 2. Primary configuration (step 3)

Read from `experiment/models.py:_quantum_fm_dims(budget=300, width=44)`:

| Quantity | Value |
|---|---|
| `n_qubits` | 2 |
| variational layers | 13 |
| trainable parameter count | 300 |
| distance from budget 300 | 0 (exactly on budget) |

The Addendum 1 budget is 300 trainable parameters; `n_qubits` is capped at 6 for speed. The optimizer in `_quantum_fm_dims` selects `(n_qubits=2, layers=13)` because `2*(2*44+1+3*13)+44 = 300` exactly.

## 3. What was implemented (new files only)

### (a) `experiment/noise_mitigation.py`
- `StochasticPauliSimulator`: wraps the existing `StatevectorSimulator` from the outside (no edit to `experiment/models.py`) and injects the stochastic-Pauli depolarizing approximation after every gate layer at strength `p` (X/Y/Z each with prob `p/3`, identity otherwise), reusing `experiment.noise_channels.stochastic_depolarizing`. `p = 0` delegates directly to the wrapped simulator, so strength zero is exactly noiseless. Gradients flow through the wrapper, so it can be used inside the training forward pass (arms A1a/A1b).
- `RescalingSimulator`: wraps a simulator and multiplies the measured Z expectations by a scalar before the linear head (arm A3).
- `wrapped_sim` context manager: temporarily replaces `adapter.sim` and restores it (even on exception), so existing `forward` is used unchanged.
- `evaluate_shock_l2` / `evaluate_mean_r`: shock-region relative L2 on TARGET test/val at one `p_eval` or averaged over `R=5` fixed-seed noise draws (seeds derived from `(seed, p_eval, draw index)`).
- `primary_config` / `a2_config`: read and report the actual `(n_qubits, layers)` and trainable parameter count.
- `least_squares_rescaling`: the A3 per-`p_eval` least-squares factor `c = <z_noisy, z_noiseless> / <z_noisy, z_noisy>` computed on the TARGET validation split only (`a3_rescaling_factors`).
- helpers: `derive_noise_seed`, `p_tag`, base loading/checksum verification (pinned `e18705c8...`), record/checkpoint path helpers, save/load checkpoints (never overwrite).

### (b) `experiment/mitigation_run.py` — CLI
`python -m experiment.mitigation_run --arm <arm> --seed <seed> [--steps N] [--out-dir D] [--device D]`
Runs one `(arm, seed)` with the Addendum 2 settings:
- equal-budget LR sweep over `{1e-4, 3e-4, 1e-3, 3e-3}` selected on TARGET validation shock-region relative L2 (noise in the training forward pass at `p_train` for A1a/A1b);
- evaluates at `p_eval in {0, 1e-3, 3e-3, 1e-2, 5e-2}` with `R = 5` fixed-seed noise draws;
- persists trained weights (`results/<out-dir>/checkpoints/mitigation_<arm>_seed<seed>.pt`, never overwrites);
- writes one JSON record per `(arm, seed)` with git SHA, config, torch/CUDA/Python versions, hardware, wall time, base checksums before/after;
- resumes by skipping existing records, never overwrites;
- verifies the frozen base checkpoint checksum before and after (raises if it changes or mismatches the pinned hash);
- default output root `results/mitigation/` (never `results/exp/`).

Arms: A0 baseline (noise-free training), A1a (`p_train=1e-3`), A1b (`p_train=1e-2`), A2 (reduced depth), A3 (A0 weights + per-`p_eval` rescaling computed on TARGET validation).

### (c) `experiment/mitigation_analyze.py`
Reads the mitigation records and `results/exp/real/analysis.json` (classical best-of-three `best_classical` per seed — never recomputed by hand), and computes per arm:
- `Degradation(arm, seed) = E(arm, seed, 1e-2) - E(arm, seed, 0)`
- `Gain(arm, seed) = Degradation(arm, seed) - Degradation(A0, seed)`
- `Margin(arm, seed) = E(arm, seed, 1e-2) - best_classical(seed)`

Paired bootstrap (10,000 resamples over seeds, RNG seed 2026, 95% percentile CI) for the mean of `Gain` and `Margin` per arm, reusing the pinned `experiment.analyze.bootstrap_ci`. Writes a JSON summary. Descriptive only: no arm declared a success, none dropped, all reported.

### (d) `tests/test_noise_mitigation.py`
CPU-only unit tests: p = 0 equals the noiseless output (forward and metric); noise in training changes gradients while the base stays frozen; A2 builder parameter counts (tiny base and the real width-44 base); least-squares rescaling on a synthetic case (exact scale, identity, zero-energy guard); A3 rescaling-factor structure (p = 0 → factor 1.0); bootstrap on a toy example (deterministic, CI contains the mean, clearly-negative CI below zero); record resume/no-overwrite behaviour (same path returned, content and mtime unchanged).

## 4. Parameter counts of every arm (smoke, 20 steps, seed 0)

| Arm | `n_qubits` | layers | trainable params | `p_train` | notes |
|---|---|---|---|---|---|
| A0 | 2 | 13 | **300** | 0.0 | baseline |
| A1a | 2 | 13 | **300** | 1e-3 | noise-aware training |
| A1b | 2 | 13 | **300** | 1e-2 | noise-aware training |
| A2 | 2 | 12 | **294** | 0.0 | one fewer layer; 2.0% from 300, within 5% |
| A3 | 2 | 13 | **300** | 0.0 | reuses A0 weights |

A2: one fewer variational layer than the primary (13 → 12); `n_qubits` kept at 2, landing at 294 params (within 5% of 300). No arm required editing `experiment/models.py`; all five arms are implementable as written (noise via simulator wrapping, A2 via the existing builder with reduced layers, A3 via a Z-expectation rescaling wrapper). Nothing had to be stopped.

## 5. Test counts

| | Tests | Status | Skipped |
|---|---|---|---|
| Before (baseline) | 195 | OK | 2 |
| After (with `tests/test_noise_mitigation.py`) | 206 | OK | 2 |

11 new tests added, all passing. No existing test or source file was modified.

## 6. Not tested

Per the task, all real runs are **not tested** / not run:
- All 5 arms at 500 steps for seeds 0..9 on the real data (only the 20-step, seed-0 smoke engineering checks under `results/smoke/` were run).
- The full mitigation analysis over 10 seeds (only a 1-seed EXPLORATORY sanity check of `mitigation_analyze.py` was run).
- Any claim about error values, Degradation/Gain/Margin magnitudes, or the hypothesis (the smoke metrics are engineering checks only; no error values are reported or compared).
- Anything under `results/exp/` or `results/mitigation/` at real scale.

## 7. Environment

- torch 2.14.1+cu130, CUDA 13.0 (GPU available), Python 3.12.10, Windows 11
- GPU: NVIDIA GeForce RTX 5050 Laptop GPU
- Frozen base checkpoint `results/exp/checkpoints/base_w44_m12_b3_s1200_seed0.pt`, sha256 `e18705c8227f272a8c595486ae6515f5eb28cf340c7ddc912f72bd01190109a4` — verified matching the pinned value before and after every run.
