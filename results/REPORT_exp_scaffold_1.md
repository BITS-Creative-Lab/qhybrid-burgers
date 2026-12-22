# Experiment scaffold report (`exp-scaffold-1`)

- **Repository:** `prady4the4bady/qhybrid-burgers`
- **Branch:** `exp-scaffold-1` (from `main` at `8a87f4f`)
- **Date:** 22 December 2026 (local)
- **Scope:** build and verify a CPU/GPU scaffold for the frozen-base quantum vs. classical
  adapter experiment. Tiny 20-step smoke run only. **No full experiment was run, and no
  scientific claim is made.**

## What was built

All new code is under `experiment/`; new tests are in `tests/test_experiment.py`. Nothing
under `burgers/` or `tests/test_harness.py` was modified, and no harness guard was disabled.

| Path | Purpose |
|---|---|
| `experiment/PREREGISTRATION.md` | Hypothesis, data splits, matched parameter budget, primary metric, training protocol, and paired-bootstrap decision rule, written before any real run. |
| `experiment/data.py` | Generates `(u0, u(T))` pairs with the existing `burgers.run_burgers.burgers_batch` (`n = 128`, periodic, `t_end = 1.0`, `dt = 1e-3`), SOURCE `nu = 0.1` / TARGET `nu = 0.005`, fixed split seeds, `.npz` cache keyed by regime, split, grid, and size with JSON metadata validated on load. |
| `experiment/metrics.py` | Periodic gradient, shock mask (`|du/dx| > 50%` of the sample max, dilated 3 cells periodically), batch-pooled overall relative L2, shock-region relative L2, and non-shock relative L2. |
| `experiment/models.py` | FNO `BaseOperator` (width 44, 12 Fourier modes, 3 spectral blocks, 145,465 params); frozen-base adapters within 5% of the configured budget (default 5,000): `lora`, `fourier`, `mlp`, `quantum`; entanglement-ablated `quantum_ablated`; pure-PyTorch batched statevector simulator with angle encoding, layers of single-qubit rotations and a CNOT ring, Pauli-Z expectations, and memory pre-check against a fraction of free VRAM. |
| `experiment/train.py` | `pretrain_base`, `load_base`, `run(adapter_name, seed, config)`, `sweep_lr`, `smoke`, and CLI `python -m experiment.train` (`pretrain`, `run`, `sweep`, `smoke`). Trains only trainable adapter parameters (all base parameters for `full_finetune`), records parameter counts, checksums, wall time, losses, and all three metrics as JSON under `results/exp/`. |
| `experiment/benchmark_quantum.py` | Fresh-subprocess GPU memory and step-time benchmark for `quantum` at `n_qubits` 10, 12, 14. |
| `tests/test_experiment.py` | 24 tests covering defaults/budgets, simulator physics and gradients, metrics, data cache, determinism, frozen-base checks, sweep selection, and the two-seed smoke run. |

Preregistered real-run defaults (not executed): 500 steps, batch 16, Adam `lr = 1e-3`, seeds
`0..9`, equal 4-value learning-rate sweep `{1e-4, 3e-4, 1e-3, 3e-3}` selected on TARGET
validation shock-region error, primary metric = TARGET test shock-region relative L2,
paired bootstrap (10,000 resamples, RNG seed 2026) requiring both
`quantum - min(lora, fourier, mlp)` and `quantum - quantum_ablated` 95% CIs strictly below 0.

## Environment

- Windows, project `.venv`: Python 3.13.14, `torch 2.14.1+cu130`, `numpy 2.5.5`; `pytest`
  is not installed, so tests ran via `unittest`.
- GPU: `NVIDIA GeForce RTX 4060 Laptop GPU`, 8,187.5 MiB total VRAM, ~7,106 MiB free
  before model load, CUDA 13.0.

## Test results

Commands (from the repo root):

```text
.venv\Scripts\python.exe -m unittest tests.test_experiment -v
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

| Suite | Tests | Result | Time |
|---|---:|---|---:|
| `tests.test_experiment` (new) | 24 | 24 passed, 0 failed | 8.16 s |
| `tests.test_harness` (existing, untouched) | 20 | 18 passed, 2 skipped, 0 failed | — |
| **Full suite (`discover`)** | **44** | **42 passed, 2 skipped, 0 failed** | **25.07 s** |

The two skips are the pre-existing Linux-only `RLIMIT_AS` tests in `test_harness.py`
(`test_guard_prevents_crash_under_hard_limit`, `test_without_guard_oom_is_caught_not_crash`),
both skipped with `'RLIMIT_AS test is Linux-only'`. New tests run on CPU in the project venv.

### New experiment tests (24)

| Group | Tests |
|---|---|
| `DefaultsAndBudgets` (7) | preregistered defaults; adapter names; base operator size/shape; matched adapters within 5% of default budget; matched adapters within 5% of tiny budget; factor defaults; qubit bounds. |
| `SimulatorTests` (7) | Bell-state probabilities and Z correlations; norm preserved for entangling and ablated circuits; ablated entanglers give a product state (reduced-state purity); every quantum parameter receives nonzero gradient; ablated matches parameter count but not output; deterministic simulator; ablated vs. entangled outputs differ. |
| `MetricsTests` (5) | periodic gradient vs. analytic cosine; shock mask on synthetic step function; relative L2 and shock/non-shock mask on a synthetic step; constant reference gives NaN shock error; shape mismatch raises. |
| `DataTests` (1) | small split shapes, metadata, and `.npz` cache round-trip with metadata validation. |
| `TrainingTests` (4) | same-seed CPU determinism; frozen-base checksums and parameter counts in records; saved JSON matches returned record; 2 seeds × all 7 adapters × 20 steps finishes under 3 minutes. |
| `TrainingTests` (sweep) | `sweep_lr` selects by validation shock-region metric (1 test). |

## Adapter parameter counts (default configuration)

Budget = 5,000 trainable parameters; the five matched adapters (four classical/quantum plus
the ablated quantum control) are within 5% (4,750–5,250).

| Adapter | Trainable params | Difference from budget | Trainable scope |
|---|---:|---:|---|
| `lora` | 4,956 | −0.88% | adapter only |
| `fourier` | 5,005 | +0.10% | adapter only |
| `mlp` | 5,011 | +0.22% | adapter only |
| `quantum` | 5,001 | +0.02% | adapter only |
| `quantum_ablated` | 5,001 | +0.02% | adapter only |
| `no_adapter` | 0 | — | reference |
| `full_finetune` | 145,465 | — | all base params (reference, not matched) |

The base checkpoint has 145,465 parameters. In all smoke records for the six frozen-base
adapters, `base_unchanged = true` and before/after base checksums are identical
(`a9f2b89784ef3967557eb4d4e54cb3e7ffe594fa2d5db44707e2426c6d275ff0`). For `full_finetune` the
runner is a deep copy, so the original base checksum also stays unchanged and
`model_changed = true` records that the trained copy moved.

## GPU smoke run (scientifically meaningless)

Command: `.venv\Scripts\python.exe -m experiment.train --device cuda smoke --seeds 0 1 --smoke-steps 20 --subdir smoke`
(30.26 s total; 14 JSON files in `results/exp/smoke/`). Settings: TARGET data, 20 steps,
batch 16, Adam `lr = 1e-3`, weight decay 0, `budget = 5000`, `n_qubits = 10`, `layers = 2`,
default base checkpoint.

> **Warning:** These numbers come from a 20-step engineering smoke test with no learning-rate
> sweep, no convergence, and a single arbitrary learning rate. They are **scientifically
> meaningless** and must not be read as evidence for or against the hypothesis. They only
> show that every adapter trains, updates its own parameters, leaves the frozen base intact,
> and produces finite recorded metrics.

| Adapter | Seed | Trainable | Wall (s) | ms/step | Test shock rel-L2 | Test overall rel-L2 | Test non-shock rel-L2 | Val shock rel-L2 | Base unchanged |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `quantum` | 0 | 5,001 | 4.20 | 209.9 | 0.6295 | 0.3365 | 0.2513 | 0.6381 | true |
| `quantum` | 1 | 5,001 | 3.36 | 168.0 | 0.6282 | 0.3358 | 0.2507 | 0.6345 | true |
| `quantum_ablated` | 0 | 5,001 | 3.37 | 168.6 | 0.6296 | 0.3366 | 0.2515 | 0.6380 | true |
| `quantum_ablated` | 1 | 5,001 | 3.24 | 162.0 | 0.6283 | 0.3361 | 0.2513 | 0.6351 | true |
| `lora` | 0 | 4,956 | 0.31 | 15.4 | 0.5743 | 0.3086 | 0.2318 | 0.5639 | true |
| `lora` | 1 | 4,956 | 0.31 | 15.4 | 0.5763 | 0.3075 | 0.2292 | 0.5641 | true |
| `fourier` | 0 | 5,005 | 0.15 | 7.7 | 0.6293 | 0.3357 | 0.2501 | 0.6355 | true |
| `fourier` | 1 | 5,005 | 0.15 | 7.7 | 0.6295 | 0.3355 | 0.2497 | 0.6367 | true |
| `mlp` | 0 | 5,011 | 0.15 | 7.3 | 0.6286 | 0.3351 | 0.2495 | 0.6356 | true |
| `mlp` | 1 | 5,011 | 0.13 | 6.6 | 0.6288 | 0.3351 | 0.2495 | 0.6362 | true |
| `no_adapter` | 0 | 0 | 0.08 | 3.8 | 0.6285 | 0.3350 | 0.2494 | 0.6360 | true |
| `no_adapter` | 1 | 0 | 0.07 | 3.7 | 0.6285 | 0.3350 | 0.2494 | 0.6360 | true |
| `full_finetune` | 0 | 145,465 | 0.24 | 12.0 | 0.5761 | 0.3108 | 0.2344 | 0.5296 | true (copy changed) |
| `full_finetune` | 1 | 145,465 | 0.34 | 17.0 | 0.5570 | 0.3012 | 0.2278 | 0.5274 | true (copy changed) |

## Real-run data and base checkpoint artifacts

- `.npz` cache in `results/exp/cache/` (6 files): SOURCE and TARGET each for `train` (128),
  `val` (32), `test` (64), `n = 128`, split seeds 101/102/103 and 201/202/203. Sizes
  31,054–122,680 bytes.
- `results/exp/checkpoints/base_w44_m12_b3_s400_seed0.pt` (588,133 bytes): base pretrained on
  SOURCE for 400 steps, batch 16, Adam `lr = 1e-3`, seed 0. Final SOURCE validation metrics:
  relative L2 0.05724, shock 0.12012, non-shock 0.03986; `val_loss = 0.00170343`.

## GPU memory and step time for `quantum` at 10, 12, 14 qubits

Command: `.venv\Scripts\python.exe -m experiment.benchmark_quantum` (43.05 s; each qubit
count in a fresh subprocess; 3 warmup + 15 timed steps; default config: TARGET train split,
batch 16, width 44, 2 layers, budget 5,000). One step = forward + MSE loss + backward + Adam
step, matching `run`. Peak memory is from `torch.cuda.max_memory_allocated` /
`max_memory_reserved` after resetting stats post-warmup with base and data resident.
Full data: `results/exp/quantum_resource_sweep.json`.

| `n_qubits` | Adapter params | State bytes | Peak estimate (state × 4) | Peak allocated (MiB) | Δ allocated vs. baseline (MiB) | Peak reserved (MiB) | Step median (ms) | Step mean (ms) | Step min–max (ms) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | 5,001 | 131,072 | 524,288 | 22.28 | 21.58 | 28.0 | 173.3 | 175.0 | 161.6–189.7 |
| 12 | 5,003 | 524,288 | 2,097,152 | 37.83 | 37.12 | 44.0 | 202.7 | 202.9 | 194.6–210.0 |
| 14 | 4,995 | 2,097,152 | 8,388,608 | 111.93 | 111.22 | 130.0 | 239.0 | 238.2 | 225.9–245.4 |

Common conditions: baseline allocated ≈ 0.70 MiB; free VRAM 7,104 MiB at first simulator
call; `safety_fraction = 0.25`, giving a simulator safety budget of 1,862,270,976 bytes
(~1.86 GB). All three state/peak estimates are far below that budget (largest estimate
8.0 MiB at 14 qubits). Time grows sub-linearly in qubit count at these small widths because
the angle-encoding and readout linear layers and autograd overhead dominate the simulator
cost over 3–16k amplitudes.

## What was NOT tested or done

- **No real (non-smoke) training run.** The pre-registered protocol (500 steps, seeds 0..9,
  equal four-LR sweep per adapter on TARGET validation, final TARGET test evaluation) was not
  executed. No full-run metrics exist.
- **No statistical analysis.** The paired bootstrap (10,000 resamples, RNG seed 2026) and the
  two-CI success rule were not run, because no real seed results exist. Nothing in this
  report supports or refutes the hypothesis.
- **`sweep` CLI was not run end-to-end.** Only `sweep_lr` logic was unit-tested on the tiny
  CPU config. The `run` CLI was invoked only through `smoke` (which calls `run` with
  `steps = 20` and `subdir = "smoke"`).
- **Slow-adapter timing is smoke-only.** Classical adapters and `full_finetune` were timed
  only inside the 20-step smoke run; no isolated per-step benchmark was done for them.
- **Memory guard rejection path.** `_check_memory` is in place and the 10/12/14-qubit runs
  were measured against the 25% free-VRAM budget, but no test deliberately triggers the
  over-budget `MemoryError` rejection on GPU or CPU. Qubit bounds (2..14, including the
  default of 10 and max 14) are unit-tested.
- **No GPU determinism check.** Same-seed determinism is tested on CPU only, as specified.
- **Only one architecture/regime pair.** Width 44 / 12 modes / 3 blocks, SOURCE `nu = 0.1`
  → TARGET `nu = 0.005`, and the tiny unit-test config. No other widths, depths, budgets,
  viscosities, or grid sizes were explored.
- **No quantum noise or hardware runs.** The simulator is an ideal noiseless pure-state
  simulator; no shot noise, decoherence, or real quantum device was tested.
- **No LLM/Muse Glimmer experiment.** Out of scope for this scaffold.
- **Platform coverage.** The new tests were run in the Windows `.venv` only; WSL/Linux and
  macOS were not exercised for `tests/test_experiment.py`.
- **No claim of equal tuned performance.** `full_finetune` is an unmatched reference
  (145,465 trainable params), not one of the parameter-matched controls.

## Reproduce

```text
.venv\Scripts\python.exe -m unittest tests.test_experiment -v
.venv\Scripts\python.exe -m unittest discover -s tests -v
.venv\Scripts\python.exe -m experiment.train --device cuda pretrain
.venv\Scripts\python.exe -m experiment.train --device cuda smoke --seeds 0 1 --smoke-steps 20 --subdir smoke
.venv\Scripts\python.exe -m experiment.benchmark_quantum
```
