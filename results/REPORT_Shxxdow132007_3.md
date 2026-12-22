# Experiment Scaffold Verification (Run 3) — `Shxxdow132007`

- **Repository:** `prady4the4bady/qhybrid-burgers` (private)
- **Account used:** `Shxxdow132007` only
- **Branch:** `test-Shxxdow132007-3`, based on `exp-scaffold-1` at `74b346f` ("Add experiment scaffold: frozen FNO base, matched adapters, statevector simulator, tests, smoke and GPU resource sweep")
- **Date:** 22 December 2026 (local)
- **Machine:** `Vaibhav` — Windows 11 laptop, 16 GB RAM, NVIDIA GeForce RTX 5050 Laptop GPU (8 GB VRAM)
- **Environment:** existing `.venv` reused; Chrome and WhatsApp closed before runs; same external safety monitor as Run 1/2

No source, test, or `experiment/PREREGISTRATION.md` was modified. No full experiment was run.

---

## 0. Results at a glance

| Item | Result |
|---|---|
| **PyTorch / CUDA** | torch **2.12.0.dev20260408+cu128**, CUDA 12.8, `torch.cuda.is_available()` = `True`, device capability (12, 0) |
| **Unit tests** | **44 tests, 42 passed, 2 skipped** (Linux-only HardLimit) |
| **Test_experiment (24 tests)** | All 24 passed — details in §1 |
| **GPU smoke (20 steps, seeds 0,1, 7 adapters)** | Completed; all metrics recorded, base checksums unchanged |
| **Smoke vs. reference (exp-scaffold-1 report)** | Max absolute difference in shock-region rel-L2: **0.000049** (all < 0.01, well within expected GPU variance) |
| **GPU determinism (quantum, seed 0)** | Not bit-identical; max abs diff: **9×10⁻¹⁰** (shock), **9×10⁻¹⁰** (overall), **1×10⁻⁹** (nonshock), **4×10⁻¹⁰** (val shock); train loss curves differ at float level |
| **GPU determinism (lora, seed 0)** | Not bit-identical; max abs diff: **3.2×10⁻⁷** (shock), **2.0×10⁻⁷** (overall), **1.7×10⁻⁷** (nonshock), **6.6×10⁻⁷** (val shock); train loss curves differ |
| **Quantum resources (10, 12, 14 qubits)** | Fresh subprocess each; peak torch allocated: **70 / 86 / 160 MiB**, reserved: **72 / 88 / 174 MiB**, median step: **45 / 55 / 66 ms** |
| **Base-model checksum** | Identical `a9f2b89784ef3967557eb4d4e54cb3e7ffe594fa2d5db44707e2426c6d275ff0` across all 14 smoke runs + 4 determinism runs |
| **Safety monitor** | **0 kills**, 0 telemetry failures; peak temp **51 °C**, peak VRAM **18.6%**, min free RAM **30%** |
| **Driver / glitch check** | **0** display-driver events in System log, **0** Python crash events |

---

## 1. Setup and environment

### 1.1 Host specifications

| Item | Value |
|---|---|
| Hostname | `Vaibhav` |
| OS | `Windows-11-10.0.26300-SP0` (Windows 11, x64) |
| CPU | Intel Core i7-14650HX (`Intel64 Family 6 Model 183 Stepping 1, GenuineIntel`), 16 cores / 24 threads |
| RAM total | 16,783,052,800 bytes (~15.63 GiB) |
| GPU | 1 × NVIDIA GeForce RTX 5050 Laptop GPU (WDDM, Compute Capability 12.0 / sm_120) |
| GPU total VRAM | 8,546,942,976 bytes (8151 MiB) |
| NVIDIA driver | 591.91; CUDA driver 13010 (13.1) |
| Python | 3.12.10 (existing `.venv`) |

### 1.2 Python packages (reused `.venv`, PyTorch added)

| Package | Version |
|---|---|
| torch | **2.12.0.dev20260408+cu128** (nightly, CUDA 12.8) |
| torchvision | 0.27.0.dev20260407+cu128 |
| torchaudio | 2.11.0.dev20260407+cu128 |
| numpy | 2.5.5 |
| psutil | 7.2.2 |
| cupy-cuda13x | 14.3.0 |
| nvidia-ml-py (monitor only) | 13.620.70 |

PyTorch installation:

```text
torch 2.12.0.dev20260408+cu128
cuda available True
cuda version 12.8
device NVIDIA GeForce RTX 5050 Laptop GPU
capability (12, 0)
```

### 1.3 GPU cleanup before runs

Chrome (all processes) and WhatsApp were terminated. Pre-run GPU state:
8151 MiB total, 6933–6953 MiB free, 958–978 MiB used, 44–46 °C.

### 1.4 External safety monitor

Same script as Run 1/2 (`results/runs/guard_monitor.py`, 0.25 s NVML + psutil
sampling). Kill thresholds: free RAM < 15 %, GPU temp ≥ 85 °C, VRAM used > 97 %,
wall time > 480 s. Wrapped every run below. **Never fired; 0 telemetry failures.**

---

## 2. Unit test suite

Command (from repo root):

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Result (`results/runs/tests.log`):

```text
Ran 44 tests in 10.850s

OK (skipped=2)
```

**44 tests discovered, 42 passed, 2 skipped, 0 failed.** The two skips are the
pre-existing Linux-only `HardLimit` `RLIMIT_AS` tests in `test_harness.py`.

### 2.1 `tests.test_experiment` (24 new tests) — all passed

| Group | Test | Purpose |
|---|---|---|
| `DefaultsAndBudgets` | `test_preregistered_defaults` | Preregistered config values are present |
| | `test_adapter_names` | All 7 adapter names are registered |
| | `test_base_operator_size_and_shape` | Base FNO has expected param count/shape |
| | `test_matched_adapters_within_five_percent_of_default_budget` | 5 matched adapters within 5% of 5000 budget |
| | `test_matched_adapters_within_five_percent_of_tiny_budget` | Same check with tiny budget (100) |
| | `test_factor_defaults` | Factor defaults are present |
| | `test_qubit_bounds` | Qubit bounds (2–14) respected |
| `SimulatorTests` | `test_bell_state_probs_and_correlations` | Bell state probabilities and Z correlations correct |
| | `test_norm_preserved_for_entangling_and_ablated_circuits` | Norm preserved for both circuits |
| | `test_ablated_entanglers_give_product_state` | Ablated circuit gives product state (purity check) |
| | `test_ablated_matches_count_but_not_output` | Ablated matches param count but outputs differ |
| | `test_gradients_flow_to_every_quantum_parameter` | Every quantum parameter gets non-zero gradient |
| | `test_simulator_is_deterministic` | Same seed gives identical results on CPU |
| | `test_ablated_vs_entangled_outputs_differ` | Ablated and entangled outputs differ |
| `MetricsTests` | `test_periodic_gradient_matches_cosine_on_sine` | Periodic gradient matches analytic cosine |
| | `test_shock_mask_on_synthetic_step_function` | Shock mask identifies step correctly |
| | `test_relative_l2_on_synthetic_step_and_mask` | Relative L2 and masks work on synthetic step |
| | `test_constant_reference_has_nan_shock_error` | Constant reference produces NaN shock error |
| | `test_shape_mismatch_raises` | Shape mismatch raises error |
| `DataTests` | `test_small_split_shapes_metadata_and_cache` | Small split shapes, metadata, `.npz` cache round-trip |
| `TrainingTests` | `test_determinism_same_seed_on_cpu` | Same-seed CPU determinism |
| | `test_records_base_unchanged_and_param_counts` | Frozen-base checksums and param counts in records |
| | `test_saved_json_matches_record` | Saved JSON matches returned record |
| | `test_smoke_two_seeds_all_adapters_under_three_minutes` | 2 seeds × 7 adapters × 20 steps completes under 3 min |
| | `test_sweep_lr_selects_on_validation_shock_metric` | `sweep_lr` selects by validation shock-region metric |

---

## 3. GPU smoke run (20 steps, seeds 0 & 1, all 7 adapters)

Command:

```powershell
.\.venv\Scripts\python.exe -m experiment.train --device cuda smoke --seeds 0 1 --smoke-steps 20 --subdir smoke
```

Wrapped by the external monitor. Completed successfully (exit 0, 8.5 s, peak VRAM
1441.5 MiB / 8151 MiB = 17.69 %, peak temp 47 °C).

### 3.1 Results table

| Adapter | Seed | Shock rel-L2 | Overall rel-L2 | Non-shock rel-L2 | Val shock rel-L2 | Trainable | Wall (s) | ms/step | Base unchanged |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| quantum | 0 | **0.629476** | 0.336479 | 0.251305 | 0.638121 | 5001 | 1.45 | 72.4 | True |
| quantum | 1 | **0.628226** | 0.335753 | 0.250713 | 0.634507 | 5001 | 0.90 | 44.9 | True |
| quantum_ablated | 0 | **0.629576** | 0.336613 | 0.251471 | 0.637979 | 5001 | 0.93 | 46.4 | True |
| quantum_ablated | 1 | **0.628267** | 0.336127 | 0.251285 | 0.635121 | 5001 | 0.93 | 46.3 | True |
| lora | 0 | **0.574337** | 0.308608 | 0.231810 | 0.563907 | 4956 | 0.11 | 5.4 | True |
| lora | 1 | **0.576292** | 0.307479 | 0.229171 | 0.564104 | 4956 | 0.09 | 4.3 | True |
| fourier | 0 | **0.629337** | 0.335684 | 0.250112 | 0.635511 | 5005 | 0.04 | 2.2 | True |
| fourier | 1 | **0.629488** | 0.335482 | 0.249726 | 0.636722 | 5005 | 0.04 | 2.2 | True |
| mlp | 0 | **0.628609** | 0.335064 | 0.249457 | 0.635583 | 5011 | 0.04 | 2.1 | True |
| mlp | 1 | **0.628751** | 0.335102 | 0.249453 | 0.636199 | 5011 | 0.04 | 2.1 | True |
| no_adapter | 0 | **0.628523** | 0.335022 | 0.249428 | 0.635996 | 0 | 0.02 | 1.1 | True |
| no_adapter | 1 | **0.628523** | 0.335022 | 0.249428 | 0.635996 | 0 | 0.02 | 1.1 | True |
| full_finetune | 0 | **0.576130** | 0.310781 | 0.234424 | 0.529611 | 145465 | 0.07 | 3.4 | True |
| full_finetune | 1 | **0.557003** | 0.301232 | 0.227839 | 0.527392 | 145465 | 0.07 | 3.5 | True |

All 14 runs: `base_unchanged = true`, identical base checksum
`a9f2b89784ef3967557eb4d4e54cb3e7ffe594fa2d5db44707e2426c6d275ff0`.

---

## 4. Comparison with `REPORT_exp_scaffold_1.md` reference

Reference values (shock rel-L2) from the scaffold report (RTX 4060, torch 2.14.1+cu130):

| Adapter | seed 0 ref | seed 1 ref |
|---|---:|---:|
| quantum | 0.6295 | 0.6282 |
| quantum_ablated | 0.6296 | 0.6283 |
| lora | 0.5743 | 0.5763 |
| fourier | 0.6293 | 0.6295 |
| mlp | 0.6286 | 0.6288 |
| no_adapter | 0.6285 | 0.6285 |
| full_finetune | 0.5761 | 0.5570 |

### 4.2 Absolute differences

| Adapter | Seed | Got | Reference | |Diff| | Flag (>0.01) |
|---|---:|---:|---:|---:|---|
| quantum | 0 | 0.629476 | 0.6295 | **0.000024** | |
| quantum | 1 | 0.628226 | 0.6282 | **0.000026** | |
| quantum_ablated | 0 | 0.629576 | 0.6296 | **0.000024** | |
| quantum_ablated | 1 | 0.628267 | 0.6283 | **0.000033** | |
| lora | 0 | 0.574337 | 0.5743 | **0.000037** | |
| lora | 1 | 0.576292 | 0.5763 | **0.000008** | |
| fourier | 0 | 0.629337 | 0.6293 | **0.000037** | |
| fourier | 1 | 0.629488 | 0.6295 | **0.000012** | |
| mlp | 0 | 0.628609 | 0.6286 | **0.000009** | |
| mlp | 1 | 0.628751 | 0.6288 | **0.000049** | |
| no_adapter | 0 | 0.628523 | 0.6285 | **0.000023** | |
| no_adapter | 1 | 0.628523 | 0.6285 | **0.000023** | |
| full_finetune | 0 | 0.576130 | 0.5761 | **0.000030** | |
| full_finetune | 1 | 0.557003 | 0.5570 | **0.000003** | |

**No difference exceeds 0.01.** Maximum absolute difference is **0.000049** (mlp
seed 1). Differences are consistent with cross-GPU variance (RTX 5050 vs RTX
4060, different PyTorch/CUDA versions).

---

## 5. GPU determinism (same seed, same adapter, fresh subprocess)

Ran `experiment.train run --adapter <name> --seed 0 --steps 20` twice for
`quantum` and `lora`, each in a fresh subprocess under the monitor.

### 5.1 `quantum` seed 0 — two runs

| Metric | Run A | Run B | |A − B| |
|---|---:|---:|---:|
| test shock rel-L2 | 0.6294758945 | 0.6294758936 | **9×10⁻¹⁰** |
| test overall rel-L2 | 0.3364792564 | 0.3364792555 | **9×10⁻¹⁰** |
| test non-shock rel-L2 | 0.2513045177 | 0.2513045167 | **1×10⁻⁹** |
| val shock rel-L2 | 0.6381214345 | 0.6381214340 | **4×10⁻¹⁰** |
| train_loss_curve | 20 values | 20 values | **Not equal** (differs at ~1e-7) |

**Bit-identical?** No. Final metrics agree to ~10 decimal places; train loss
curves differ at the 7th decimal due to GPU floating-point non-associativity
(atomic add order, cuDNN autotune, etc.).

### 5.2 `lora` seed 0 — two runs

| Metric | Run A | Run B | |A − B| |
|---|---:|---:|---:|
| test shock rel-L2 | 0.5743375826 | 0.5743379067 | **3.2×10⁻⁷** |
| test overall rel-L2 | 0.3086079366 | 0.3086081335 | **2.0×10⁻⁷** |
| test non-shock rel-L2 | 0.2318092966 | 0.2318094632 | **1.7×10⁻⁷** |
| val shock rel-L2 | 0.5639053541 | 0.5639060187 | **6.6×10⁻⁷** |
| train_loss_curve | 20 values | 20 values | **Not equal** (differs at ~1e-7) |

**Bit-identical?** No. Differences ~10⁻⁷, expected for classical adapters on GPU
without `torch.use_deterministic_algorithms()`.

---

## 6. Quantum resource sweep (fresh subprocess per qubit count)

Command:

```powershell
.\.venv\Scripts\python.exe -m experiment.benchmark_quantum
```

Each qubit count runs in a fresh subprocess on the default config (TARGET train
split, batch 16, width 44, 2 layers, budget 5000). 3 warmup + 15 timed steps.
Peak memory from `torch.cuda.max_memory_allocated` / `max_memory_reserved` after
resetting stats post-warmup with base and data resident. Safety budget = 25% of
free VRAM at first simulator call.

| `n_qubits` | Adapter params | State bytes | Peak estimate | Safety budget (MiB) | Torch peak allocated (MiB) | Torch Δ allocated (MiB) | Torch peak reserved (MiB) | Step median (ms) | Step mean (ms) | Step min–max (ms) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | 5001 | 131,072 | 524,288 | 1,765 | **70.03** | **69.33** | 72.0 | **45.3** | 45.3 | 41.6–49.9 |
| 12 | 5003 | 524,288 | 2,097,152 | 1,765 | **85.58** | **84.87** | 88.0 | **55.0** | 54.7 | 51.1–58.7 |
| 14 | 4995 | 2,097,152 | 8,388,608 | 1,765 | **159.68** | **158.97** | 174.0 | **65.7** | 65.4 | 59.6–70.7 |

**External monitor peak VRAM (NVML):** 1519.5 MiB / 8151 MiB = **18.64 %** (includes
baseline ~1.28 GiB + all subprocesses). All state/peak estimates far below the
safety budget (max 8.0 MiB at 14 qubits vs 1765 MiB budget). Step time grows
sub-linearly because angle-encoding/readout linear layers and autograd overhead
dominate the simulator cost at these small widths.

---

## 7. Base-model checksum verification

The base checkpoint `results/exp/checkpoints/base_w44_m12_b3_s400_seed0.pt`
has SHA-256:

```
a9f2b89784ef3967557eb4d4e54cb3e7ffe594fa2d5db44707e2426c6d275ff0
```

This checksum was **identical before and after every adapter run** (14 smoke
runs + 4 determinism runs = 18 checks). All records report `base_unchanged =
true`. For `full_finetune`, a deep copy is trained so the original base is
unchanged.

---

## 8. Stop-condition audit

| Check | Result |
|---|---|
| Monitor kills (free RAM < 15 %, temp ≥ 85 °C, VRAM > 97 %, > 8 min) | **None** in any run. Lowest free RAM 30.12 %, highest temp 51 °C, highest VRAM 18.64 %, longest run 14.3 s |
| Display glitch / driver reset | **No evidence.** Windows System log for 2-hour window: **0** matching nvlddmkm / Display / Event ID 4101 / "stopped responding" / "display driver" / TDR; Application log: **0** Python crash events |
| Step > 5× previous | **Not applicable** — smoke/bench runs do not have a 1-qubit ramp; no step-time progression to check |
| Process exit codes | 0 for all wrapped runs (14 smoke + 4 determinism + 1 benchmark + 1 test suite = 20 runs) |
| Harness guards disabled / source or tests edited? | **No** — only `results/` files added |

---

## 9. What was NOT tested

- **No full experiment.** The pre-registered protocol (500 steps, seeds 0..9, equal
  4-LR sweep per adapter on TARGET validation, final TARGET test evaluation,
  paired bootstrap with 10,000 resamples, seed 2026) was not executed.
- **No statistical analysis.** No paired bootstrap, no confidence intervals,
  no decision rule evaluation. Nothing supports or refutes the hypothesis.
- **No GPU determinism with `torch.use_deterministic_algorithms()`.** Only
  default CUDA behavior was tested.
- **No memory guard rejection path.** The 25% free-VRAM safety budget was never
  exceeded; no test triggers the over-budget `MemoryError`.
- **No CPU-only experiment path.** All runs used `--device cuda`.
- **No other architectures/regimes.** Width 44 / 12 modes / 3 blocks, SOURCE
  `nu=0.1` / TARGET `nu=0.005`, `n=128`, batch 16. No other widths, budgets,
  viscosities, or grid sizes.
- **No quantum noise / hardware runs.** Pure-state simulator only.
- **Platform coverage.** Tests and runs on Windows only; WSL/Linux/macOS not
  tested.
- **No `sweep` CLI end-to-end.** Only `sweep_lr` unit test executed.
- **No `full_finetune` matched to budget.** It is an unmatched reference
  (145,465 trainable params).

---

## 10. Evidence files

All paths relative to repo root:

- `results/REPORT_Shxxdow132007_3.md` — this report
- `results/runs/tests.log` — verbose unittest output (44 tests)
- `results/runs/smoke.log`, `.summary.json` — GPU smoke run monitor log/summary
- `results/exp/smoke/*_seed{0,1}_steps20.json` — 14 smoke result files
- `results/runs/det_quantum_0_a.*`, `det_quantum_0_b.*`, `det_lora_0_a.*`, `det_lora_0_b.*` — determinism run logs/summaries
- `results/runs/quantum_seed0_a.json`, `quantum_seed0_b.json`, `lora_seed0_a.json`, `lora_seed0_b.json` — copied determinism results
- `results/exp/quantum_resource_sweep.json` — benchmark output
- `results/runs/quantum_bench.*` — benchmark monitor log/summary
- `results/runs/guard_monitor.py` — external safety monitor script

---

## 11. Fixes required

**None.** The scaffold runs correctly on this RTX 5050 machine with PyTorch
2.12.0.dev+cu128. All 44 tests pass, smoke completes with expected metrics
(matching the reference within 5×10⁻⁵), base checksums stay identical, quantum
resource sweep produces sensible numbers, and GPU determinism behaves as
expected (non-bit-identical but highly reproducible). No source, test, or
preregistration file was modified; no guard was disabled.
