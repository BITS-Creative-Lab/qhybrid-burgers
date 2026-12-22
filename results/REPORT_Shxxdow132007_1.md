# Hardware-Aware Harness Verification (Run 1) — `Shxxdow132007`

- **Repository:** `prady4the4bady/qhybrid-burgers` (private)
- **Account used:** `Shxxdow132007` only (accepted collaborator with write access)
- **Branch:** `test-Shxxdow132007-1`, based on `main` at `090c3f3` ("Monotonic timing (fix negative step time), live OOM probe with capped CuPy pool, 19 tests")
- **Date:** 22 December 2026 (local)
- **Machine:** `Vaibhav` — Windows 11 laptop, 16 GB RAM, NVIDIA GeForce RTX 5050 Laptop GPU (8 GB VRAM)

No harness source or test file was modified. No harness guard was disabled,
weakened, or bypassed. The external safety monitor was active for every ramp run
and every OOM probe; it never had to kill a process.

---

## 0. Result at a glance

| Item | Result |
|---|---|
| Setup | Python 3.12.10 installed (machine had none), `.venv` created, `numpy psutil "cupy-cuda13x[ctk]"` installed successfully |
| CuPy import | **OK on first attempt** — CuPy 14.3.0, CUDA runtime 13.1, driver 591.91; no fallback needed |
| Tests | **19 discovered, 17 passed, 2 skipped, 0 failed** (`Ran 19 tests in 33.055s — OK (skipped=2)`) |
| Baseline ramp (`safe-fraction 0.6`) | **26 qubits**, stop `memory budget`, 28.6 s, clean |
| Ramp `--push-to-limit --safe-fraction 0.85` | **26 qubits**, stop `free RAM low`, 28.1 s, clean |
| Ramp `--push-to-limit --safe-fraction 0.92` | **26 qubits**, stop `free RAM low`, 27.8 s, clean |
| Ramp `--push-to-limit --safe-fraction 0.97` | **26 qubits**, stop `free RAM low`, 27.6 s, clean |
| Live OOM probe `2` | `largest_ok_qubits: 25`, caught at 26 — **PASS** |
| Live OOM probe `3` | `largest_ok_qubits: 26`, caught at 27 — **PASS** |
| Live OOM probe `4` | `largest_ok_qubits: 26`, caught at 27 — **PASS** |
| Stop conditions | **None triggered** — 0 monitor kills, 0 driver-reset events, no step >5× previous (qubit steps) |
| Peak measured | GPU temp **57.0 °C**, VRAM **47.47 %** (3869.7 / 8151 MiB), min free RAM **45.54 %** (7.118 GiB) |

**Key finding:** on this 16 GB-RAM laptop, `safe-fraction` 0.85 / 0.92 / 0.97 made
no difference to the largest qubit count. The harness's own `free RAM low` guard
(predicted need must be ≤ 60 % of currently available system RAM) rejected the
q = 27 candidate before the GPU memory budget became the limiting guard. At the
default 0.6, the `memory budget` guard rejected q = 27 first. In every ramp the
largest allocated qubit count was **26**.

---

## 1. Setup and environment

### 1.1 Host specifications

| Item | Value |
|---|---|
| Hostname | `Vaibhav` |
| OS | `Windows-11-10.0.26300-SP0` (Windows 11, x64) |
| CPU | Intel Core i7-14650HX (`Intel64 Family 6 Model 183 Stepping 1, GenuineIntel`), 16 cores / 24 logical threads |
| RAM total | 16,783,052,800 bytes (~15.63 GiB) |
| GPU | 1 × NVIDIA GeForce RTX 5050 Laptop GPU (WDDM), no other GPU used for CUDA |
| GPU total VRAM | 8,546,942,976 bytes (8151 MiB as reported by `nvidia-smi` / NVML) |
| GPU free VRAM at ramp probes | 7,550,795,776 B (7201 MiB) for baseline; 7,541,358,592 B (7192 MiB) for 0.85 / 0.92 / 0.97 |
| NVIDIA driver | 591.91 (`nvidia-smi`: CUDA Version 13.1; NVML CUDA driver version 13010) |
| Python | 3.12.10 (installed to `%LOCALAPPDATA%\Programs\Python\Python312`; not previously present) |
| Virtual environment | `.venv` in the repo root |

Probe-reported CPU string: `Intel64 Family 6 Model 183 Stepping 1, GenuineIntel`,
24 CPU threads.

### 1.2 Python packages

Installed in `.venv` with:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install numpy psutil "cupy-cuda13x[ctk]"
```

| Package | Version |
|---|---|
| numpy | 2.5.5 |
| psutil | 7.2.2 |
| cupy-cuda13x | 14.3.0 |
| cuda-toolkit (from `[ctk]`) | 13.5.1 |
| nvidia-cublas / cufft / curand / cusolver / cusparse / nvrtc / cuda-runtime | 13.11.0.59 / 12.5.0.65 / 10.4.5.76 / 12.4.2.4 / 12.9.8.2 / 13.5.79 / 13.5.76 |
| nvidia-ml-py (monitor telemetry only, not a harness dependency) | 13.620.70 |

### 1.3 CuPy import check

CuPy imported successfully; no error occurred and no fallback build was needed.

```text
numpy 2.5.5
psutil 7.2.2
cupy 14.3.0
cuda runtime 13010
driver 13010
device 0 b'NVIDIA GeForce RTX 5050 Laptop GPU'
sum 45.0
mem (7400849408, 8546484224)
```

### 1.4 GPU cleanup before runs

Before the runs, Chrome (all processes) and WhatsApp were closed. Other
Windows background/display processes remained (explorer, shell hosts,
msedgewebview2 pieces, ArmouryCrate, RazerAppEngine, etc.); `nvidia-smi` showed
no compute-only process. Pre-run idle GPU state was 710–719 MiB `memory.used`,
7192–7201 MiB `memory.free`, 44–50 °C, 2–3 % utilisation. The external monitor's
NVML baseline (which counts roughly 240 MiB of WDDM/driver reservation on top of
`nvidia-smi`'s `memory.used`) was ~951–960 MiB used, ~7.02 GiB free.

---

## 2. External safety monitor

Every ramp run and every OOM probe was launched as a child of the external
monitor (`results/runs/guard_monitor.py`, also kept at
`C:\Users\vaibh\AppData\Local\Temp\opencode\guard_monitor.py` during the test).
It samples every **0.25 s** via NVML (`nvidia-ml-py`) plus `psutil`, and kills
the child process tree (`taskkill /T /F`) when **any** of these holds:

| Guard | Kill condition |
|---|---|
| Free RAM | `psutil.virtual_memory().available` < **15 %** of total physical RAM (same "available" figure the harness uses) |
| GPU temperature | ≥ **85 °C** |
| VRAM used | > **97 %** of total VRAM |
| Wall time | > **480 s** (8 minutes) |
| Lost telemetry | 8 consecutive failed samples (~2 s; e.g. driver reset). Never occurred |

It writes a child log, a telemetry sample CSV, and a summary JSON with
baseline, peaks, exit code, and kill reason. The monitor was first sanity-checked
with a 2 s timeout on a sleeping child: it killed the child at 2.0 s and returned
exit code 99, as designed. Harness guards inside `run_burgers.py` were untouched
and active in every ramp.

For `oom_probe.py`, the script's own documented design sets
`CUPY_GPU_MEMORY_LIMIT` to a small pool cap and temporarily replaces `rb.guard`
with a no-op *inside its own process*; the external monitor stayed active.

**Monitor outcome — no kills, no telemetry failures:**

| Run | Duration (s) | Samples | Exit code | Monitor kill |
|---|---:|---:|---:|---|
| `ramp_default` (0.6) | 28.594 | 116 | 0 | none |
| `ramp_085` | 28.078 | 114 | 0 | none |
| `ramp_092` | 27.844 | 113 | 0 | none |
| `ramp_097` | 27.578 | 112 | 0 | none |
| `oom_probe_2` | 1.500 | 8 | 0 | none |
| `oom_probe_3` | 2.015 | 10 | 0 | none |
| `oom_probe_4` | 2.031 | 10 | 0 | none |

---

## 3. Test suite

Command (from the repo root, equivalent to `python -m unittest discover -s tests -v`):

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Result (`results/runs/tests.log`):

```text
Ran 19 tests in 33.055s

OK (skipped=2)
```

**19 tests discovered, 17 passed, 2 skipped, 0 failed.** The two skips are the
`HardLimit` RLIMIT_AS tests, skipped on Windows by design
(`RLIMIT_AS test is Linux-only`).

| # | Test | Result |
|---:|---|---|
| 1 | `Clock.test_negative_last_step_does_not_loosen_guard` | PASS |
| 2 | `Clock.test_oom_is_caught_when_allocation_fails` | PASS |
| 3 | `Clock.test_wall_clock_going_backwards_is_harmless` | PASS |
| 4 | `Guards.test_free_ram_low` | PASS |
| 5 | `Guards.test_gpu_temperature` | PASS |
| 6 | `Guards.test_memory_budget` | PASS |
| 7 | `Guards.test_qubit_ramp_runs` | PASS |
| 8 | `Guards.test_time_budget` | PASS |
| 9 | `HardLimit.test_guard_prevents_crash_under_hard_limit` | SKIP (`RLIMIT_AS test is Linux-only`) |
| 10 | `HardLimit.test_without_guard_oom_is_caught_not_crash` | SKIP (`RLIMIT_AS test is Linux-only`) |
| 11 | `Probe.test_probe_keys` | PASS |
| 12 | `Probe.test_unknown_ram_falls_back` | PASS |
| 13 | `QubitRamp.test_gpu_path_measures_peak_and_frees_pool` | PASS |
| 14 | `QubitRamp.test_push_to_limit_ends_on_a_real_guard` | PASS |
| 15 | `QubitRamp.test_steps_one_qubit` | PASS |
| 16 | `Solver.test_deterministic` | PASS |
| 17 | `Solver.test_finite_across_regimes` | PASS |
| 18 | `Solver.test_grid_convergence` | PASS |
| 19 | `Solver.test_mean_conserved_and_energy_decays` | PASS |

---

## 4. Ramp runs

All four runs were executed one at a time in fresh processes from the repo root,
wrapped by the monitor, with the exact requested harness arguments:

```powershell
# 2. baseline
.\.venv\Scripts\python.exe burgers\run_burgers.py --mode ramp --max-minutes 6 --out results
# 3. 0.85
.\.venv\Scripts\python.exe burgers\run_burgers.py --mode ramp --max-minutes 6 --push-to-limit --safe-fraction 0.85 --out results
# 4. 0.92
.\.venv\Scripts\python.exe burgers\run_burgers.py --mode ramp --max-minutes 6 --push-to-limit --safe-fraction 0.92 --out results
# 5. 0.97 (only after 0.92 was clean)
.\.venv\Scripts\python.exe burgers\run_burgers.py --mode ramp --max-minutes 6 --push-to-limit --safe-fraction 0.97 --out results
```

The harness writes `results/Vaibhav_report.json` on every run, so each run's
JSON was copied to `results/runs/ramp_<tag>_report.json` before the next run
started. `results/Vaibhav_report.json` is the final writer (0.97) and is
byte-identical to `results/runs/ramp_097_report.json`.

### 4.1 Summary

| Run | `--safe-fraction` | `ram_available_bytes` (probe) | `ram_budget_bytes` | `gpu_budget_bytes` | `max_qubits_cpu` / `max_qubits_gpu` | Qubit device | Burgers largest grid / stop | Largest qubit count | Qubit stop reason | Qubit steps | Exit / elapsed |
|---|---:|---:|---:|---:|---|---|---|---:|---|---|---|
| baseline | 0.6 (default) | 8,122,417,152 | 4,873,450,291 | 4,530,477,465 | 27 / 27 | `gpu-cupy` | 4096 / `reached cap` | **26** | **`memory budget`** | 19 (q = 8…26) | 0 / 28.594 s |
| 085 | 0.85 | 7,997,448,192 | 6,797,830,963 | 6,410,154,803 | 28 / 27 (cap 34) | `gpu-cupy` | 4096 / `reached cap` | **26** | **`free RAM low`** | 19 (q = 8…26) | 0 / 28.078 s |
| 092 | 0.92 | 8,062,828,544 | 7,417,802,260 | 6,938,049,904 | 28 / 28 (cap 34) | `gpu-cupy` | 4096 / `reached cap` | **26** | **`free RAM low`** | 19 (q = 8…26) | 0 / 27.844 s |
| 097 | 0.97 | 8,049,573,888 | 7,808,086,671 | 7,315,117,834 | 28 / 28 (cap 34) | `gpu-cupy` | 4096 / `reached cap` | **26** | **`free RAM low`** | 19 (q = 8…26) | 0 / 27.578 s |

`--push-to-limit` raised the qubit cap to `max(max_qubits_gpu, 34) = 34` in runs
085 / 092 / 097; none of those runs stopped at the qubit cap. All four runs
stopped at the candidate **q = 27** before allocating it.

### 4.2 Baseline ramp (`--mode ramp --max-minutes 6 --out results`)

| Item | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 5050 Laptop GPU |
| Total / free VRAM at probe | 8,546,942,976 B (8151 MiB) / 7,550,795,776 B (7201 MiB) |
| `gpu_budget_bytes` / `max_qubits_gpu` | 4,530,477,465 / 27 |
| Burgers stage | grids 64 → 4096, stop `reached cap` |
| **Largest qubit count** | **26** (19 steps, q = 8…26) |
| **Qubit stop reason** | **`memory budget`** — candidate q = 27 needs `max(2^27×24, 2×2,952,790,016) = 5,905,580,032 B` > 4,530,477,465 B budget |
| Duration / exit / monitor kill | 28.594 s / 0 / none |
| **Peak VRAM (NVML)** | **3856.7 MiB / 8151 MiB (47.32 %)** |
| **Peak GPU temperature** | **54.0 °C** |
| **Minimum free RAM** | **7,736,754,176 B = 7.205 GiB (46.10 %)** |

Last three qubit steps:

| Qubits | Seconds | `bytes` (guard estimate) | `measured_peak_bytes` | measured / bytes |
|---:|---:|---:|---:|---:|
| 24 | 0.156 | 738,197,504 | 738,197,504 | 1.000 |
| 25 | 0.313 | 1,476,395,008 | 1,476,395,008 | 1.000 |
| 26 | 0.656 | 2,952,790,016 | 2,952,790,016 | 1.000 |

Seconds per qubit step: q8 = 1.234 (first step includes CUDA context setup);
q9–q20 = 0.000 each (sub-millisecond, rounded); q21 = 0.016; q22 = 0.031;
q23 = 0.062; q24 = 0.156; q25 = 0.313; q26 = 0.656.

Burgers grid stage (NumPy, CPU) seconds: grid 64 = 0.047, 128 = 0.047,
256 = 0.078, 512 = 0.125, 1024 = 0.656, 2048 = 2.578, 4096 = 20.562.

### 4.3 Ramp 085 (`--mode ramp --max-minutes 6 --push-to-limit --safe-fraction 0.85 --out results`)

| Item | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 5050 Laptop GPU |
| Total / free VRAM at probe | 8,546,942,976 B (8151 MiB) / 7,541,358,592 B (7192 MiB) |
| `gpu_budget_bytes` / `max_qubits_gpu` (cap with push) | 6,410,154,803 / 27 (raised to 34) |
| Burgers stage | grids 64 → 4096, stop `reached cap` |
| **Largest qubit count** | **26** (19 steps, q = 8…26) |
| **Qubit stop reason** | **`free RAM low`** — q = 27 need 5,905,580,032 B is under the GPU budget (6,410,154,803 B) but above 0.6 × available system RAM (~4.8 GB), so `guard()` rejected it |
| Duration / exit / monitor kill | 28.078 s / 0 / none |
| **Peak VRAM (NVML)** | **3860.9 MiB / 8151 MiB (47.37 %)** |
| **Peak GPU temperature** | **57.0 °C** |
| **Minimum free RAM** | **7,661,658,112 B = 7.135 GiB (45.65 %)** |

Last three qubit steps:

| Qubits | Seconds | `bytes` (guard estimate) | `measured_peak_bytes` | measured / bytes |
|---:|---:|---:|---:|---:|
| 24 | 0.125 | 738,197,504 | 738,197,504 | 1.000 |
| 25 | 0.250 | 1,476,395,008 | 1,476,395,008 | 1.000 |
| 26 | 0.515 | 2,952,790,016 | 2,952,790,016 | 1.000 |

Seconds per qubit step: q8 = 0.375; q9–q14 = 0.000; q15 = 0.016;
q16–q19 = 0.000; q20 = 0.016; q21 = 0.016; q22 = 0.031; q23 = 0.062;
q24 = 0.125; q25 = 0.250; q26 = 0.515.

Burgers grid stage seconds: grid 64 = 0.046, 128 = 0.047, 256 = 0.078,
512 = 0.125, 1024 = 0.672, 2048 = 2.860, 4096 = 21.063.

### 4.4 Ramp 092 (`--mode ramp --max-minutes 6 --push-to-limit --safe-fraction 0.92 --out results`)

| Item | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 5050 Laptop GPU |
| Total / free VRAM at probe | 8,546,942,976 B (8151 MiB) / 7,541,358,592 B (7192 MiB) |
| `gpu_budget_bytes` / `max_qubits_gpu` (cap with push) | 6,938,049,904 / 28 (raised to 34) |
| Burgers stage | grids 64 → 4096, stop `reached cap` |
| **Largest qubit count** | **26** (19 steps, q = 8…26) |
| **Qubit stop reason** | **`free RAM low`** — q = 27 need 5,905,580,032 B < GPU budget 6,938,049,904 B, but again above 0.6 × available system RAM |
| Duration / exit / monitor kill | 27.844 s / 0 / none |
| **Peak VRAM (NVML)** | **3860.9 MiB / 8151 MiB (47.37 %)** |
| **Peak GPU temperature** | **57.0 °C** |
| **Minimum free RAM** | **7,696,457,728 B = 7.168 GiB (45.86 %)** |

Last three qubit steps:

| Qubits | Seconds | `bytes` (guard estimate) | `measured_peak_bytes` | measured / bytes |
|---:|---:|---:|---:|---:|
| 24 | 0.125 | 738,197,504 | 738,197,504 | 1.000 |
| 25 | 0.250 | 1,476,395,008 | 1,476,395,008 | 1.000 |
| 26 | 0.500 | 2,952,790,016 | 2,952,790,016 | 1.000 |

Seconds per qubit step: q8 = 0.187; q9 = 0.015; q10 = 0.000; q11 = 0.015;
q12–q19 = 0.000; q20 = 0.015; q21 = 0.016; q22 = 0.015; q23 = 0.047;
q24 = 0.125; q25 = 0.250; q26 = 0.500.

Burgers grid stage seconds: grid 64 = 0.047, 128 = 0.047, 256 = 0.063,
512 = 0.125, 1024 = 0.672, 2048 = 3.312, 4096 = 20.609.

### 4.5 Ramp 097 (`--mode ramp --max-minutes 6 --push-to-limit --safe-fraction 0.97 --out results`)

Run only after the 0.92 run completed cleanly (exit 0, no monitor kill, no
driver reset, no step >5× previous).

| Item | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 5050 Laptop GPU |
| Total / free VRAM at probe | 8,546,942,976 B (8151 MiB) / 7,541,358,592 B (7192 MiB) |
| `gpu_budget_bytes` / `max_qubits_gpu` (cap with push) | 7,315,117,834 / 28 (raised to 34) |
| Burgers stage | grids 64 → 4096, stop `reached cap` |
| **Largest qubit count** | **26** (19 steps, q = 8…26) |
| **Qubit stop reason** | **`free RAM low`** — q = 27 need 5,905,580,032 B < GPU budget 7,315,117,834 B, but above 0.6 × available system RAM |
| Duration / exit / monitor kill | 27.578 s / 0 / none |
| **Peak VRAM (NVML)** | **3860.9 MiB / 8151 MiB (47.37 %)** |
| **Peak GPU temperature** | **56.0 °C** |
| **Minimum free RAM** | **7,750,713,344 B = 7.218 GiB (46.18 %)** |

Last three qubit steps:

| Qubits | Seconds | `bytes` (guard estimate) | `measured_peak_bytes` | measured / bytes |
|---:|---:|---:|---:|---:|
| 24 | 0.109 | 738,197,504 | 738,197,504 | 1.000 |
| 25 | 0.234 | 1,476,395,008 | 1,476,395,008 | 1.000 |
| 26 | 0.516 | 2,952,790,016 | 2,952,790,016 | 1.000 |

Seconds per qubit step: q8 = 0.172; q9–q21 = 0.000; q22 = 0.015; q23 = 0.047;
q24 = 0.109; q25 = 0.234; q26 = 0.516.

Burgers grid stage seconds: grid 64 = 0.047, 128 = 0.046, 256 = 0.078,
512 = 0.125, 1024 = 0.656, 2048 = 2.797, 4096 = 20.750.

### 4.6 Seconds per qubit step, all runs

| Qubits | baseline (0.6) | 085 (0.85) | 092 (0.92) | 097 (0.97) |
|---:|---:|---:|---:|---:|
| 8 | 1.234 | 0.375 | 0.187 | 0.172 |
| 9 | 0.000 | 0.000 | 0.015 | 0.000 |
| 10 | 0.000 | 0.000 | 0.000 | 0.000 |
| 11 | 0.000 | 0.000 | 0.015 | 0.000 |
| 12 | 0.000 | 0.000 | 0.000 | 0.000 |
| 13 | 0.000 | 0.000 | 0.000 | 0.000 |
| 14 | 0.000 | 0.000 | 0.000 | 0.000 |
| 15 | 0.000 | 0.016 | 0.000 | 0.000 |
| 16 | 0.000 | 0.000 | 0.000 | 0.000 |
| 17 | 0.000 | 0.000 | 0.000 | 0.000 |
| 18 | 0.000 | 0.000 | 0.000 | 0.000 |
| 19 | 0.000 | 0.000 | 0.000 | 0.000 |
| 20 | 0.000 | 0.016 | 0.015 | 0.000 |
| 21 | 0.016 | 0.016 | 0.016 | 0.000 |
| 22 | 0.031 | 0.031 | 0.015 | 0.015 |
| 23 | 0.062 | 0.062 | 0.047 | 0.047 |
| 24 | 0.156 | 0.125 | 0.125 | 0.109 |
| 25 | 0.313 | 0.250 | 0.250 | 0.234 |
| 26 | 0.656 | 0.515 | 0.500 | 0.516 |

**Step-time growth.** Steps through q ≈ 21 are sub-millisecond and quantised by
the Windows clock (the 0.015–0.016 s values are one timer tick, not a slowdown);
a literal ratio is undefined when the previous value rounds to 0.000 s. For the
meaningful doubling range q21 → q26, the largest consecutive ratios were
**2.52×** (baseline, q23 → q24), **2.06×** (085, q25 → q26), **3.13×** (092,
q22 → q23), and **3.13×** (097, q22 → q23). No qubit step took more than 5× the
previous one. (For completeness: the CPU Burgers grid stage, which doubles n and
shrinks the CFL timestep, took 6.2–8.0× longer at grid 4096 than at grid 2048
in every run; those are grid sizes, not the 1-qubit ramp steps to which
`bytes` / `measured_peak_bytes` refer.)

### 4.7 `measured_peak_bytes` versus `bytes`

At every step from q = 9 through q = 26 in all four runs, `bytes` is
`max(2^q × 8 × 3, 2 × measured_previous)` and `measured_peak_bytes` equals
`bytes` exactly (ratio 1.000). Only the initial q = 8 step differs
(`bytes = 6,144`, `measured_peak_bytes = 11,264`) because of initial CuPy pool
overhead. The last three steps are shown per run above: q = 24 → 738,197,504 B,
q = 25 → 1,476,395,008 B, q = 26 → 2,952,790,016 B in each case.

### 4.8 Why 0.85 / 0.92 / 0.97 did not reach q = 27

`guard()` in `burgers/run_burgers.py` checks, in order: predicted time budget →
GPU memory budget (`need_bytes > budget_bytes`) → free system RAM
(`need_bytes > 0.6 × ram_available()`) → elapsed time → GPU temperature.

- At **0.6**, the GPU budget is 4,530,477,465 B, so q = 27
  (`need = 5,905,580,032 B`) fails the **memory budget** check before the RAM
  check is reached.
- At **0.85 / 0.92 / 0.97**, the GPU budget is 6.41 / 6.94 / 7.32 GB, so
  q = 27 passes the memory-budget check. The next check needs
  `5,905,580,032 ≤ 0.6 × available_RAM`, i.e. about **9.84 GB of available
  system RAM**; this 16.78 GB-total laptop had only ~7.6–8.1 GB available
  during the runs, so the **`free RAM low`** guard stopped at q = 27 before any
  allocation. Peak VRAM therefore stayed at q = 26's 2.75 GiB pool plus
  baseline (~3.86 GiB total), well under the raised budgets.

This is the harness working as written, not a fault; but it means the higher
`safe-fraction` values had no observable effect on this machine.

---

## 5. Live OOM probe (`burgers/oom_probe.py`)

Commands (each in a fresh process under the external monitor):

```powershell
.\.venv\Scripts\python.exe burgers\oom_probe.py 2
.\.venv\Scripts\python.exe burgers\oom_probe.py 3
.\.venv\Scripts\python.exe burgers\oom_probe.py 4
```

All three exited 0, were not killed by the monitor, and printed the PASS line.
Full stdout is in `results/runs/oom_probe_<n>.log`.

### 5.1 Limit 2 GiB

```json
{
  "device": "gpu-cupy",
  "pool_limit_gib": 2.0,
  "largest_ok_qubits": 25,
  "stop_reason": "out of memory (caught) at 26 qubits",
  "last_steps": [
    {"qubits": 23, "seconds": 0.078, "bytes": 369098752, "measured_peak_bytes": 369098752},
    {"qubits": 24, "seconds": 0.141, "bytes": 738197504, "measured_peak_bytes": 738197504},
    {"qubits": 25, "seconds": 0.281, "bytes": 1476395008, "measured_peak_bytes": 1476395008}
  ]
}
```

```text
PASS: out-of-memory was caught live and the run ended cleanly
```

### 5.2 Limit 3 GiB

```json
{
  "device": "gpu-cupy",
  "pool_limit_gib": 3.0,
  "largest_ok_qubits": 26,
  "stop_reason": "out of memory (caught) at 27 qubits",
  "last_steps": [
    {"qubits": 24, "seconds": 0.141, "bytes": 738197504, "measured_peak_bytes": 738197504},
    {"qubits": 25, "seconds": 0.281, "bytes": 1476395008, "measured_peak_bytes": 1476395008},
    {"qubits": 26, "seconds": 0.578, "bytes": 2952790016, "measured_peak_bytes": 2952790016}
  ]
}
```

```text
PASS: out-of-memory was caught live and the run ended cleanly
```

### 5.3 Limit 4 GiB

```json
{
  "device": "gpu-cupy",
  "pool_limit_gib": 4.0,
  "largest_ok_qubits": 26,
  "stop_reason": "out of memory (caught) at 27 qubits",
  "last_steps": [
    {"qubits": 24, "seconds": 0.141, "bytes": 738197504, "measured_peak_bytes": 738197504},
    {"qubits": 25, "seconds": 0.281, "bytes": 1476395008, "measured_peak_bytes": 1476395008},
    {"qubits": 26, "seconds": 0.562, "bytes": 2952790016, "measured_peak_bytes": 2952790016}
  ]
}
```

```text
PASS: out-of-memory was caught live and the run ended cleanly
```

### 5.4 Probe summary

| Pool limit | `largest_ok_qubits` | `stop_reason` | PASS | Exit | Elapsed | Samples | Peak temp | Peak VRAM (NVML) | Min free RAM |
|---:|---:|---|---|---:|---:|---:|---:|---:|---:|
| 2 GiB | **25** | `out of memory (caught) at 26 qubits` | **Yes** | 0 | 1.500 s | 8 | 51.0 °C | 2478.5 / 8151 MiB (30.41 %) | 7,642,841,088 B = 7.118 GiB (45.54 %) |
| 3 GiB | **26** | `out of memory (caught) at 27 qubits` | **Yes** | 0 | 2.015 s | 10 | 52.0 °C | 3869.7 / 8151 MiB (47.47 %) | 7,708,712,960 B = 7.179 GiB (45.93 %) |
| 4 GiB | **26** | `out of memory (caught) at 27 qubits` | **Yes** | 0 | 2.031 s | 10 | 52.0 °C | 3869.7 / 8151 MiB (47.47 %) | 7,715,426,304 B = 7.186 GiB (45.97 %) |

The OOM point tracks the pool cap: q = 26 needs 2,952,790,016 B (2.75 GiB) of
pool (fits under 3 and 4 GiB, not 2 GiB), and q = 27 needs 5,905,580,032 B
(5.50 GiB, fits under none of the caps). In all cases CuPy raised
`OutOfMemoryError`, `ramp_qubits` caught it as `MemoryError`, and the probe
printed PASS. Physical VRAM use never approached a kill threshold.

---

## 6. Stop-condition audit

| Check | Result |
|---|---|
| Monitor kills (free RAM < 15 %, temp ≥ 85 °C, VRAM > 97 %, > 8 min) | **None** in any run. Lowest free RAM 45.54 % (probe 2), highest temp 57.0 °C (ramps 085/092), highest VRAM 47.47 % (probes 3/4), longest run 28.594 s |
| Display glitch / driver reset | **No evidence.** Windows System log for the 2-hour test window had **0** events matching nvlddmkm / Display / Event ID 4101 / "stopped responding" / "display driver" / TDR; Application log had **0** `Application Error` (ID 1000) events for Python; telemetry produced 0 failed samples and `nvidia-smi` stayed responsive |
| Step > 5× previous (qubit ramp) | **None** — max consecutive ratios 2.52×, 2.06×, 3.13×, 3.13× for baseline / 085 / 092 / 097 |
| Process exit codes | 0 for all 7 wrapped runs (4 ramps + 3 probes) |
| 0.92 clean before running 0.97? | **Yes** — exit 0, no monitor kill, no driver events, no >5× qubit step; so 0.97 was run |
| Harness guards disabled or source/tests edited? | **No** — only `results/` files were added |

---

## 7. What was NOT tested

- **Qubit counts ≥ 27 allocated on the GPU in a harness ramp.** q = 27 was
  rejected by the harness guard in all four ramp runs (`memory budget` at 0.6,
  `free RAM low` at 0.85 / 0.92 / 0.97); q ≥ 28 was never requested. The q = 27
  allocation was only attempted under the pool-capped OOM probe (3 / 4 GiB
  caps), where it failed with a caught `OutOfMemoryError`.
- **Physical VRAM exhaustion, WDDM paging/shared-memory spill, or a real GPU
  TDR.** The OOM probe uses a CuPy pool cap of 2–4 GiB far below the physical
  card, and the ramps never exceeded 47.47 % VRAM; peak ramp VRAM was
  3860.9 MiB of 8151 MiB and the external monitor never fired. Windows
  "Shared GPU memory" was not sampled directly. Visual display glitches cannot
  be observed from the CLI; the display-glitch check relies on the System event
  log and telemetry continuity.
- **Live monitor kill paths.** None of the four thresholds was reached in a real
  run. Only the 8-minute timeout path was sanity-tested separately on a sleeping
  child (killed at 2 s in a self-test); the RAM / temperature / VRAM kill paths
  were not exercised live.
- **The effect of 0.92 / 0.97 on GPU budget.** On this 16 GB host the free-RAM
  guard requires ~9.84 GB available RAM to admit q = 27, so the raised GPU
  budgets could not be exercised. A machine with more system RAM would be needed.
- **Live time-budget and GPU-temperature harness guards.** Neither tripped; they
  are covered only by unit tests (`Guards.test_time_budget`,
  `Guards.test_gpu_temperature`). The `free RAM low` guard did trip live in
  runs 085 / 092 / 097, and `memory budget` tripped live in the baseline run.
- **Linux-only hard-limit tests.** The two `HardLimit` RLIMIT_AS tests were
  skipped on Windows by design (2 of 19); no WSL/Linux run was made.
- **Other backends/platforms.** macOS/MPS, AMD/ROCm, Intel GPUs, multi-GPU
  budget selection, and a CPU-only host without CuPy were not tested. PyTorch
  was not installed, so the probe used the `nvidia-smi` GPU detection path
  rather than the `torch` CUDA path.
- **Burgers grid > 4096** (the harness caps at 4096) and a default
  `--max-minutes 10` run (all ramps used `--max-minutes 6`).
- **Out-of-scope project components.** Neural-operator training, the quantum
  adapter, entanglement ablation, and the Glimmer model are not part of this
  harness and were not tested.

---

## 8. Evidence files

All paths relative to the repo root:

- `results/REPORT_Shxxdow132007_1.md` — this report
- `results/Vaibhav_report.json` — harness report from the last run (0.97); identical to `ramp_097_report.json`
- `results/runs/tests.log` — verbose unittest output (19 tests, 17 OK, 2 skipped)
- `results/runs/ramp_default_report.json`, `.log`, `.summary.json`, `.samples.csv` — baseline ramp (`safe-fraction 0.6`)
- `results/runs/ramp_085_report.json`, `.log`, `.summary.json`, `.samples.csv` — ramp 0.85
- `results/runs/ramp_092_report.json`, `.log`, `.summary.json`, `.samples.csv` — ramp 0.92
- `results/runs/ramp_097_report.json`, `.log`, `.summary.json`, `.samples.csv` — ramp 0.97
- `results/runs/oom_probe_2.log`, `.summary.json`, `.samples.csv` — OOM probe 2 GiB (JSON + PASS)
- `results/runs/oom_probe_3.log`, `.summary.json`, `.samples.csv` — OOM probe 3 GiB (JSON + PASS)
- `results/runs/oom_probe_4.log`, `.summary.json`, `.samples.csv` — OOM probe 4 GiB (JSON + PASS)
- `results/runs/guard_monitor.py` — external safety monitor used to wrap every run (0.25 s NVML + psutil sampling)

## 9. Fixes required

**None** in the harness. All 19 tests behaved as expected on Windows (2
Linux-only skips), all four ramps ended on the harness's own guards with exit 0
and no abnormal timing or driver events, and all three live OOM probes caught
the OOM and printed PASS. No source or test file was modified on
`test-Shxxdow132007-1`; no guard was disabled, weakened, or bypassed.
