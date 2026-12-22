# Hardware-Aware Harness Verification (Run 2) — `Shxxdow132007`

- **Repository:** `prady4the4bady/qhybrid-burgers` (private)
- **Account used:** `Shxxdow132007` only
- **Branch:** `test-Shxxdow132007-2`, based on `main` at `8a87f4f` ("Guard: GPU states ignore host-RAM check; perf_counter timing; 20 tests")
- **Date:** 22 December 2026 (local)
- **Machine:** `Vaibhav` — Windows 11 laptop, 16 GB RAM, NVIDIA GeForce RTX 5050 Laptop GPU (8 GB VRAM)
- **Environment:** existing `.venv` reused; Chrome and WhatsApp closed before the runs; same external safety monitor as Run 1, active for every run

No harness source or test file was modified. No harness guard was disabled,
weakened, or bypassed. Only files under `results/` were added.

---

## 0. Results at a glance

| Item | Result |
|---|---|
| Setup | Existing `.venv` reused (Python 3.12.10, numpy 2.5.5, psutil 7.2.2, cupy-cuda13x 14.3.0); CuPy kernel ran on the RTX 5050, no error |
| Tests | **20 discovered, 18 passed, 2 skipped, 0 failed** (`Ran 20 tests in 8.137s — OK (skipped=2)`) |
| Baseline ramp (`safe-fraction 0.6`) | **26 qubits**, stop `memory budget` at q=27 candidate, 27.844 s, clean |
| Ramp `--push-to-limit --safe-fraction 0.85` | **27 qubits**, stop `memory budget` at q=28 candidate, 28.844 s, clean |
| Ramp `--push-to-limit --safe-fraction 0.92` | **27 qubits**, stop `memory budget` at q=28 candidate, 28.844 s, clean |
| Ramp `--push-to-limit --safe-fraction 0.97` | **27 qubits**, stop `memory budget` at q=28 candidate, 28.344 s, clean |
| Live OOM probe `2` | `largest_ok_qubits: 25`, caught at 26 — **PASS** |
| Live OOM probe `3` | `largest_ok_qubits: 26`, caught at 27 — **PASS** |
| Live OOM probe `4` | `largest_ok_qubits: 26`, caught at 27 — **PASS** |
| Safety monitor | **0 kills**, 0 telemetry failures; peak temp **54.0 °C**, peak VRAM **6733.9 / 8151 MiB (82.61 %)**, min free RAM **45.59 %** |
| Driver/reset/timing checks | 0 display-driver events, 0 Python crashes, no 1-qubit step >5× previous (max **2.70×**) |

### Direct answers to (a)–(d)

- **(a) Yes.** `0.85`, `0.92`, and `0.97` now reach **27 qubits** and stop on
  **`memory budget`** at the q=28 candidate, instead of `free RAM low` at 26.
  The default `0.6` run still stops at 26 on `memory budget` at q=27. See §4 and §6.
- **(b) q=27:** `measured_peak_bytes` = **5,905,580,032 B** (exactly equal to
  `bytes`) in all three runs: 0.85, 0.92, 0.97. Seconds = **1.170 s / 1.122 s /
  1.139 s**; peak VRAM for those runs = **6733.9 MiB / 8151 MiB (82.61 %)**. See §4.3.
- **(c) Yes.** With `perf_counter()` timing, q ≤ 19 now has real non-zero step
  times: q9–q13 = **0.001–0.002 s**, q14–q18 = **0.002–0.003 s**, q19 =
  **0.003–0.004 s**. See §4.5.
- **(d) Yes, in every outcome-relevant respect.** `largest_ok_qubits`,
  `stop_reason`, `device`, `bytes`, `measured_peak_bytes`, and PASS lines are
  identical to Run 1 for probes 2 / 3 / 4. Step times are slightly faster, and
  monitor peak VRAM/temperature differ slightly run-to-run (details in §5).

**Key finding:** the `8a87f4f` change (`host_ram=(dev == "cpu")` in the qubit
ramp) removed the host-RAM blocker for GPU states. The raised GPU budgets for
0.85 / 0.92 / 0.97 now take effect, allowing q=27 to allocate and be measured
at 5,905,580,032 B. q=28 is then rejected by the GPU memory budget in all three
push runs.

---

## 1. Setup and environment

### 1.1 Host specifications

| Item | Value |
|---|---|
| Hostname | `Vaibhav` |
| OS | `Windows-11-10.0.26300-SP0` (Windows 11, x64) |
| CPU | Intel Core i7-14650HX (`Intel64 Family 6 Model 183 Stepping 1, GenuineIntel`), 16 cores / 24 threads |
| RAM total | 16,783,052,800 bytes (~15.63 GiB) |
| GPU | 1 × NVIDIA GeForce RTX 5050 Laptop GPU (WDDM) |
| GPU total VRAM | 8,546,942,976 bytes (8151 MiB) |
| GPU free VRAM at ramp probes | 7,481,589,760 B (7135 MiB) for all four ramps |
| NVIDIA driver | 591.91; CUDA driver 13010 (13.1), CUDA runtime 13010 |
| Python | 3.12.10 (existing `.venv`, reused; not reinstalled) |
| Virtual environment | `.venv` in the repo root |

At the start of each ramp, `nvidia-smi` reported 8151 MiB total, 7135 MiB
free, 776 MiB used, 45–48 °C, 13–15 % utilisation. Chrome (all processes) and
WhatsApp were terminated before the runs. The monitor's NVML baseline was
1,066,217,472 B (~1016.9 MiB) `memory.used` and 7,480,725,504 B free before
each run (NVML/WDDM accounting differs from `nvidia-smi`).

### 1.2 Python packages (reused `.venv`)

| Package | Version |
|---|---|
| numpy | 2.5.5 |
| psutil | 7.2.2 |
| cupy-cuda13x | 14.3.0 |
| cuda-toolkit (from `[ctk]`) | 13.5.1 |
| nvidia-ml-py (monitor telemetry only) | 13.620.70 |

CuPy check before testing:

```text
numpy 2.5.5 psutil 7.2.2 cupy 14.3.0 cuda-rt 13010
45.0
```

No CuPy import error occurred; no fallback was needed.

### 1.3 What changed on `main` since Run 1 (`8a87f4f`)

```text
burgers/run_burgers.py | 22 +++++++++++-----------
tests/test_harness.py  | 25 +++++++++++++++++++++++--
2 files changed, 34 insertions(+), 13 deletions(-)
```

- `guard()` gained `host_ram=True`; the `free RAM low` check is applied only
  when `host_ram` is true.
- `ramp_qubits()` calls `guard(..., host_ram=(dev == "cpu"))`, so the GPU/CuPy
  path no longer checks host RAM.
- The timing calls in `guard()`, `ramp_burgers()`, and `ramp_qubits()` changed
  from `time.monotonic()` to `time.perf_counter()`.
- One test was added:
  `Clock.test_gpu_state_is_not_limited_by_low_host_ram`.

---

## 2. External safety monitor

The same script as Run 1 was used and copied to `results/runs/guard_monitor.py`.
Every ramp run and every OOM probe was launched as its child. It samples every
**0.25 s** (NVML `nvidia-ml-py` + `psutil`) and kills the child process tree
(`taskkill /T /F`) when **any** of these holds:

| Guard | Kill condition |
|---|---|
| Free RAM | `psutil.virtual_memory().available` < **15 %** of total physical RAM |
| GPU temperature | ≥ **85 °C** |
| VRAM used | > **97 %** of total VRAM |
| Wall time | > **480 s** (8 minutes) |
| Lost telemetry | 8 consecutive failed samples (~2 s). Never occurred |

The harness's own guards (`guard()` in `burgers/run_burgers.py`) remained active
in every ramp. For `oom_probe.py`, that script by design caps the CuPy pool and
temporarily replaces `rb.guard` inside its own process; the external monitor
remained active for it.

| Run | Duration (s) | Samples | Exit code | Monitor kill | Telemetry failures |
|---|---:|---:|---:|---|---:|
| `ramp_default` (0.6) | 27.844 | 113 | 0 | none | 0 |
| `ramp_085` | 28.844 | 117 | 0 | none | 0 |
| `ramp_092` | 28.844 | 117 | 0 | none | 0 |
| `ramp_097` | 28.344 | 115 | 0 | none | 0 |
| `oom_probe_2` | 1.516 | 8 | 0 | none | 0 |
| `oom_probe_3` | 2.016 | 10 | 0 | none | 0 |
| `oom_probe_4` | 2.016 | 10 | 0 | none | 0 |

---

## 3. Test suite

Command (from repo root):

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Result (`results/runs/tests.log`):

```text
Ran 20 tests in 8.137s

OK (skipped=2)
```

**20 tests discovered, 18 passed, 2 skipped, 0 failed.** The two skips are the
Linux-only `HardLimit` `RLIMIT_AS` tests (`RLIMIT_AS test is Linux-only`). The
new test `Clock.test_gpu_state_is_not_limited_by_low_host_ram` passed.

| # | Test | Result |
|---:|---|---|
| 1 | `Clock.test_gpu_state_is_not_limited_by_low_host_ram` | PASS (new) |
| 2 | `Clock.test_negative_last_step_does_not_loosen_guard` | PASS |
| 3 | `Clock.test_oom_is_caught_when_allocation_fails` | PASS |
| 4 | `Clock.test_wall_clock_going_backwards_is_harmless` | PASS |
| 5 | `Guards.test_free_ram_low` | PASS |
| 6 | `Guards.test_gpu_temperature` | PASS |
| 7 | `Guards.test_memory_budget` | PASS |
| 8 | `Guards.test_qubit_ramp_runs` | PASS |
| 9 | `Guards.test_time_budget` | PASS |
| 10 | `HardLimit.test_guard_prevents_crash_under_hard_limit` | SKIP (`RLIMIT_AS test is Linux-only`) |
| 11 | `HardLimit.test_without_guard_oom_is_caught_not_crash` | SKIP (`RLIMIT_AS test is Linux-only`) |
| 12 | `Probe.test_probe_keys` | PASS |
| 13 | `Probe.test_unknown_ram_falls_back` | PASS |
| 14 | `QubitRamp.test_gpu_path_measures_peak_and_frees_pool` | PASS |
| 15 | `QubitRamp.test_push_to_limit_ends_on_a_real_guard` | PASS |
| 16 | `QubitRamp.test_steps_one_qubit` | PASS |
| 17 | `Solver.test_deterministic` | PASS |
| 18 | `Solver.test_finite_across_regimes` | PASS |
| 19 | `Solver.test_grid_convergence` | PASS |
| 20 | `Solver.test_mean_conserved_and_energy_decays` | PASS |

---

## 4. Ramp runs

All four runs were executed one at a time in fresh processes from the repo
root, wrapped by the external monitor, with the requested arguments:

```powershell
# 2. baseline
.\.venv\Scripts\python.exe burgers\run_burgers.py --mode ramp --max-minutes 6 --out results
# 3. 0.85
.\.venv\Scripts\python.exe burgers\run_burgers.py --mode ramp --max-minutes 6 --push-to-limit --safe-fraction 0.85 --out results
# 4. 0.92
.\.venv\Scripts\python.exe burgers\run_burgers.py --mode ramp --max-minutes 6 --push-to-limit --safe-fraction 0.92 --out results
# 5. 0.97 (run only because 0.92 was clean)
.\.venv\Scripts\python.exe burgers\run_burgers.py --mode ramp --max-minutes 6 --push-to-limit --safe-fraction 0.97 --out results
```

The harness overwrites `results/Vaibhav_report.json` on every run, so each
run's JSON was copied to `results/runs/ramp_<tag>_report.json` before the next
started. `results/Vaibhav_report.json` is the final writer (0.97) and is
byte-identical to `results/runs/ramp_097_report.json`.

### 4.1 Summary

| Run | `--safe-fraction` | `ram_available_bytes` (probe) | `ram_budget_bytes` | `gpu_budget_bytes` | `max_qubits_cpu` / `max_qubits_gpu` | Qubit device | Burgers largest grid / stop | Largest qubit count | Qubit stop reason | Qubit steps | Exit / monitor duration |
|---|---:|---:|---:|---:|---|---|---|---:|---|---|---:|
| baseline | 0.6 (default) | 8,034,996,224 | 4,820,997,734 | 4,488,953,856 | 27 / 27 | `gpu-cupy` | 4096 / `reached cap` | **26** | **`memory budget`** | 19 (q = 8…26) | 0 / 27.844 s |
| 085 | 0.85 | 8,038,453,248 | 6,832,685,260 | 6,359,351,296 | 28 / 27 (push cap 34) | `gpu-cupy` | 4096 / `reached cap` | **27** | **`memory budget`** | 20 (q = 8…27) | 0 / 28.844 s |
| 092 | 0.92 | 8,055,640,064 | 7,411,188,858 | 6,883,062,579 | 28 / 28 (push cap 34) | `gpu-cupy` | 4096 / `reached cap` | **27** | **`memory budget`** | 20 (q = 8…27) | 0 / 28.844 s |
| 097 | 0.97 | 8,069,758,976 | 7,827,666,206 | 7,257,142,067 | 28 / 28 (push cap 34) | `gpu-cupy` | 4096 / `reached cap` | **27** | **`memory budget`** | 20 (q = 8…27) | 0 / 28.344 s |

`--push-to-limit` raises the qubit cap to `max(max_qubits_gpu, 34) = 34`;
none of runs 085 / 092 / 097 stopped at a qubit cap — all stopped on the
`memory budget` guard at the q=28 candidate. All four Burgers stages stopped at
the grid cap of 4096 (`reached cap`).

### 4.2 Per-run details

#### Baseline ramp (`--mode ramp --max-minutes 6 --out results`)

| Item | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 5050 Laptop GPU |
| Total / free VRAM at probe | 8,546,942,976 B (8151 MiB) / 7,481,589,760 B (7135 MiB) |
| `gpu_budget_bytes` / `max_qubits_gpu` | 4,488,953,856 / 27 |
| Burgers stage | grids 64 → 4096, stop `reached cap` |
| **Largest qubit count** | **26** (19 steps, q = 8…26) |
| **Qubit stop reason** | **`memory budget`** — candidate q=27 needs `max(2^27×24, 2×2,952,790,016) = 5,905,580,032 B` > 4,488,953,856 B budget |
| Duration / exit / monitor kill | 27.844 s / 0 / none |
| **Peak VRAM (NVML)** | **3917.9 MiB / 8151 MiB (48.07 %)** |
| **Peak GPU temperature** | **54.0 °C** |
| **Minimum free RAM** | **7,672,602,624 B = 7.146 GiB (45.72 %)** |

Burgers grid stage seconds: 64 = 0.047, 128 = 0.045, 256 = 0.074, 512 = 0.126,
1024 = 0.771, 2048 = 3.189, 4096 = 20.542.

#### Ramp 085 (`--mode ramp --max-minutes 6 --push-to-limit --safe-fraction 0.85 --out results`)

| Item | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 5050 Laptop GPU |
| Total / free VRAM at probe | 8,546,942,976 B (8151 MiB) / 7,481,589,760 B (7135 MiB) |
| `gpu_budget_bytes` / `max_qubits_gpu` (push cap) | 6,359,351,296 / 27 (raised to 34) |
| Burgers stage | grids 64 → 4096, stop `reached cap` |
| **Largest qubit count** | **27** (20 steps, q = 8…27) |
| **Qubit stop reason** | **`memory budget`** — candidate q=28 needs `max(2^28×24, 2×5,905,580,032) = 11,811,160,064 B` > 6,359,351,296 B budget |
| Duration / exit / monitor kill | 28.844 s / 0 / none |
| **Peak VRAM (NVML)** | **6733.9 MiB / 8151 MiB (82.61 %)** |
| **Peak GPU temperature** | **54.0 °C** |
| **Minimum free RAM** | **7,664,852,992 B = 7.138 GiB (45.67 %)** |

Burgers grid stage seconds: 64 = 0.047, 128 = 0.047, 256 = 0.073, 512 = 0.125,
1024 = 0.617, 2048 = 3.189, 4096 = 20.479.

#### Ramp 092 (`--mode ramp --max-minutes 6 --push-to-limit --safe-fraction 0.92 --out results`)

| Item | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 5050 Laptop GPU |
| Total / free VRAM at probe | 8,546,942,976 B (8151 MiB) / 7,481,589,760 B (7135 MiB) |
| `gpu_budget_bytes` / `max_qubits_gpu` (push cap) | 6,883,062,579 / 28 (raised to 34) |
| Burgers stage | grids 64 → 4096, stop `reached cap` |
| **Largest qubit count** | **27** (20 steps, q = 8…27) |
| **Qubit stop reason** | **`memory budget`** — candidate q=28 needs 11,811,160,064 B > 6,883,062,579 B budget |
| Duration / exit / monitor kill | 28.844 s / 0 / none |
| **Peak VRAM (NVML)** | **6733.9 MiB / 8151 MiB (82.61 %)** |
| **Peak GPU temperature** | **54.0 °C** |
| **Minimum free RAM** | **7,675,535,360 B = 7.148 GiB (45.73 %)** |

Burgers grid stage seconds: 64 = 0.044, 128 = 0.048, 256 = 0.073, 512 = 0.131,
1024 = 0.640, 2048 = 3.359, 4096 = 20.488.

#### Ramp 097 (`--mode ramp --max-minutes 6 --push-to-limit --safe-fraction 0.97 --out results`)

Run only after 0.92 completed cleanly (exit 0, no monitor kill, no driver
reset, no qubit step >5× previous).

| Item | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 5050 Laptop GPU |
| Total / free VRAM at probe | 8,546,942,976 B (8151 MiB) / 7,481,589,760 B (7135 MiB) |
| `gpu_budget_bytes` / `max_qubits_gpu` (push cap) | 7,257,142,067 / 28 (raised to 34) |
| Burgers stage | grids 64 → 4096, stop `reached cap` |
| **Largest qubit count** | **27** (20 steps, q = 8…27) |
| **Qubit stop reason** | **`memory budget`** — candidate q=28 needs 11,811,160,064 B > 7,257,142,067 B budget |
| Duration / exit / monitor kill | 28.344 s / 0 / none |
| **Peak VRAM (NVML)** | **6733.9 MiB / 8151 MiB (82.61 %)** |
| **Peak GPU temperature** | **54.0 °C** |
| **Minimum free RAM** | **7,651,254,272 B = 7.126 GiB (45.59 %)** |

Burgers grid stage seconds: 64 = 0.046, 128 = 0.044, 256 = 0.070, 512 = 0.126,
1024 = 0.658, 2048 = 2.693, 4096 = 20.635.

### 4.3 q=27 measurement (question b)

| Run | q | Seconds | `bytes` (guard estimate) | `measured_peak_bytes` | measured / bytes | Peak VRAM for run (NVML) | Peak temp |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | 27 | — (not allocated: stopped on budget) | — | — | — | 3917.9 MiB (48.07 %) | 54.0 °C |
| 085 | 27 | **1.170** | 5,905,580,032 | **5,905,580,032** | 1.000 | **6733.9 MiB (82.61 %)** | 54.0 °C |
| 092 | 27 | **1.122** | 5,905,580,032 | **5,905,580,032** | 1.000 | **6733.9 MiB (82.61 %)** | 54.0 °C |
| 097 | 27 | **1.139** | 5,905,580,032 | **5,905,580,032** | 1.000 | **6733.9 MiB (82.61 %)** | 54.0 °C |

The q=27 pool is 5,905,580,032 B (5.50 GiB), and the measured peak matched the
guard's `bytes` estimate exactly in all three runs. NVML's whole-process peak
of 6733.9 MiB includes the WDDM/driver baseline and CuPy context overhead, and
stayed well below the 97 % external kill threshold.

### 4.4 Last three qubit steps per run (`measured_peak_bytes` vs `bytes`)

| Run | Step | Seconds | `bytes` | `measured_peak_bytes` | Ratio |
|---|---:|---:|---:|---:|---:|
| baseline | q24 | 0.122 | 738,197,504 | 738,197,504 | 1.000 |
| baseline | q25 | 0.260 | 1,476,395,008 | 1,476,395,008 | 1.000 |
| baseline | q26 | 0.524 | 2,952,790,016 | 2,952,790,016 | 1.000 |
| 085 | q25 | 0.246 | 1,476,395,008 | 1,476,395,008 | 1.000 |
| 085 | q26 | 0.508 | 2,952,790,016 | 2,952,790,016 | 1.000 |
| 085 | q27 | 1.170 | 5,905,580,032 | 5,905,580,032 | 1.000 |
| 092 | q25 | 0.245 | 1,476,395,008 | 1,476,395,008 | 1.000 |
| 092 | q26 | 0.509 | 2,952,790,016 | 2,952,790,016 | 1.000 |
| 092 | q27 | 1.122 | 5,905,580,032 | 5,905,580,032 | 1.000 |
| 097 | q25 | 0.248 | 1,476,395,008 | 1,476,395,008 | 1.000 |
| 097 | q26 | 0.536 | 2,952,790,016 | 2,952,790,016 | 1.000 |
| 097 | q27 | 1.139 | 5,905,580,032 | 5,905,580,032 | 1.000 |

For every step q = 9…27 in all runs, `measured_peak_bytes` equals `bytes`
exactly (ratio 1.000). The initial q = 8 step differs in every run
(`bytes = 6,144`, `measured_peak_bytes = 11,264`) because of initial CuPy pool
overhead.

### 4.5 Seconds per qubit step, all runs (question c)

| Qubits | baseline (0.6) | 085 (0.85) | 092 (0.92) | 097 (0.97) |
|---:|---:|---:|---:|---:|
| 8 | 0.171 | 0.177 | 0.171 | 0.168 |
| 9 | 0.002 | 0.002 | 0.001 | 0.002 |
| 10 | 0.002 | 0.002 | 0.002 | 0.002 |
| 11 | 0.002 | 0.002 | 0.002 | 0.002 |
| 12 | 0.002 | 0.002 | 0.002 | 0.002 |
| 13 | 0.002 | 0.002 | 0.002 | 0.003 |
| 14 | 0.002 | 0.003 | 0.003 | 0.003 |
| 15 | 0.002 | 0.003 | 0.002 | 0.003 |
| 16 | 0.003 | 0.003 | 0.003 | 0.003 |
| 17 | 0.003 | 0.003 | 0.003 | 0.003 |
| 18 | 0.003 | 0.003 | 0.003 | 0.004 |
| 19 | 0.004 | 0.004 | 0.003 | 0.004 |
| 20 | 0.005 | 0.005 | 0.004 | 0.005 |
| 21 | 0.011 | 0.011 | 0.010 | 0.010 |
| 22 | 0.027 | 0.027 | 0.026 | 0.027 |
| 23 | 0.061 | 0.058 | 0.057 | 0.057 |
| 24 | 0.122 | 0.119 | 0.119 | 0.118 |
| 25 | 0.260 | 0.246 | 0.245 | 0.248 |
| 26 | 0.524 | 0.508 | 0.509 | 0.536 |
| 27 | — | 1.170 | 1.122 | 1.139 |

**q ≤ 19:** every step now reports a real, non-zero duration (0.001–0.004 s),
unlike Run 1's timer-quantised 0.000 s values. `q = 8` is the first step and
includes CUDA context/pool setup, hence 0.168–0.177 s.

**Step-time growth (1-qubit ramp):** the largest consecutive step-to-step
ratios were **2.45×** (baseline, q21→q22), **2.45×** (085, q21→q22),
**2.60×** (092, q21→q22), and **2.70×** (097, q21→q22). None exceeds 5×. The
q26→q27 ratio was 2.30× (085), 2.20× (092), and 2.12× (097).

For completeness: on the separate CPU Burgers grid stage (grid doubles each
step, CFL timestep halves), grid 4096 took 6.1–7.7× longer than grid 2048 in
these runs (baseline 6.44×, 085 6.42×, 092 6.10×, 097 7.66×). Those are CPU
grid sizes, not the 1-qubit ramp steps that the `last_s` guard governs; similar
6.2–8.0× scaling was present in Run 1.

### 4.6 Why the stop reason moved to `memory budget` at 28

With `8a87f4f`, `ramp_qubits()` passes `host_ram=(dev == "cpu")` to `guard()`.
On the `gpu-cupy` path the `free RAM low` check is therefore skipped, and the
checks that remain are predicted time budget → GPU memory budget → elapsed
time → GPU temperature.

- Baseline 0.6: q=27 needs 5,905,580,032 B > GPU budget 4,488,953,856 B, so
  q=27 is rejected by `memory budget`; largest allocated is q=26.
- 0.85 / 0.92 / 0.97: q=27 need 5,905,580,032 B fits under the GPU budgets
  6,359,351,296 / 6,883,062,579 / 7,257,142,067 B, so q=27 is allocated.
  The next candidate q=28 needs 11,811,160,064 B, which exceeds all three
  budgets, so the stops are `memory budget` at 28.

---

## 5. Live OOM probes (question d)

Commands (fresh process each, under the external monitor):

```powershell
.\.venv\Scripts\python.exe burgers\oom_probe.py 2
.\.venv\Scripts\python.exe burgers\oom_probe.py 3
.\.venv\Scripts\python.exe burgers\oom_probe.py 4
```

All three exited 0, were not killed by the monitor, and printed:

```text
PASS: out-of-memory was caught live and the run ended cleanly
```

### 5.1 Results

| Pool limit | `device` | `largest_ok_qubits` | `stop_reason` | PASS | Exit | Duration | Samples | Peak temp | Peak VRAM (NVML) | Min free RAM |
|---:|---|---:|---|---|---:|---:|---:|---:|---:|---:|
| 2 GiB | `gpu-cupy` | **25** | `out of memory (caught) at 26 qubits` | Yes | 0 | 1.516 s | 8 | 49.0 °C | 2765.9 / 8151 MiB (33.93 %) | 7,661,506,560 B = 7.135 GiB (45.65 %) |
| 3 GiB | `gpu-cupy` | **26** | `out of memory (caught) at 27 qubits` | Yes | 0 | 2.016 s | 10 | 50.0 °C | 3917.9 / 8151 MiB (48.07 %) | 7,652,880,384 B = 7.127 GiB (45.60 %) |
| 4 GiB | `gpu-cupy` | **26** | `out of memory (caught) at 27 qubits` | Yes | 0 | 2.016 s | 10 | 49.0 °C | 3917.9 / 8151 MiB (48.07 %) | 7,662,161,920 B = 7.136 GiB (45.65 %) |

### 5.2 Last steps from the probe output

| Pool limit | Step | Seconds | `bytes` | `measured_peak_bytes` |
|---:|---:|---:|---:|---:|
| 2 GiB | q23 | 0.066 | 369,098,752 | 369,098,752 |
| 2 GiB | q24 | 0.132 | 738,197,504 | 738,197,504 |
| 2 GiB | q25 | 0.274 | 1,476,395,008 | 1,476,395,008 |
| 3 GiB | q24 | 0.135 | 738,197,504 | 738,197,504 |
| 3 GiB | q25 | 0.274 | 1,476,395,008 | 1,476,395,008 |
| 3 GiB | q26 | 0.568 | 2,952,790,016 | 2,952,790,016 |
| 4 GiB | q24 | 0.133 | 738,197,504 | 738,197,504 |
| 4 GiB | q25 | 0.275 | 1,476,395,008 | 1,476,395,008 |
| 4 GiB | q26 | 0.568 | 2,952,790,016 | 2,952,790,016 |

The OOM boundary tracks the CuPy pool cap: q=26 needs 2,952,790,016 B
(2.75 GiB), which fits under 3 and 4 GiB but not 2 GiB; q=27 needs
5,905,580,032 B (5.50 GiB), which fits under none of the caps. CuPy raised
`OutOfMemoryError`, `ramp_qubits` caught it as `MemoryError`, and each probe
ended cleanly with PASS.

### 5.3 Comparison with Run 1

| Probe | Run | `largest_ok_qubits` | `stop_reason` | q-last seconds | Peak temp | Peak VRAM (NVML) | Min free RAM |
|---:|---|---:|---|---|---:|---:|---:|
| 2 GiB | Run 1 | 25 | `out of memory (caught) at 26 qubits` | 0.078 / 0.141 / 0.281 | 51.0 °C | 2478.5 MiB (30.41 %) | 7.118 GiB (45.54 %) |
| 2 GiB | **Run 2** | **25** | **same** | 0.066 / 0.132 / 0.274 | 49.0 °C | 2765.9 MiB (33.93 %) | 7.135 GiB (45.65 %) |
| 3 GiB | Run 1 | 26 | `out of memory (caught) at 27 qubits` | 0.141 / 0.281 / 0.578 | 52.0 °C | 3869.7 MiB (47.47 %) | 7.179 GiB (45.93 %) |
| 3 GiB | **Run 2** | **26** | **same** | 0.135 / 0.274 / 0.568 | 50.0 °C | 3917.9 MiB (48.07 %) | 7.127 GiB (45.60 %) |
| 4 GiB | Run 1 | 26 | `out of memory (caught) at 27 qubits` | 0.141 / 0.281 / 0.562 | 52.0 °C | 3869.7 MiB (47.47 %) | 7.186 GiB (45.97 %) |
| 4 GiB | **Run 2** | **26** | **same** | 0.133 / 0.275 / 0.568 | 49.0 °C | 3917.9 MiB (48.07 %) | 7.136 GiB (45.65 %) |

**Answer to (d):** yes, the probe outcomes match. The device, pool limits,
largest successful qubit counts, `stop_reason` strings, PASS lines, and
`bytes` / `measured_peak_bytes` values are identical to Run 1. Step times are
slightly faster (within a few tens of ms), and NVML peak VRAM is 287.4 MiB
higher for the 2 GiB probe and 48.2 MiB higher for the 3/4 GiB probes, while
temperatures are 2–3 °C lower. These are run-to-run allocator/context and
0.25 s sampling differences; the OOM boundary and caught-OOM behaviour did not
change.

---

## 6. Stop-condition audit

| Check | Result |
|---|---|
| Monitor kills (free RAM < 15 %, temp ≥ 85 °C, VRAM > 97 %, > 8 min) | **None** in any of the 7 runs. Lowest free RAM 45.59 % (ramp 097), highest temp 54.0 °C, highest VRAM 82.61 % (q=27 ramps), longest run 28.844 s |
| Display glitch / driver reset | **No evidence.** Windows System log for the last 2 hours had **0** events matching nvlddmkm / Display / Event ID 4101 / "stopped responding" / "display driver" / TDR; Application log had **0** `Application Error` (ID 1000) events for Python; 0 telemetry failures; `nvidia-smi` remained responsive |
| Step > 5× previous (1-qubit ramp) | **None** — max consecutive ratios 2.45×, 2.45×, 2.60×, 2.70× for baseline / 085 / 092 / 097 (CPU Burgers grid-stage 2048→4096 ratio noted separately in §4.5) |
| 0.92 clean before running 0.97? | **Yes** — exit 0, no monitor kill, no driver events, no qubit step >5× previous; so 0.97 was run |
| Process exit codes | 0 for all 7 wrapped runs (4 ramps + 3 probes) |
| Harness guards disabled or source/tests edited? | **No** — only `results/` files were added; `host_ram=(dev == "cpu")` is the upstream `8a87f4f` change, not an edit by this test run |

---

## 7. What was NOT tested

- **Qubit counts ≥ 28 allocated on the GPU in a ramp.** q=28 was rejected by
  the GPU memory budget in all three push runs; q ≥ 28 was never requested.
  The largest allocated count was 27.
- **Physical VRAM exhaustion, WDDM paging/shared-memory spill, or a real GPU
  TDR.** The OOM probes use a CuPy pool cap of 2–4 GiB, far below the physical
  card, and the ramps peaked at 82.61 % NVML VRAM; the external monitor never
  fired. Windows "Shared GPU memory" was not sampled directly. Visual display
  glitches cannot be observed from the CLI; the display-glitch check relies on
  the System event log and telemetry continuity.
- **Live monitor kill paths.** None of the four thresholds was reached in a
  real run. The timeout kill path was sanity-tested separately in Run 1 on a
  sleeping child; the RAM / temperature / VRAM kill paths were not exercised
  live.
- **The host-RAM (`free RAM low`) guard for the GPU ramp.** It is now skipped
  by design for `gpu-cupy`; the CPU path's host-RAM guard was not exercised in
  a live CPU-only ramp (covered only by unit test `Guards.test_free_ram_low`
  and the new GPU-host-RAM test).
- **Live time-budget and GPU-temperature harness guards.** Neither tripped;
  they are covered only by unit tests (`Guards.test_time_budget`,
  `Guards.test_gpu_temperature`). `memory budget` tripped live in all four
  ramps.
- **Linux-only hard-limit tests.** The two `HardLimit` `RLIMIT_AS` tests were
  skipped on Windows by design (2 of 20); no WSL/Linux run was made.
- **Other backends/platforms.** macOS/MPS, AMD/ROCm, Intel GPUs, multi-GPU
  budget selection, a CPU-only host without CuPy, and a PyTorch-installed CUDA
  detection path were not tested (PyTorch was not installed; probe used the
  `nvidia-smi` GPU detection path).
- **Burgers grid > 4096** (harness caps at 4096) and a default
  `--max-minutes 10` run (all ramps used `--max-minutes 6`).
- **Out-of-scope project components.** Neural-operator training, the quantum
  adapter, entanglement ablation, and the Glimmer model were not tested.

---

## 8. Evidence files

All paths relative to the repo root:

- `results/REPORT_Shxxdow132007_2.md` — this report
- `results/Vaibhav_report.json` — harness report from the last run (0.97); byte-identical to `results/runs/ramp_097_report.json`
- `results/runs/tests.log` — verbose unittest output (20 tests, 18 OK, 2 skipped)
- `results/runs/ramp_default_report.json`, `.log`, `.summary.json`, `.samples.csv` — baseline ramp (0.6)
- `results/runs/ramp_085_report.json`, `.log`, `.summary.json`, `.samples.csv` — ramp 0.85
- `results/runs/ramp_092_report.json`, `.log`, `.summary.json`, `.samples.csv` — ramp 0.92
- `results/runs/ramp_097_report.json`, `.log`, `.summary.json`, `.samples.csv` — ramp 0.97
- `results/runs/oom_probe_2.log`, `.summary.json`, `.samples.csv` — OOM probe 2 GiB
- `results/runs/oom_probe_3.log`, `.summary.json`, `.samples.csv` — OOM probe 3 GiB
- `results/runs/oom_probe_4.log`, `.summary.json`, `.samples.csv` — OOM probe 4 GiB
- `results/runs/guard_monitor.py` — external safety monitor used to wrap every run (0.25 s NVML + psutil sampling)

## 9. Fixes required

**None** in the harness. The `8a87f4f` update behaves as intended on this
Windows/RTX 5050 machine: 20 tests discovered (18 pass, 2 Linux-only skips),
all four ramps ended on the harness's own `memory budget` guard with exit 0,
no abnormal timing or driver events occurred, all three live OOM probes caught
the OOM and printed PASS, and q=27 matched the predicted 5,905,580,032 B
exactly. No source or test file was modified on
`test-Shxxdow132007-2`; no guard was disabled, weakened, or bypassed.
