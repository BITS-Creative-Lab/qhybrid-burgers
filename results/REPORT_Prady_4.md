# Hardware-Aware Harness Verification (Fourth Run — Live OOM Probe + Monotonic Timing) — `Prady`

- **Repository:** `prady4the4bady/qhybrid-burgers`
- **Branch:** `test-Prady-4` (based on `main` at `090c3f3`, "Monotonic timing (fix negative step time), live OOM probe with capped CuPy pool, 19 tests")
- **Date:** 22 December 2026 (local)
- **Part A (Windows, GPU with CuPy):** `python -m unittest discover -s tests -v`, three
  `python burgers/oom_probe.py <limit>` runs with `limit = 2`, `3`, `4`, and
  `python burgers/run_burgers.py --mode ramp --max-minutes 6 --push-to-limit --safe-fraction 0.85 --out results`,
  all using `.\\.venv\\Scripts\\python.exe`.
- **Part B (WSL2, CPU only):** `python -m unittest discover -s tests -v` and
  `python burgers/run_burgers.py --mode ramp --max-minutes 6 --push-to-limit --out results`
  inside WSL2 Ubuntu-24.04 (repo clone at `/home/athena/qhybrid-burgers`).

No harness source or test file was modified. The only guard bypass was inside the
repo's own `burgers/oom_probe.py`, which by design replaces `rb.guard` with a no-op
and caps CuPy's pool (`CUPY_GPU_MEMORY_LIMIT`) far below physical VRAM, so a real
`cupy.cuda.memory.OutOfMemoryError` is raised and caught in `ramp_qubits`. The
production guard in `run_burgers.py` was untouched and active for the 0.85 ramp.
The GPU probe and ramp runs were wrapped by the external monitor
(`C:\Users\prady\AppData\Local\Temp\opencode\monitor_run.py`, 0.5 s sampling), which
kills the child on free RAM < 15% of total, GPU temperature >= 85 °C, VRAM used
> 97% of total, or a single run exceeding 8 minutes.

## 1. Host and environment specifications

### 1.1 Windows host (Part A)

| Item | Value |
|---|---|
| Hostname | `Prady` |
| OS | `Windows-11-10.0.28000-SP0` (Windows 11 Pro for Workstations, build 28000, x64) |
| CPU | `Intel64 Family 6 Model 183 Stepping 1, GenuineIntel` (Intel Core i7-14650HX) |
| CPU threads | 24 |
| RAM total | 34,070,192,128 bytes (~31.73 GiB) |
| GPU | 1 × NVIDIA GeForce RTX 4060 Laptop GPU, CUDA backend (`backend: cuda`) |
| GPU total VRAM | 8,585,216,000 bytes (~8188 MiB as reported by `nvidia-smi`) |
| GPU free VRAM at ramp probe | 7,451,181,056 bytes |
| Python environment | `.venv`, Python 3.13.14 |
| Key packages | `numpy 2.5.5`, `psutil 7.2.2`, `cupy-cuda13x 14.3.0`, `torch 2.14.1+cu130` |
| GPU baseline before probes | 559 MiB used, 41 °C, ~15% util (desktop/Edge only; no compute app) |

### 1.2 WSL2 environment (Part B)

| Item | Value |
|---|---|
| Distribution | Ubuntu 24.04 under WSL2 |
| OS string | `Linux-6.18.58.1-microsoft-standard-WSL2-x86_64-with-glibc2.39` |
| CPU architecture / threads | x86_64; 12 threads visible to WSL |
| RAM total | 12,543,868,928 bytes (~11.68 GiB) |
| RAM available at probe | 11,823,972,352 bytes (~11.01 GiB) |
| GPU visibility | RTX 4060 Laptop GPU visible only through `/usr/lib/wsl/lib/nvidia-smi` (`backend: nvidia-smi`), total 8,585,740,288 B, free 7,757,365,248 B. No NVIDIA driver, CUDA, CuPy or PyTorch installed inside WSL; the ramp ran on `qubit_device: "cpu"`. |
| Python environment | `.venv` in `/home/athena/qhybrid-burgers`, Python 3.12.3 |
| Key packages | `numpy 2.5.5`, `psutil 7.2.2` only |

The WSL probe computed `ram_budget_bytes = 7,094,383,411` (0.6 default
`--safe-fraction` of 11,823,972,352 B available), `max_qubits_cpu = 28`, and read
`gpu_budget_bytes = [4,654,419,148]` / `max_qubits_gpu = 27` from nvidia-smi
without using them.

## 2. Part A — Windows tests, OOM probe, and 0.85 GPU ramp

### 2.1 Test suite

Command from the repo root:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Result:

```text
Ran 19 tests in 23.844s

OK (skipped=2)
```

**19 tests discovered, 17 passed, 2 skipped, 0 failed.** The two skips are the
`HardLimit` RLIMIT_AS tests, skipped on Windows by design
(`'RLIMIT_AS test is Linux-only'`); both run and pass in WSL2 (section 3.1).
Full log: `results/win_tests.log`.

| # | Test | Result (Windows) |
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

### 2.2 Live OOM probe (`burgers/oom_probe.py`)

Each run was launched in a fresh process under the external monitor. All three
exited 0, wrote empty stderr logs, and were not killed by the monitor. All three
printed the `PASS` line. Full JSON outputs:

Limit **2 GiB** (`results/probe2.out.log`):

```json
{
  "device": "gpu-cupy",
  "pool_limit_gib": 2.0,
  "largest_ok_qubits": 25,
  "stop_reason": "out of memory (caught) at 26 qubits",
  "last_steps": [
    {"qubits": 23, "seconds": 0.086, "bytes": 369098752, "measured_peak_bytes": 369098752},
    {"qubits": 24, "seconds": 0.166, "bytes": 738197504, "measured_peak_bytes": 738197504},
    {"qubits": 25, "seconds": 0.342, "bytes": 1476395008, "measured_peak_bytes": 1476395008}
  ]
}
```

Limit **3 GiB** (`results/probe3.out.log`):

```json
{
  "device": "gpu-cupy",
  "pool_limit_gib": 3.0,
  "largest_ok_qubits": 26,
  "stop_reason": "out of memory (caught) at 27 qubits",
  "last_steps": [
    {"qubits": 24, "seconds": 0.199, "bytes": 738197504, "measured_peak_bytes": 738197504},
    {"qubits": 25, "seconds": 0.371, "bytes": 1476395008, "measured_peak_bytes": 1476395008},
    {"qubits": 26, "seconds": 0.703, "bytes": 2952790016, "measured_peak_bytes": 2952790016}
  ]
}
```

Limit **4 GiB** (`results/probe4.out.log`):

```json
{
  "device": "gpu-cupy",
  "pool_limit_gib": 4.0,
  "largest_ok_qubits": 26,
  "stop_reason": "out of memory (caught) at 27 qubits",
  "last_steps": [
    {"qubits": 24, "seconds": 0.166, "bytes": 738197504, "measured_peak_bytes": 738197504},
    {"qubits": 25, "seconds": 0.337, "bytes": 1476395008, "measured_peak_bytes": 1476395008},
    {"qubits": 26, "seconds": 0.696, "bytes": 2952790016, "measured_peak_bytes": 2952790016}
  ]
}
```

| Limit | `largest_ok_qubits` | `stop_reason` | `PASS` printed | Exit | Elapsed | Monitor kill | Peak VRAM |
|---:|---:|---|---|---:|---:|---|---:|
| 2 GiB | **25** | `out of memory (caught) at 26 qubits` | **Yes** | 0 | 7.05 s | No | 2052 MiB |
| 3 GiB | **26** | `out of memory (caught) at 27 qubits` | **Yes** | 0 | 7.60 s | No | 3435 MiB |
| 4 GiB | **26** | `out of memory (caught) at 27 qubits` | **Yes** | 0 | 7.62 s | No | 3588 MiB |

The OOM point tracks the measured step peak against the pool cap: q = 26 needs
2,952,790,016 B (2.75 GiB) of pool, which fits under 3 and 4 GiB but not 2 GiB;
q = 27 needs 5,905,580,032 B (5.50 GiB), which fits under none of the caps. In
every case CuPy raised `OutOfMemoryError` (a `MemoryError` subclass) inside
`ramp_qubits`, the harness caught it, appended `"out of memory (caught) at <q> qubits"`,
returned `stop_reason` cleanly, and the probe printed `PASS`. No physical VRAM
pressure occurred: peak VRAM used was 2052 / 3435 / 3588 MiB of 8188 MiB.

Monitor summaries for the probes:

| Limit | Samples | Min free RAM | Min free RAM % | Peak GPU temp | Peak VRAM used | Kill |
|---:|---:|---:|---:|---:|---:|---|
| 2 GiB | 12 | 12,232,077,312 B | 35.90% | 44.78 °C | 2052 MiB / 8188 MiB (25.1%) | No |
| 3 GiB | 13 | 13,554,020,352 B | 39.78% | 45.93 °C | 3435 MiB / 8188 MiB (42.0%) | No |
| 4 GiB | 13 | 14,093,615,104 B | 41.37% | 45.73 °C | 3588 MiB / 8188 MiB (43.8%) | No |

### 2.3 Windows GPU ramp at `--safe-fraction 0.85`

Command:

```powershell
.\.venv\Scripts\python.exe burgers\run_burgers.py --mode ramp --max-minutes 6 --push-to-limit --safe-fraction 0.85 --out results
```

Harness stdout (`results/ramp_win.out.log`):

```text
Burgers stopped: reached cap | largest grid: 4096
Qubits stopped: memory budget | largest: 27
Report written to results\Prady_report.json
```

| Item | Value |
|---|---|
| `ram_available_bytes` (probe) | 14,722,199,552 |
| `ram_budget_bytes` | 12,513,869,619 |
| `gpu_budget_bytes` | **6,333,503,897** (0.85 × 7,451,181,056 free) |
| `max_qubits_cpu` / `max_qubits_gpu` | 28 / 27 (cap raised to 34 by `--push-to-limit`) |
| `qubit_device` | `gpu-cupy` |
| Burgers largest grid / stop | 4096 / `reached cap` |
| Largest qubit count | **27** (20 steps, q = 8…27, 1-qubit steps) |
| Qubit stop reason | **`memory budget`** |
| Exit code / elapsed | 0 / 92.95 s |
| Monitor kill | **None** |

Burgers stage (GPU/CuPy):

| Grid | Seconds | `est_bytes` |
|---:|---:|---:|
| 64 | 0.041 | 491,520 |
| 128 | 0.092 | 983,040 |
| 256 | 0.288 | 1,966,080 |
| 512 | 0.465 | 3,932,160 |
| 1024 | 1.311 | 7,864,320 |
| 2048 | 7.337 | 15,728,640 |
| 4096 | 71.530 | 31,457,280 |

Last qubit steps (`results/Prady_report.json`):

| Qubits | Seconds | `bytes` (estimate) | `measured_peak_bytes` | measured / bytes |
|---:|---:|---:|---:|---:|
| 25 | 0.349 | 1,476,395,008 | 1,476,395,008 | 1.000 |
| 26 | 0.724 | 2,952,790,016 | 2,952,790,016 | 1.000 |
| 27 | 1.490 | 5,905,580,032 | 5,905,580,032 | 1.000 |

q = 27 allocated and its measured pool peak equals the prediction exactly.
The next candidate q = 28 needs `max(2^28 × 24, 2 × 5,905,580,032) =
11,811,160,064` bytes, above the 6,333,503,897 B budget, so `guard()` returned
`"memory budget"` before allocating. Step-time growth q26→q27 is 2.06× and
q25→q26 is 2.07× — smooth doubling, no spill signature (no >5× jump).

Monitor summary: 159 samples, min free RAM 14,040,825,856 B (41.21%), peak GPU
temp 45.38 °C, peak VRAM 6276 MiB / 8188 MiB (76.65%), `killed_by_monitor: null`.

## 3. Part B — WSL2 tests and CPU ramp

### 3.1 Test suite

Command inside `/home/athena/qhybrid-burgers`:

```bash
.venv/bin/python -m unittest discover -s tests -v
```

Result (`results/wsl_tests_verbose.log`):

```text
Ran 19 tests in 14.169s

OK
```

**19 tests passed, 0 failed, 0 skipped.** Both Linux-only `HardLimit` tests ran
and passed:

- `HardLimit.test_guard_prevents_crash_under_hard_limit` — **PASS**
- `HardLimit.test_without_guard_oom_is_caught_not_crash` — **PASS**

This is the same 19-test suite as Windows, with the two skips resolved.

### 3.2 CPU ramp with `--push-to-limit`

Command inside WSL2:

```bash
.venv/bin/python burgers/run_burgers.py --mode ramp --max-minutes 6 --push-to-limit --out results
```

| Item | Value |
|---|---|
| `qubit_device` | `cpu` |
| Burgers largest grid / stop | 4096 / `reached cap` |
| Largest qubit count | **27** (20 steps, q = 8…27, 1-qubit steps) |
| Qubit stop reason | `time budget (predicted next step too long)` |
| `seconds` values | **all >= 0** (min 0.0, negative count **0**) |

Burgers stage (CPU, NumPy):

| Grid | Seconds | `est_bytes` |
|---:|---:|---:|
| 64 | 0.043 | 491,520 |
| 128 | 0.039 | 983,040 |
| 256 | 0.065 | 1,966,080 |
| 512 | 0.160 | 3,932,160 |
| 1024 | 0.407 | 7,864,320 |
| 2048 | 1.995 | 15,728,640 |
| 4096 | 6.927 | 31,457,280 |

Qubit stage (CPU, NumPy):

| Qubits | Seconds | `bytes` |
|---:|---:|---:|
| 21 | 0.252 | 50,331,648 |
| 22 | 0.535 | 100,663,296 |
| 23 | 1.259 | 201,326,592 |
| 24 | 2.813 | 402,653,184 |
| 25 | 5.843 | 805,306,368 |
| 26 | 12.833 | 1,610,612,736 |
| 27 | 28.307 | 3,221,225,472 |

Every `"seconds"` field in `results/wsl_ramp_report.json` (20 qubit steps and 7
Burgers grids) is `>= 0`; the smallest is `0.0` (q = 8–13), and there are no
negative values. This directly rechecks the anomaly seen in verification #3
(q = 23 reported `-0.444` s): with the `time.monotonic()` change in `090c3f3`,
the wall clock moving backwards no longer produces negative step times, and the
guard clamps `last_s` at 0. At the q = 28 candidate, elapsed time plus predicted
next-step time (`28.307 × 4.5 ≈ 127 s`) exceeds the 360 s stage budget, so the
real `time budget (predicted next step too long)` guard ended the ramp.

## 4. Answers to the specific questions

**(a) Probe with limits 2, 3, 4 — what were `largest_ok_qubits`, `stop_reason`, and did each print `PASS`?**

| Limit | `largest_ok_qubits` | `stop_reason` | `PASS` |
|---:|---:|---|---|
| 2 | 25 | `out of memory (caught) at 26 qubits` | Yes |
| 3 | 26 | `out of memory (caught) at 27 qubits` | Yes |
| 4 | 26 | `out of memory (caught) at 27 qubits` | Yes |

The live `except MemoryError` → `"out of memory (caught)"` path is now exercised
for real, not only by unit tests, at three different capped pool sizes, and each
run ended cleanly with exit 0 and no monitor intervention.

**(b) Does the 0.85 ramp still end at 27 qubits on `memory budget`?**

**Yes.** `Qubits stopped: memory budget | largest: 27`, with q = 27 measured at
5,905,580,032 B exactly as predicted and the q = 28 candidate rejected at
11,811,160,064 B > 6,333,503,897 B budget.

**(c) Are all WSL CPU-ramp `seconds` values non-negative?**

**Yes.** All 27 step/grid `seconds` values are `>= 0` (minimum 0.0, zero
negatives), confirming the monotonic-timing fix. The WSL ramp also went one
qubit further than verification #3 (q = 27 vs q = 26) before the real time
budget stopped it.

## 5. Fixes required

**None.** All 19 tests pass on both platforms (2 expected Linux-only skips on
Windows), all three OOM probes caught live OOM and printed `PASS`, the Windows
0.85 ramp ended on the harness's own `memory budget` guard at q = 27, and the
WSL CPU ramp produced no negative step times. No source or test files were
modified on `test-Prady-4`; no guard was disabled, weakened, or bypassed in
`run_burgers.py`; the probe's guard bypass is confined to `oom_probe.py`'s own
process and its capped CuPy pool, as designed.

## 6. Not tested

- **q >= 28 on this GPU:** blocked by the `memory budget` guard on the 8 GiB
  RTX 4060 Laptop GPU (needs 11.81 GB vs 6.33 GB budget); no larger GPU available.
- **Physical-VRAM OOM / driver TDR:** the probe used a capped CuPy pool far
  below real VRAM, so a true device-memory exhaustion was not induced; the ramp
  guard prevents it by design.
- **GPU path under WSL2:** no NVIDIA driver/CUDA/CuPy inside WSL, so WSL ran the
  CPU qubit path only (`qubit_device: "cpu"`).
- **Live time-budget and free-RAM/temperature guard trips on Windows:** no
  Windows run hit those guards; the WSL CPU ramp did hit the real time-budget
  guard at q = 28.
- **Burgers grid > 4096:** `n_cap` remains hardcoded at 4096.
- **Multi-GPU, macOS/MPS, AMD/ROCm, CPU-only hosts without CUDA/CuPy.**
- **Long-duration/default-budget runs:** used `--max-minutes 6` (both
  platforms), not the default 10 minutes.
- **Out-of-scope components:** neural-operator and quantum-adapter comparisons.

## 7. Evidence files

All paths relative to the repository root:

- `results/REPORT_Prady_4.md` — this report
- `results/win_tests.log` — Windows verbose 19-test run (17 OK, 2 skipped)
- `results/wsl_tests_verbose.log` — WSL2 verbose 19-test run (19 OK, 0 skipped)
- `results/probe2.out.log`, `results/probe2.err.log`, `results/probe2.monitor.json` — OOM probe, 2 GiB pool
- `results/probe3.out.log`, `results/probe3.err.log`, `results/probe3.monitor.json` — OOM probe, 3 GiB pool
- `results/probe4.out.log`, `results/probe4.err.log`, `results/probe4.monitor.json` — OOM probe, 4 GiB pool
- `results/ramp_win.out.log`, `results/ramp_win.err.log`, `results/ramp_win.monitor.json` — Windows 0.85 ramp
- `results/Prady_report.json` — Windows 0.85 ramp harness report (q = 27, `memory budget`)
- `results/wsl_ramp.out.log`, `results/wsl_ramp_report.json` — WSL2 CPU ramp
