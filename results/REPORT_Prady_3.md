# Hardware-Aware Harness Verification (Third Run — WSL2 Hard Limits + GPU Limit Pushing) — `Prady`

- **Repository:** `prady4the4bady/qhybrid-burgers`
- **Branch:** `test-Prady-3` (based on `main` at `9559932`)
- **Date:** 22 December 2026 (local)
- **Part A (WSL2, CPU only):** `python -m unittest discover -s tests -v` and
  `python burgers/run_burgers.py --mode ramp --max-minutes 3 --push-to-limit --out results`
  inside WSL2 Ubuntu-24.04 (repo clone at `/home/athena/qhybrid-burgers`).
- **Part B (Windows, GPU with CuPy):** three runs of
  `python burgers/run_burgers.py --mode ramp --max-minutes 6 --push-to-limit --safe-fraction <f> --out results`
  with `f = 0.85`, then `0.92`, then `0.97`, using `.\.venv\Scripts\python.exe`.

Both the Windows harness runs and the WSL runs left the harness source and its
guards untouched. Part B runs were wrapped by the same external monitor script
as prior verifications (`C:\Users\prady\AppData\Local\Temp\opencode\monitor_run.py`,
0.5 s sampling), which kills the child on free RAM < 15% of total, GPU
temperature >= 85 °C, VRAM used > 97% of total, or a single run exceeding
8 minutes.

## 1. Host and environment specifications

### 1.1 Windows host (Part B)

| Item | Value |
|---|---|
| Hostname | `Prady` |
| OS | `Windows-11-10.0.28000-SP0` (Windows 11 Pro for Workstations, build 28000, x64) |
| CPU | `Intel64 Family 6 Model 183 Stepping 1, GenuineIntel` (Intel Core i7-14650HX) |
| CPU threads | 24 |
| RAM total | 34,070,192,128 bytes (~31.73 GiB) |
| GPU | 1 × NVIDIA GeForce RTX 4060 Laptop GPU, CUDA backend (`backend: cuda`) |
| GPU total VRAM | 8,585,216,000 bytes (~8188 MiB as reported by `nvidia-smi`) |
| GPU free VRAM at each probe | 7,451,181,056 bytes (all three runs) |
| Python environment | `.venv`, Python 3.13.14 |
| Key packages | `numpy 2.5.5`, `psutil 7.2.2`, `cupy-cuda13x 14.3.0`, `torch 2.14.1+cu130` |

### 1.2 WSL2 environment (Part A)

| Item | Value |
|---|---|
| Distribution | Ubuntu 24.04 under WSL2 |
| OS string | `Linux-6.18.58.1-microsoft-standard-WSL2-x86_64-with-glibc2.39` |
| CPU architecture / threads | x86_64; 12 threads visible to WSL |
| RAM total | 12,543,868,928 bytes (~11.68 GiB) |
| RAM available at probe | 11,851,997,184 bytes (~11.04 GiB) |
| GPU visibility | RTX 4060 Laptop GPU visible only through `/usr/lib/wsl/lib/nvidia-smi` (`backend: nvidia-smi`), total 8,585,740,288 B, free 8,243,904,512 B. No NVIDIA driver, CUDA, CuPy or PyTorch was installed inside WSL; no `/dev/nvidia*` device was used. |
| Python environment | `.venv` in `/home/athena/qhybrid-burgers`, Python 3.12.3 |
| Key packages | `numpy 2.5.5`, `psutil 7.2.2` only |

The WSL probe therefore computed a CPU qubit budget (`max_qubits_cpu = 28`)
from the 12,543,868,928 B RAM with `safe_fraction = 0.6`
(`ram_budget_bytes = 7,111,198,310`); its `gpu_budget_bytes` reading
(`[4,946,342,707]`, `max_qubits_gpu = 27`) came from the nvidia-smi device
listing but was not used by the ramp, which ran on `qubit_device: "cpu"`.

## 2. Part A — WSL2 tests and CPU ramp

### 2.1 Test suite (Linux-only hard-limit tests included)

Command, run from `/home/athena/qhybrid-burgers` inside WSL2:

```bash
. .venv/bin/activate
python -m unittest discover -s tests -v
```

Result:

```text
Ran 16 tests in 18.200s

OK
```

All **16 tests passed, 0 failed, 0 skipped** on Linux. In particular the two
`HardLimit` tests that were skipped on Windows in the prior verification ran
and passed here:

- `HardLimit.test_guard_prevents_crash_under_hard_limit` — **PASS**
- `HardLimit.test_without_guard_oom_is_caught_not_crash` — **PASS**

Full verbose log: `results/wsl_tests_verbose.log`.

| # | Test | Result (WSL2 Linux) |
|---:|---|---|
| 1 | `Guards.test_free_ram_low` | PASS |
| 2 | `Guards.test_gpu_temperature` | PASS |
| 3 | `Guards.test_memory_budget` | PASS |
| 4 | `Guards.test_qubit_ramp_runs` | PASS |
| 5 | `Guards.test_time_budget` | PASS |
| 6 | `HardLimit.test_guard_prevents_crash_under_hard_limit` | PASS |
| 7 | `HardLimit.test_without_guard_oom_is_caught_not_crash` | PASS |
| 8 | `Probe.test_probe_keys` | PASS |
| 9 | `Probe.test_unknown_ram_falls_back` | PASS |
| 10 | `QubitRamp.test_gpu_path_measures_peak_and_frees_pool` | PASS |
| 11 | `QubitRamp.test_push_to_limit_ends_on_a_real_guard` | PASS |
| 12 | `QubitRamp.test_steps_one_qubit` | PASS |
| 13 | `Solver.test_deterministic` | PASS |
| 14 | `Solver.test_finite_across_regimes` | PASS |
| 15 | `Solver.test_grid_convergence` | PASS |
| 16 | `Solver.test_mean_conserved_and_energy_decays` | PASS |

### 2.2 CPU ramp

Command inside WSL2:

```bash
python burgers/run_burgers.py --mode ramp --max-minutes 3 --push-to-limit --out results
```

| Item | Value |
|---|---|
| `qubit_device` | `cpu` |
| Burgers largest grid | 4096 (grids 64, 128, 256, 512, 1024, 2048, 4096) |
| Burgers stop reason | `reached cap` |
| Largest qubit count | **26** (steps q = 8 through q = 26, 19 steps of 1 qubit) |
| Qubit stop reason | **`time budget (predicted next step too long)`** |
| `max_qubits_cpu` limit | 28 (cap raised to `max(28, 34) = 34` by `--push-to-limit`; the real time guard ended the ramp) |

Burgers stage (CPU, NumPy):

| Grid | Seconds | `est_bytes` |
|---:|---:|---:|
| 64 | 0.036 | 491,520 |
| 128 | 0.041 | 983,040 |
| 256 | 0.068 | 1,966,080 |
| 512 | 0.138 | 3,932,160 |
| 1024 | 0.697 | 7,864,320 |
| 2048 | 2.423 | 15,728,640 |
| 4096 | 12.397 | 31,457,280 |

Qubit stage (CPU, NumPy), selected steps (q = 8–18 each took ≤ 0.033 s):

| Qubits | Seconds | `bytes` (predicted need) |
|---:|---:|---:|
| 19 | 0.072 | 12,582,912 |
| 20 | 0.165 | 25,165,824 |
| 21 | 0.342 | 50,331,648 |
| 22 | 0.671 | 100,663,296 |
| 23 | **-0.444** | 201,326,592 |
| 24 | 3.038 | 402,653,184 |
| 25 | 6.587 | 805,306,368 |
| 26 | 14.369 | 1,610,612,736 |

Stop reason at the next candidate q = 27: elapsed time at that point (~39 s
of the 90 s per-stage budget) plus predicted next-step time
`14.369 s × 4.5 ≈ 64.7 s` exceeds 90 s, so `guard()` returns
`time budget (predicted next step too long)` before allocating q = 27. That is
the intended real guard.

**Anomaly disclosed:** step q = 23 reports `seconds: -0.444`. This is a
negative wall-clock difference (`time.time()` after the step was earlier than
before it), almost certainly a WSL2 guest clock adjustment during the run. It
did not cause a false stop — at q = 24 `guard()` uses the previous step time
in the permissive direction (`elapsed + (-0.444 × 4.5)`), and subsequent steps
returned to normal positive durations. No harness code was changed or rerun to
hide it; the raw value is preserved in `results/partA_wsl_cpu_report.json`.

## 3. Part B — Windows GPU limit-pushing runs

Commands (run one at a time from the repo root, each in a fresh process,
with the browser and other GPU applications closed beforehand; `nvidia-smi`
showed 0 MiB used before starting):

```powershell
.\.venv\Scripts\python.exe -X utf8 burgers\run_burgers.py --mode ramp --max-minutes 6 --push-to-limit --safe-fraction 0.85 --out results
.\.venv\Scripts\python.exe -X utf8 burgers\run_burgers.py --mode ramp --max-minutes 6 --push-to-limit --safe-fraction 0.92 --out results
.\.venv\Scripts\python.exe -X utf8 burgers\run_burgers.py --mode ramp --max-minutes 6 --push-to-limit --safe-fraction 0.97 --out results
```

All three exited with code 0, wrote empty stderr logs (0 bytes), were not
killed by the monitor (`killed_by_monitor: null`), and produced no display
glitch, driver reset, or step time exceeding 5× the previous step. Therefore
the protocol allowed proceeding 0.85 → 0.92 → 0.97. No run printed or recorded
`"out of memory (caught)"`.

### 3.1 Summary

| Run | `--safe-fraction` | `ram_available_bytes` (probe) | `ram_budget_bytes` | `gpu_budget_bytes` | `max_qubits_cpu` | `max_qubits_gpu` | Qubit device | Burgers largest grid / stop | Largest qubit count | Qubit stop reason | Exit code | Elapsed | Monitor samples |
|---|---:|---:|---:|---:|---:|---:|---|---|---:|---|---:|---:|---:|
| 085 | 0.85 | 20,474,437,632 | 17,403,271,987 | 6,333,503,897 | 29 | 27 | `gpu-cupy` | 4096 / `reached cap` | **27** | **`memory budget`** | 0 | 39.08 s | 68 |
| 092 | 0.92 | 22,932,750,336 | 21,098,130,309 | 6,855,086,571 | 29 | 28 | `gpu-cupy` | 4096 / `reached cap` | **27** | **`memory budget`** | 0 | 37.49 s | 66 |
| 097 | 0.97 | 23,011,246,080 | 22,320,908,697 | 7,227,645,624 | 29 | 28 | `gpu-cupy` | 4096 / `reached cap` | **27** | **`memory budget`** | 0 | 36.44 s | 63 |

All three runs executed 20 qubit steps, q = 8 through q = 27 inclusive, with
1-qubit steps. `--push-to-limit` raised the qubit cap to `max(max_qubits_gpu, 34) = 34`,
so none of the runs stopped at the normal `max_qubits_gpu` cap; all three
stopped on the real `memory budget` guard at the next candidate q = 28.

Burgers stages (GPU/CuPy), grid 64–4096, `reached cap`:

| Run | Grid 2048 seconds | Grid 4096 seconds | Grid 4096 `est_bytes` |
|---|---:|---:|---:|
| 085 | 1.930 | 27.861 | 31,457,280 |
| 092 | 1.853 | 27.183 | 31,457,280 |
| 097 | 1.847 | 25.401 | 31,457,280 |

### 3.2 `measured_peak_bytes` versus `bytes` (last three qubit steps)

For every step `bytes` is the guard's predicted need
`max(2^q * 8 * 3, 2 * measured_previous)`; `measured_peak_bytes` is CuPy's
`pool.total_bytes()` recorded after the step, before `free_all_blocks()`.

Run 085 (`--safe-fraction 0.85`):

| Qubits | Seconds | `bytes` (estimate) | `measured_peak_bytes` | measured / bytes |
|---:|---:|---:|---:|---:|
| 25 | 0.332 | 1,476,395,008 | 1,476,395,008 | 1.000 |
| 26 | 0.689 | 2,952,790,016 | 2,952,790,016 | 1.000 |
| 27 | 1.427 | 5,905,580,032 | 5,905,580,032 | 1.000 |

Run 092 (`--safe-fraction 0.92`):

| Qubits | Seconds | `bytes` (estimate) | `measured_peak_bytes` | measured / bytes |
|---:|---:|---:|---:|---:|
| 25 | 0.332 | 1,476,395,008 | 1,476,395,008 | 1.000 |
| 26 | 0.690 | 2,952,790,016 | 2,952,790,016 | 1.000 |
| 27 | 1.428 | 5,905,580,032 | 5,905,580,032 | 1.000 |

Run 097 (`--safe-fraction 0.97`):

| Qubits | Seconds | `bytes` (estimate) | `measured_peak_bytes` | measured / bytes |
|---:|---:|---:|---:|---:|
| 25 | 0.333 | 1,476,395,008 | 1,476,395,008 | 1.000 |
| 26 | 0.689 | 2,952,790,016 | 2,952,790,016 | 1.000 |
| 27 | 1.426 | 5,905,580,032 | 5,905,580,032 | 1.000 |

From q = 9 onward the predicted `bytes` equals `2 * measured_previous` and
matches the measured pool peak exactly at every recorded step through q = 27
(only the initial q = 8 step differs: `bytes = 6,144` vs
`measured_peak_bytes = 11,264`, from initial pool overhead). Step-time ratio
q27/q26 is 2.07 in all three runs (1.427/0.689, 1.428/0.690, 1.426/0.689),
and q26/q25 is ~2.07–2.08 — smooth doubling, not a sudden slowdown.

### 3.3 Monitoring

External monitor thresholds: kill on free RAM < 15% of total, GPU temp
>= 85 °C, VRAM used > 97% of total, or run > 8 minutes.

| Run | Samples | Min free RAM | Min free RAM % | Peak GPU temp | Peak VRAM used | Monitor kill |
|---|---:|---:|---:|---:|---:|---|
| 085 | 68 | 20,138,356,736 B | 59.11% | 41.94 °C | 5717.0 MiB / 8188 MiB (69.8%) | No |
| 092 | 66 | 22,270,320,640 B | 65.37% | 42.00 °C | 5717.0 MiB / 8188 MiB (69.8%) | No |
| 097 | 63 | 22,367,199,232 B | 65.65% | 42.17 °C | 5717.0 MiB / 8188 MiB (69.8%) | No |

No run approached the monitor's free-RAM, GPU-temperature, VRAM or
8-minute kill conditions. All three finished in under 40 s with ~42 °C peak
GPU temperature and 5717 MiB peak VRAM used (the q = 27 CuPy pool peak of
5,905,580,032 B = 5,632.0 MiB plus ~85 MiB baseline GPU usage). Windows
System event logs were checked after the runs and showed no display driver
reset/TDR events. Task Manager's "Shared GPU memory" counter was not directly
sampled; spill assessment relies on `nvidia-smi`, `psutil` free RAM, the
external monitor, step timing, and System logs.

## 4. Answers to the specific questions

**(a) Did q = 27 allocate, and was its measured peak near 5.9 GB as predicted?**

**Yes, in all three runs.** At q = 27 the guard predicted
`need = max(2^27 × 8 × 3, 2 × 2,952,790,016) = max(3,221,225,472, 5,905,580,032) = 5,905,580,032 bytes`
(~5.91 GB decimal, ~5.50 GiB). With `--safe-fraction` 0.85 / 0.92 / 0.97 the
GPU budgets were 6,333,503,897 / 6,855,086,571 / 7,227,645,624 bytes, all above
5,905,580,032, so q = 27 was allowed (under the default 0.6 budget of
4,470,708,633 bytes seen in verification #2 it would have been rejected).
All three runs allocated q = 27, completed the statevector step and norm
assertion, and recorded `measured_peak_bytes = 5,905,580,032` bytes — exactly
equal to the prediction, and "near 5.9 GB" as expected. The next candidate,
q = 28, would require `max(2^28 × 24, 2 × 5,905,580,032) = 11,811,160,064`
bytes, which exceeds all three GPU budgets, so `guard()` returned
`"memory budget"` before allocating it.

**(b) Did any run end on `"out of memory (caught)"`?**

**No.** None of the three Part B runs ended on `out of memory (caught)`
(exit code 0, empty stderr, stop reason `memory budget` at the q = 28
candidate in all three reports/stdout). The Qubit stage reported
`Qubits stopped: memory budget | largest: 27` each time. The OOM-catch path
was not exercised by these runs (it was covered by unit tests, including both
Linux-only `HardLimit` tests which passed in Part A).

**(c) Signs of Windows spilling GPU memory into system RAM?**

**No signs observed.** q = 27 stayed resident in VRAM: step time grew smoothly
with size (q25 0.332–0.333 s → q26 0.689–0.690 s → q27 1.426–1.428 s, a ~2.07×
ratio per qubit, far below the > 5× slowdown threshold that would suggest
paging), peak VRAM was 5717 MiB of 8188 MiB (69.8%, well under the 97%
threshold), GPU temperature stayed ~42 °C, system free RAM never fell below
59.11% (min 20.14 GB free on a 34.07 GB host), the monitor saw no abnormal
behavior, and the Windows System event log had no display driver reset/TDR
events after the runs. Caveat: Task Manager's per-process "Shared GPU memory"
counter was not directly sampled, so this conclusion is based on the
monitoring, timing scaling, and event-log evidence above rather than a
direct WDDM shared-memory reading.

## 5. Fixes required

**None.** All three Part B runs ended cleanly on the harness's own
`memory budget` guard (not on a crash, OOM, monitor kill, or abnormal
behavior), q = 27 allocated and measured exactly as predicted, and all 16
tests passed with 0 skipped in WSL2. No source or test files were modified on
`test-Prady-3`; no guard was disabled, weakened, or bypassed; no run was
retried at a higher fraction after an abnormal stop. The only new file
besides evidence artifacts is this report.

## 6. Not tested

- **Qubits ≥ 28 on GPU:** q = 28 was blocked by the `memory budget` guard on
  this 8 GiB RTX 4060 Laptop GPU (needs 11.81 GB vs budgets 6.33–7.23 GB); a
  larger GPU was not available.
- **Live OOM/crash under GPU pressure:** the `except MemoryError` →
  `"out of memory (caught)"` path was not triggered live in Part B because the
  budget guard stopped before allocation; it is covered only by the unit tests
  (including the two `HardLimit` tests, which passed in WSL2).
- **Live time-budget and free-RAM/temperature guard trips on Windows:** no
  Part B run hit those guards; the Part A WSL2 CPU ramp did hit the real
  `time budget (predicted next step too long)` guard at q = 26.
- **WSL2 GPU path:** no NVIDIA driver, CUDA, CuPy or PyTorch was installed in
  WSL2 (CPU-only ramp on `qubit_device: "cpu"`), so the `gpu-cupy` path was
  tested only on Windows.
- **Native Windows test suite:** tests were run in WSL2 Linux for this
  verification (to exercise the Linux-only `HardLimit` tests); they were not
  re-run natively on the Windows host in this session.
- **Task Manager shared GPU memory accounting:** no direct sampling of
  Windows "Shared GPU memory" was collected; spill conclusions rest on
  `nvidia-smi`, `psutil`, step timing, and event logs.
- **Burgers grid > 4096:** not tested; `n_cap` remains hardcoded at 4096.
- **Multi-GPU hosts, other backends/platforms:** macOS/MPS, AMD/ROCm, Intel
  GPUs, CPU-only hosts without CUDA/CuPy, and multi-GPU budget selection were
  not tested (host has one NVIDIA GPU).
- **Long-duration/default-budget runs:** runs used `--max-minutes 3` (WSL2)
  and `--max-minutes 6` (Windows), not the default 10 minutes.
- **Out-of-scope components:** neural-operator and quantum-adapter
  comparisons are not part of this harness and were not tested.

## 7. Evidence files

All paths are relative to the repository root:

- `results/REPORT_Prady_3.md` — this report
- `results/wsl_tests_verbose.log` — WSL2 verbose 16-test run (16 OK, 0 skipped)
- `results/partA_wsl_cpu_report.json` — Part A WSL2 CPU ramp report
- `results/run_085_report.json`, `results/run_085_stdout.log`, `results/run_085_stderr.log`, `results/run_085_monitor.json` — Part B run 085 (`--safe-fraction 0.85`)
- `results/run_092_report.json`, `results/run_092_stdout.log`, `results/run_092_stderr.log`, `results/run_092_monitor.json` — Part B run 092 (`--safe-fraction 0.92`)
- `results/run_097_report.json`, `results/run_097_stdout.log`, `results/run_097_stderr.log`, `results/run_097_monitor.json` — Part B run 097 (`--safe-fraction 0.97`)
- `results/Prady_report.json` — final harness output (last writer: run 097; identical to `run_097_report.json`)
