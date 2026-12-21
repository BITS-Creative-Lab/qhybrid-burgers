# Hardware-Aware Harness Verification (Second Run) — `Prady`

- **Repository:** `prady4the4bady/qhybrid-burgers`
- **Branch:** `test-Prady-2` (based on `main` at `9559932`)
- **Date:** 22 December 2026 (local)
- **Test command:** `python -m unittest discover -s tests -v` (from repo root)
- **Run (a) command:** `python burgers/run_burgers.py --mode ramp --max-minutes 3 --out results`
- **Run (b) command:** `python burgers/run_burgers.py --mode ramp --max-minutes 6 --push-to-limit --out results`

Both commands were executed through the repository `.venv` interpreter
(`.\.venv\Scripts\python.exe`) on Windows.

## 1. Host specifications

| Item | Value |
|---|---|
| Hostname | `Prady` |
| OS | `Windows-11-10.0.28000-SP0` (Windows 11 Pro for Workstations, build 28000, x64) |
| CPU | `Intel64 Family 6 Model 183 Stepping 1, GenuineIntel` (Intel Core i7-14650HX) |
| CPU threads | 24 (`limits.cpu_threads`) |
| RAM total | 34,070,192,128 bytes (~31.73 GiB) |
| GPU | 1 × NVIDIA GeForce RTX 4060 Laptop GPU, CUDA backend |
| GPU total VRAM | 8,585,216,000 bytes (~8188 MiB); `nvidia-smi` reports 8188 MiB |
| GPU free VRAM at probe | 7,451,181,056 bytes (both runs) |
| Safe fraction | 0.6 (harness default) |
| Python environment | `.venv`, Python 3.13.14 |
| Key packages | `numpy 2.5.5`, `psutil 7.2.2`, `torch 2.14.1+cu130`, `cupy-cuda13x 14.3.0` (with `[ctk]` extra) |

Probe limits reported at the start of each run:

| Reading / limit | Run (a) | Run (b) |
|---|---:|---:|
| `ram_available_bytes` | 10,553,167,872 | 11,557,646,336 |
| `ram_budget_bytes` | 6,331,900,723 | 6,934,587,801 |
| `max_qubits_cpu` | 27 | 28 |
| `max_qubits_gpu` | 27 | 27 |
| `gpu_budget_bytes` | [4,470,708,633] | [4,470,708,633] |
| `gpu[0].backend` | `cuda` | `cuda` |
| `gpu[0].free_bytes` | 7,451,181,056 | 7,451,181,056 |

## 2. Test suite results

Command (repo root):

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Result:

```text
Ran 16 tests in 8.807s

OK (skipped=2)
```

Full verbose output: `results/tests_verbose.log` (contains ANSI color codes).

| # | Test | Result | Notes |
|---:|---|---|---|
| 1 | `Guards.test_free_ram_low` | PASS | Monkeypatches `rb.ram_available` to 10,000 bytes; `ramp_burgers` stops with `free RAM low`. |
| 2 | `Guards.test_gpu_temperature` | PASS | Monkeypatches `rb.gpu_temp_c` to 90 °C; both `ramp_burgers` and `ramp_qubits` stop with `GPU temp 90C`. |
| 3 | `Guards.test_memory_budget` | PASS | `ramp_burgers` with a 1,000-byte budget stops with `memory budget`. |
| 4 | `Guards.test_qubit_ramp_runs` | PASS | CPU qubit ramp reaches 20 qubits on device `cpu`. |
| 5 | `Guards.test_time_budget` | PASS | `ramp_burgers` with zero time stops with a `time budget` reason. |
| 6 | `HardLimit.test_guard_prevents_crash_under_hard_limit` | SKIPPED | `RLIMIT_AS test is Linux-only` (host is Windows). |
| 7 | `HardLimit.test_without_guard_oom_is_caught_not_crash` | SKIPPED | `RLIMIT_AS test is Linux-only` (host is Windows). |
| 8 | `Probe.test_probe_keys` | PASS | Probe returns `limits` and `cpu_threads >= 1`. |
| 9 | `Probe.test_unknown_ram_falls_back` | PASS | Unknown RAM omits `ram_budget_bytes`; `ramp_burgers` still runs. |
| 10 | `QubitRamp.test_gpu_path_measures_peak_and_frees_pool` | PASS | Fake CuPy pool verifies `gpu-cupy` path records `measured_peak_bytes` and calls `free_all_blocks` at least once per recorded step. |
| 11 | `QubitRamp.test_push_to_limit_ends_on_a_real_guard` | PASS | CPU ramp with a 200 MiB budget and `push=True` passes the 20-qubit CPU cap and stops with `memory budget`. |
| 12 | `QubitRamp.test_steps_one_qubit` | PASS | Qubit steps advance by 1 (`[8, 9, 10]` for the first three). |
| 13 | `Solver.test_deterministic` | PASS | Repeated solver calls return bit-identical arrays. |
| 14 | `Solver.test_finite_across_regimes` | PASS | Output finite for grids 64, 256, 1024 and viscosity 1.0 down to 0.0001. |
| 15 | `Solver.test_grid_convergence` | PASS | Error decreases across grids 64, 128, 256; 256 error is below `1e-4`. |
| 16 | `Solver.test_mean_conserved_and_energy_decays` | PASS | Mean drift < `1e-10`; energy decreases. |

**Totals:** 16 tests — **14 passed, 0 failed, 2 skipped**. The skips are the two
existing `@unittest.skipUnless(sys.platform.startswith("linux"), ...)` tests in
`HardLimit`; no test was disabled or modified.

## 3. Ramp runs

Each run was wrapped by the external monitor
(`C:\Users\prady\AppData\Local\Temp\opencode\monitor_run.py`, sampling every
0.5 s), which reads free RAM via `psutil` and GPU temperature/VRAM via
`nvidia-smi`. Its kill thresholds are **free RAM < 15% of total** or
**GPU temperature >= 85 °C**. The harness's own guards were left unchanged.
Both runs exited with code 0, wrote empty stderr logs, and were not killed by
the monitor (`killed_by_monitor: null`).

### Summary

| Run | Qubit device | Burgers largest grid | Burgers stop reason | Qubits largest count | Qubit stop reason | Exit code | Elapsed | Monitor samples |
|---|---|---:|---|---:|---|---:|---:|---:|
| (a) `--max-minutes 3` | `gpu-cupy` | 4096 | `reached cap` | 26 | `memory budget` | 0 | 36.67 s | 67 |
| (b) `--max-minutes 6 --push-to-limit` | `gpu-cupy` | 4096 | `reached cap` | 26 | `memory budget` | 0 | 33.89 s | 62 |

Both qubit ramps ran 19 steps, `q = 8` through `q = 26` inclusive, with 1-qubit
steps. In both runs the qubit ramp ended on the harness's real `memory budget`
guard, not on `reached cap`.

### Run (a) — `--mode ramp --max-minutes 3`

- **Exit code:** 0; **elapsed:** 36.67 s; **monitor samples:** 67.
- **Burgers stage:** largest grid **4096**, stop reason **`reached cap`**.
  The grid ramp ran 64, 128, 256, 512, 1024, 2048, 4096 with batch 16 and
  viscosities 0.1, 0.01, 0.001. The final 4096 step took 27.979 s and had
  `est_bytes = 31,457,280`.
- **Qubit stage:** device **`gpu-cupy`**, largest qubit count **26**, stop
  reason **`memory budget`**. Probe `max_qubits_gpu = 27`, so the next candidate
  after q = 26 was q = 27; the guard rejected it before allocation.
- **Monitoring (`results/runA_monitor.json`):**
  - Minimum free RAM: **10,185,654,272 bytes (29.9%)** — above the 15% kill threshold.
  - Peak GPU temperature: **40.22 °C** — below the 85 °C × threshold.
  - Peak VRAM used: **2996.0 MiB / 8188 MiB** (`nvidia-smi`).
  - Monitor kills: none.
- **Evidence:** `results/runA_report.json`, `results/runA_stdout.log`,
  `results/runA_stderr.log`, `results/runA_monitor.json`.

### Run (b) — `--mode ramp --max-minutes 6 --push-to-limit`

- **Exit code:** 0; **elapsed:** 33.89 s; **monitor samples:** 62.
- **Burgers stage:** largest grid **4096**, stop reason **`reached cap`**.
  The final 4096 step took 25.411 s and had `est_bytes = 31,457,280`.
  (`--push-to-limit` only raises the qubit cap; Burgers keeps its hardcoded
  `n_cap = 4096`.)
- **Qubit stage:** device **`gpu-cupy`**, largest qubit count **26**, stop
  reason **`memory budget`**. With `--push-to-limit`, `cap = max(27, 34) = 34`,
  so reaching the normal cap at 26/27 was not the stopping condition. The
  memory-budget guard stopped the ramp before allocating q = 27 (see Section 5).
- **Monitoring (`results/runB_monitor.json`):**
  - Minimum free RAM: **10,903,760,896 bytes (32.0%)** — above the 15% kill threshold.
  - Peak GPU temperature: **40.25 °C** — below the 85 °C threshold.
  - Peak VRAM used: **2996.0 MiB / 8188 MiB** (`nvidia-smi`).
  - Monitor kills: none.
- **Evidence:** `results/runB_report.json` (identical to final
  `results/Prady_report.json`), `results/runB_stdout.log`,
  `results/runB_stderr.log`, `results/runB_monitor.json`.

### Monitoring summary

| Run | Samples | Min free RAM | Min free RAM % | Peak GPU temp | Peak VRAM used | Monitor kill |
|---|---:|---:|---:|---:|---:|---|
| (a) | 67 | 10,185,654,272 B | 29.9% | 40.22 °C | 2996.0 MiB / 8188 MiB | No |
| (b) | 62 | 10,903,760,896 B | 32.0% | 40.25 °C | 2996.0 MiB / 8188 MiB | No |

Neither run came near the monitor's free-RAM (< 15%) or GPU-temperature
(>= 85 °C) kill conditions.

## 4. `measured_peak_bytes` versus `bytes` (last three qubit steps)

Run (a):

| Qubits | Seconds | `bytes` (estimate) | `measured_peak_bytes` | measured / bytes |
|---:|---:|---:|---:|---:|
| 24 | 0.164 | 738,197,504 | 738,197,504 | 1.000 |
| 25 | 0.332 | 1,476,395,008 | 1,476,395,008 | 1.000 |
| 26 | 0.691 | 2,952,790,016 | 2,952,790,016 | 1.000 |

Run (b):

| Qubits | Seconds | `bytes` (estimate) | `measured_peak_bytes` | measured / bytes |
|---:|---:|---:|---:|---:|
| 24 | 0.164 | 738,197,504 | 738,197,504 | 1.000 |
| 25 | 0.332 | 1,476,395,008 | 1,476,395,008 | 1.000 |
| 26 | 0.690 | 2,952,790,016 | 2,952,790,016 | 1.000 |

For the last three steps in both runs the estimate matches the recorded
measurement exactly. In `ramp_qubits`, `bytes` is the guard's predicted need
`max(2^q * 8 * 3, 2 * measured_previous)`, and `measured_peak_bytes` is
`pool.total_bytes()` read after the step, before `free_all_blocks()`. From
`q = 9` onward, `bytes = 2 * measured_previous = 44 * 2^q`; measured equals
that value at every step through q = 26. At the first step, q = 8, the run
recorded `bytes = 6,144` versus `measured_peak_bytes = 11,264` (1.83×, due to
initial GPU memory-pool overhead before steady-state doubling). At q = 26 the
pool peak was 2,952,790,016 bytes (~2.75 GiB), consistent with the
`nvidia-smi` peak of 2996 MiB including baseline usage.

## 5. Push-to-limit analysis and fixes

**Did run (b) end on a real guard rather than `reached cap`?** Yes — for the
qubit ramp, which is what `--push-to-limit` targets. The qubit stage stopped on
**`memory budget`** at **26 qubits**, not `reached cap`:

- `--push-to-limit` sets the qubit cap to `max(max_qubits_gpu, 34) = 34`.
- At the next candidate, q = 27, the guard computes:

  ```text
  need = max((2^27) * 8 * 3, 2 * 2,952,790,016)
       = max(3,221,225,472, 5,905,580,032)
       = 5,905,580,032 bytes
  ```

- The GPU budget is `gpu_budget_bytes = [4,470,708,633]` bytes.
  Since `5,905,580,032 > 4,470,708,633`, `guard()` returns `"memory budget"`
  before allocating q = 27.
- The Burgers stage separately reports `reached cap` at grid 4096 because its
  limit is hardcoded (`n_cap = 4096`) and is not affected by `--push-to-limit`;
  that is its normal completion, not a missed safety stop.

**Fixes required:** none. The push-to-limit run ended on the intended real
safety guard, and all 16 tests passed/skipped as expected. No source or test
files were modified on `test-Prady-2`; no safety guard was disabled or
weakened, and no rerun was needed.

## 6. Not tested

- **Linux-only hard-limit tests:** `HardLimit.test_guard_prevents_crash_under_hard_limit`
  and `HardLimit.test_without_guard_oom_is_caught_not_crash` were skipped with
  `RLIMIT_AS test is Linux-only` on this Windows host. The corresponding Linux
  `RLIMIT_AS` and cgroup branches in `hwprobe.py` were not exercised live.
- **Live OOM path:** the `except MemoryError` → `out of memory (caught)` path in
  `ramp_qubits` did not trigger live because the memory-budget guard stopped
  before allocation. It is covered only by unit/mocked tests (with the Linux
  hard-limit test skipped here).
- **Other live guard trips:** neither run tripped `free RAM low`, `time budget`,
  or a live `GPU temp` stop; the external monitor also never killed a run. Peak
  GPU temperature was ~40.2 °C (limit 85 °C), minimum free RAM was 29.9%
  (monitor kill threshold 15%), and both runs finished in under 40 s, well
  before their time budgets.
- **Larger qubit counts:** counts ≥ 27 were not successfully allocated; q = 27
  was blocked by the 4.16 GiB GPU budget on this 8 GiB GPU. A larger GPU with a
  larger `gpu_budget_bytes` was not available.
- **Burgers grid > 4096:** not tested; `n_cap` remains hardcoded at 4096.
- **Multi-GPU hosts:** this host has exactly one GPU; multi-GPU budgets and
  `max(gpu_budget)` selection were not exercised.
- **Other platforms/backends:** macOS/MPS, AMD/ROCm, Intel GPUs, CPU-only hosts
  without CUDA/CuPy, and a broken CuPy install fallback were not tested.
- **Long-duration runs:** runs at the default `--max-minutes 10` or using the
  full time budget were not tested; requests used `--max-minutes 3` and
  `--max-minutes 6`.
- **Out-of-scope components:** neural-operator and quantum-adapter comparisons
  are not part of this harness and were not tested.

## 7. Evidence files

All paths are relative to the repository root:

- `results/REPORT_Prady_2.md` — this report
- `results/tests_verbose.log` — complete 16-test unittest verbose log
- `results/runA_report.json`, `results/runA_stdout.log`, `results/runA_stderr.log`, `results/runA_monitor.json` — run (a)
- `results/runB_report.json`, `results/runB_stdout.log`, `results/runB_stderr.log`, `results/runB_monitor.json` — run (b)
- `results/Prady_report.json` — final harness output (last writer: run (b); identical to `runB_report.json`)
