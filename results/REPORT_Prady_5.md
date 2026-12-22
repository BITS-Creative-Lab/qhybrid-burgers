# Hardware-Aware Harness Verification (Fifth Run — GPU Host-RAM Guard Isolation + `perf_counter` Timing) — `Prady`

- **Repository:** `prady4the4bady/qhybrid-burgers`
- **Branch:** `test-Prady-5` (based on `main` at `8a87f4f`, "Guard: GPU states ignore host-RAM check; perf_counter timing; 20 tests")
- **Date:** 22 December 2026 (local)
- **Part A (Windows, GPU with CuPy):** `python -m unittest discover -s tests -v`, two
  `python burgers/oom_probe.py <limit>` runs with `limit = 2`, `3`, and
  `python burgers/run_burgers.py --mode ramp --max-minutes 6 --push-to-limit --safe-fraction 0.85 --out results`,
  all using `.\.venv\Scripts\python.exe`.
- **Part B (WSL2, CPU only):** `python -m unittest discover -s tests -v`
  inside WSL2 Ubuntu-24.04 (repo clone at `/home/athena/qhybrid-burgers`).

No harness source or test file was modified during this verification. The only
guard bypass was inside the repo's own `burgers/oom_probe.py`, which by design
replaces `rb.guard` with a no-op and caps CuPy's pool (`CUPY_GPU_MEMORY_LIMIT`)
far below physical VRAM, so a real `cupy.cuda.memory.OutOfMemoryError` is raised
and caught in `ramp_qubits`. The production guard in `run_burgers.py` was
untouched and active for the 0.85 ramp. The probe and ramp runs were wrapped by
the external monitor (`C:\Users\prady\AppData\Local\Temp\opencode\monitor_run.py`,
0.5 s sampling), which kills the child on free RAM < 15% of total, GPU
temperature >= 85 °C, VRAM used > 97% of total, or a single run exceeding
8 minutes.

Changes already present on this branch relative to verification #4
(`090c3f3`): `guard()` takes `host_ram=True`, and `ramp_qubits` passes
`host_ram=(dev == "cpu")` so GPU states ignore the host-RAM check; timing in
`run_burgers.py` moved from `time.monotonic()` to `time.perf_counter()`; the
suite increased from 19 to 20 tests with
`Clock.test_gpu_state_is_not_limited_by_low_host_ram`, and
`Clock.test_negative_last_step_does_not_loosen_guard` was updated.

## 1. Host and environment specifications

### 1.1 Windows host (Part A)

| Item | Value |
|---|---|
| Hostname | `Prady` |
| OS | `Windows-11-10.0.28000-SP0` (Windows 11 Pro for Workstations, build 28000, x64) |
| CPU | `Intel64 Family 6 Model 183 Stepping 1, GenuineIntel` (Intel Core i7-14650HX) |
| CPU threads | 24 |
| RAM total | 34,070,192,128 bytes (~31.73 GiB) |
| RAM available at ramp probe | 15,077,568,512 bytes (~14.04 GiB) |
| GPU | 1 × NVIDIA GeForce RTX 4060 Laptop GPU, CUDA backend (`backend: cuda`) |
| GPU total VRAM | 8,585,216,000 bytes (~8188 MiB as reported by `nvidia-smi`) |
| GPU free VRAM at ramp probe | 7,451,181,056 bytes |
| Python environment | `.venv`, Python 3.13.14 |
| Key packages | `numpy 2.5.5`, `psutil 7.2.2`, `cupy-cuda13x 14.3.0`, `torch 2.14.1+cu130` |

### 1.2 WSL2 environment (Part B)

| Item | Value |
|---|---|
| Distribution | Ubuntu 24.04 under WSL2 |
| OS string | `Linux-6.18.58.1-microsoft-standard-WSL2-x86_64-with-glibc2.39` |
| CPU architecture / threads | x86_64; 12 threads visible to WSL |
| RAM total | 12,543,868,928 bytes (~11.68 GiB) |
| Python environment | `.venv` in `/home/athena/qhybrid-burgers`, Python 3.12.3 |
| Key packages | `numpy 2.5.5`, `psutil 7.2.2` only |

Only the test suite was run in WSL2 for verification #5; no WSL CPU or GPU ramp
was requested or run.

## 2. Part A — Windows tests, OOM probes, and 0.85 GPU ramp

### 2.1 Test suite

Command from the repo root:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Result:

```text
Ran 20 tests in 20.659s

OK (skipped=2)
```

**20 tests discovered, 18 passed, 2 skipped, 0 failed.** The two skips are the
`HardLimit` RLIMIT_AS tests, skipped on Windows by design
(`'RLIMIT_AS test is Linux-only'`); both run and pass in WSL2 (section 3).
Full log: `results/win_tests.log`.

| # | Test | Result (Windows) |
|---:|---|---|
| 1 | `Clock.test_gpu_state_is_not_limited_by_low_host_ram` | PASS |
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

The new `Clock.test_gpu_state_is_not_limited_by_low_host_ram` test passed on
both platforms, confirming that a GPU state is not rejected by the host-RAM
check, and the updated negative-last-step test also passed on both platforms.

### 2.2 Live OOM probe (`burgers/oom_probe.py`)

Each run was launched in a fresh process under the external monitor. Both runs
exited 0, wrote empty stderr logs, were not killed by the monitor, and printed
the `PASS` line. Full JSON outputs:

Limit **2 GiB** (`results/probe2.out.log`):

```json
{
  "device": "gpu-cupy",
  "pool_limit_gib": 2.0,
  "largest_ok_qubits": 25,
  "stop_reason": "out of memory (caught) at 26 qubits",
  "last_steps": [
    {"qubits": 23, "seconds": 0.081, "bytes": 369098752, "measured_peak_bytes": 369098752},
    {"qubits": 24, "seconds": 0.166, "bytes": 738197504, "measured_peak_bytes": 738197504},
    {"qubits": 25, "seconds": 0.338, "bytes": 1476395008, "measured_peak_bytes": 1476395008}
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
    {"qubits": 24, "seconds": 0.166, "bytes": 738197504, "measured_peak_bytes": 738197504},
    {"qubits": 25, "seconds": 0.336, "bytes": 1476395008, "measured_peak_bytes": 1476395008},
    {"qubits": 26, "seconds": 0.697, "bytes": 2952790016, "measured_peak_bytes": 2952790016}
  ]
}
```

| Limit | `largest_ok_qubits` | `stop_reason` | `PASS` printed | Exit | Elapsed | Monitor kill | Peak VRAM |
|---:|---:|---|---|---:|---:|---|---:|
| 2 GiB | **25** | `out of memory (caught) at 26 qubits` | **Yes** | 0 | 7.04 s | No | 2,294 MiB |
| 3 GiB | **26** | `out of memory (caught) at 27 qubits` | **Yes** | 0 | 7.66 s | No | 3,342 MiB |

The OOM point tracks the measured step peak against the pool cap: q = 25 needs
1,476,395,008 B (1.375 GiB), which fits in both pools; q = 26 needs
2,952,790,016 B (2.75 GiB), which fits under 3 GiB but not 2 GiB; q = 27 needs
5,905,580,032 B (5.50 GiB), which fits under neither cap. In both runs CuPy
raised `OutOfMemoryError` (a `MemoryError` subclass) inside `ramp_qubits`, the
harness caught it, appended `"out of memory (caught) at <q> qubits"`, returned
`stop_reason` cleanly, and the probe printed `PASS`. No physical VRAM pressure
occurred: peak VRAM used was 2,294 / 3,342 MiB of 8,188 MiB.

Monitor summaries for the probes:

| Limit | Samples | Min free RAM | Min free RAM % | Peak GPU temp | Peak VRAM used | Kill |
|---:|---:|---:|---:|---:|---:|---|
| 2 GiB | 12 | 12,932,263,936 B | 37.96% | 46.07 °C | 2,294 MiB / 8,188 MiB (28.0%) | No |
| 3 GiB | 13 | 13,879,148,544 B | 40.74% | 47.05 °C | 3,342 MiB / 8,188 MiB (40.8%) | No |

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
| `ram_available_bytes` (probe) | 15,077,568,512 |
| `ram_budget_bytes` | 12,815,933,235 |
| `gpu_budget_bytes` | **6,333,503,897** (0.85 × 7,451,181,056 free) |
| `max_qubits_cpu` / `max_qubits_gpu` | 28 / 27 (cap raised to 34 by `--push-to-limit`) |
| `qubit_device` | `gpu-cupy` |
| Burgers largest grid / stop | 4096 / `reached cap` |
| Largest qubit count | **27** (20 steps, q = 8…27, 1-qubit steps) |
| Qubit stop reason | **`memory budget`** |
| Exit code / elapsed | 0 / 101.14 s |
| Monitor kill | **None** |

Burgers stage (GPU/CuPy):

| Grid | Seconds | `est_bytes` |
|---:|---:|---:|
| 64 | 0.040 | 491,520 |
| 128 | 0.197 | 983,040 |
| 256 | 0.303 | 1,966,080 |
| 512 | 0.459 | 3,932,160 |
| 1024 | 1.367 | 7,864,320 |
| 2048 | 7.539 | 15,728,640 |
| 4096 | 80.179 | 31,457,280 |

Last qubit steps (`results/Prady_report.json`):

| Qubits | Seconds | `bytes` (estimate) | `measured_peak_bytes` | measured / bytes |
|---:|---:|---:|---:|---:|
| 25 | 0.335 | 1,476,395,008 | 1,476,395,008 | 1.000 |
| 26 | 0.696 | 2,952,790,016 | 2,952,790,016 | 1.000 |
| 27 | 1.44 | 5,905,580,032 | 5,905,580,032 | 1.000 |

q = 27 allocated and its measured pool peak equals the prediction exactly. The
next candidate q = 28 needs `max(2^28 × 24, 2 × 5,905,580,032) =
11,811,160,064` bytes, above the 6,333,503,897 B budget, so `guard()` returned
`"memory budget"` before allocating. Step-time growth q25→q26 is 2.08× and
q26→q27 is 2.07× — smooth doubling, no spill signature (no >5× jump). No
`"seconds"` value in the ramp report is negative (minimum 0.006 s).

Monitor summary: 173 samples, min free RAM 13,909,540,864 B (40.83%), peak GPU
temp 46.62 °C, peak VRAM 6,158 MiB / 8,188 MiB (75.2%), `killed_by_monitor: null`.

## 3. Part B — WSL2 tests

Command inside `/home/athena/qhybrid-burgers`:

```bash
.venv/bin/python -m unittest discover -s tests -v
```

Result (`results/wsl_tests_verbose.log`):

```text
Ran 20 tests in 14.277s

OK
```

**20 tests passed, 0 failed, 0 skipped.** Both Linux-only `HardLimit` tests ran
and passed:

- `HardLimit.test_guard_prevents_crash_under_hard_limit` — **PASS**
- `HardLimit.test_without_guard_oom_is_caught_not_crash` — **PASS**

The new `Clock.test_gpu_state_is_not_limited_by_low_host_ram` and updated
`Clock.test_negative_last_step_does_not_loosen_guard` both passed in WSL2 as
well. This is the same 20-test suite as Windows, with the two Windows skips
resolved.

## 4. Per-step timer comparison against verification #3

The `perf_counter()` change is isolated by comparing the same Windows 0.85 GPU
ramp across three runs:

| Verification | Base commit | Timing changed in that base | Report used |
|---|---|---|---|
| #3 | `9559932` | `time.time()` | `origin/test-Prady-3:results/run_085_report.json` |
| #4 | `090c3f3` | `time.monotonic()` | `origin/test-Prady-4:results/Prady_report.json` |
| #5 | `8a87f4f` | `time.perf_counter()` | this run's `results/Prady_report.json` |

For verification #3, the 0.85 baseline is the archived `results/run_085_report.json`;
on that branch `results/Prady_report.json` belongs to the later 0.97 run and is
therefore not a 0.85 comparison.

Per-step `seconds` for q = 20…27:

| Qubits | V3 `time.time()` | V4 `time.monotonic()` | V5 `time.perf_counter()` | V5 / V3 | V5 − V3 (s) |
|---:|---:|---:|---:|---:|---:|
| 20 | 0.088 | 0.098 | 0.012 | 0.14× | −0.076 |
| 21 | 0.284 | 0.388 | 0.015 | 0.05× | −0.269 |
| 22 | 0.075 | 0.039 | 0.037 | 0.49× | −0.038 |
| 23 | 0.079 | 0.083 | 0.081 | 1.03× | +0.002 |
| 24 | 0.162 | 0.178 | 0.166 | 1.02× | +0.004 |
| 25 | 0.332 | 0.349 | 0.335 | 1.01× | +0.003 |
| 26 | 0.689 | 0.724 | 0.696 | 1.01× | +0.007 |
| 27 | 1.427 | 1.49 | 1.44 | 1.01× | +0.013 |

All values are seconds as recorded by the harness (rounded to 3 decimals in the
JSON reports).

Interpretation:

- **q = 23…27:** V5 is within **0.9–2.5%** of V3 (absolute differences of only
  +0.002 to +0.013 s), and is closer to V3 than V4 was at those steps (V4 was
  4–10% above V3). This is ordinary run-to-run variation, with no systematic
  shift.
- **q = 20…22:** these are sub-40 ms steps in V5 and show large relative
  variation in every run, including between V3 and V4 themselves (q21 is
  0.284 s in V3 and 0.388 s in V4, then 0.015 s in V5). At this scale the
  timings are dominated by allocation/warm-up noise rather than steady-state
  step cost.
- **Resolution/quantization:** both V3 and V5 store millisecond-rounded values
  and show smooth values across q23–27; there is no coarse-quantization artifact
  in V3 that disappeared with `perf_counter()`.
- **Overall run time:** the much larger difference in total elapsed time
  (monitor: V3 39.08 s, V4 92.95 s, V5 101.14 s; Burgers grid 4096 alone:
  27.861 s, 71.530 s, 80.179 s) appeared between V3 and V4, before the
  `perf_counter()` switch. It is therefore not caused by the finer timer.

**Conclusion:** the switch from `time.monotonic()` to `time.perf_counter()` did
not measurably or systematically change any q = 20…27 per-step timing. Steady
state q = 23…27 agrees with verification #3 within 1–3%, and q = 20…22 is timer-
and allocation-noise dominated in all runs.

## 5. Answers to the specific questions

**(a) Do Windows and WSL2 test suites pass with the expected counts?**

- Windows: **20 tests, 18 passed, 2 skipped** (`OK (skipped=2)`), with only the
  Linux-only `HardLimit` RLIMIT_AS tests skipped as expected.
- WSL2: **20 tests passed, 0 skipped**, including both Linux-only `HardLimit`
  tests and the new GPU host-RAM guard test.

**(b) Do `oom_probe.py 2` and `oom_probe.py 3` still pass?**

**Yes.** Both exited 0, were not killed by the monitor, and printed `PASS`:

| Limit | `largest_ok_qubits` | `stop_reason` | `PASS` |
|---:|---:|---|---|
| 2 | 25 | `out of memory (caught) at 26 qubits` | Yes |
| 3 | 26 | `out of memory (caught) at 27 qubits` | Yes |

**(c) Does the 0.85 Windows GPU ramp still end at 27 qubits on `memory budget`, with q = 27 measured at about 5,905,580,032 bytes?**

**Yes.** `Qubits stopped: memory budget | largest: 27`, with q = 27 `bytes` and
`measured_peak_bytes` both exactly **5,905,580,032 B**. The q = 28 candidate
(11,811,160,064 B) exceeds the 6,333,503,897 B GPU budget and is rejected by the
real guard before allocation.

**(d) Did the finer `perf_counter()` timer change per-step seconds for q = 20…27 relative to verification #3?**

**No measurable or systematic change.** For q = 23…27, V5/V3 ratios are
1.01–1.03 with absolute differences of +0.002 to +0.013 s; q = 20…22 are
sub-40 ms and noisy in all three runs. No quantization improvement is visible,
and the large total-runtime difference between V3 and V4/V5 predates the
`perf_counter()` change.

## 6. Fixes required

**None.** All 20 tests pass on both platforms (with the 2 expected Linux-only
skips on Windows), both live OOM probes caught real CuPy OOM and printed `PASS`,
the Windows 0.85 ramp ended on the harness's own `memory budget` guard at q = 27
with exact measured peak, and the finer timer produced no measurable change in
q = 20…27 step times. No source or test files were modified on `test-Prady-5`;
no guard was disabled, weakened, or bypassed in `run_burgers.py`; the probe's
guard bypass is confined to `oom_probe.py`'s own process and its capped CuPy
pool, as designed.

## 7. Not tested

- **q >= 28 on this GPU:** blocked by the `memory budget` guard on the 8 GiB
  RTX 4060 Laptop GPU (needs 11.81 GB vs 6.33 GB budget); no larger GPU available.
- **Physical-VRAM OOM / driver TDR:** the probes used capped CuPy pools far
  below real VRAM, so true device-memory exhaustion was not induced; the ramp
  guard prevents it by design.
- **Live host-RAM-low guard trip:** the new GPU path is unit-tested to ignore
  host RAM, but no live low-host-RAM condition was induced during the Windows
  runs.
- **Live time-budget, free-RAM, or temperature guard trips on Windows:** no
  Windows run hit those guards; the ramp ended on `memory budget` as intended.
- **WSL2 ramp (CPU or GPU):** verification #5 ran the WSL2 test suite only; no
  WSL ramp was run, and WSL has no CUDA/CuPy driver stack.
- **Burgers grid > 4096:** `n_cap` remains hardcoded at 4096.
- **Multi-GPU, macOS/MPS, AMD/ROCm, CPU-only Windows hosts without CUDA/CuPy.**
- **Long-duration/default-budget runs:** used `--max-minutes 6`, not the default
  10 minutes.
- **Out-of-scope components:** neural-operator and quantum-adapter comparisons.

## 8. Evidence files

All paths relative to the repository root:

- `results/REPORT_Prady_5.md` — this report
- `results/win_tests.log` — Windows verbose 20-test run (18 OK, 2 skipped)
- `results/wsl_tests_verbose.log` — WSL2 verbose 20-test run (20 OK, 0 skipped)
- `results/probe2.out.log`, `results/probe2.err.log`, `results/probe2.monitor.json` — OOM probe, 2 GiB pool
- `results/probe3.out.log`, `results/probe3.err.log`, `results/probe3.monitor.json` — OOM probe, 3 GiB pool
- `results/ramp_win.out.log`, `results/ramp_win.err.log`, `results/ramp_win.monitor.json` — Windows 0.85 ramp
- `results/Prady_report.json` — Windows 0.85 ramp harness report (q = 27, `memory budget`)
