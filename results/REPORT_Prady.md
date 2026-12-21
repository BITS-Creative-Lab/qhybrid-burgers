# Hardware-Aware Harness Verification — `Prady`

- **Repository:** `prady4the4bady/qhybrid-burgers`
- **Branch:** `test-Prady` (based on `main` at `e32947b`)
- **Date:** 22 December 2026 (local)
- **Harness command:** `python burgers/run_burgers.py --mode ramp --max-minutes 3 --out results`
- **Test command:** `python -m unittest discover -s tests -v` (from repo root)

## 1. Host specifications

| Item | Value |
|---|---|
| Hostname | `Prady` |
| OS | Windows 11 Pro for Workstations, 10.0.28000 Build 28000, x64 |
| System / BIOS | LENOVO 83DF; BIOS `LENOVO N0CN35WW, 17 Apr 2026` |
| CPU | Intel Core i7-14650HX — 16 physical cores, 24 logical threads |
| RAM | 34,070,192,128 bytes total (~31.73 GiB; `systeminfo` reports 32,492 MB) |
| GPU | 1 × NVIDIA GeForce RTX 4060 Laptop GPU, 8188 MiB (8,585,216,000 bytes reported by torch/CuPy), compute capability 8.9, VBIOS 95.07.40.00.61 |
| NVIDIA driver | 621.40 |
| Python environment | Repo `.venv`, Python 3.13.14 |
| Key packages | `numpy 2.5.5`, `psutil 7.2.2`, `torch 2.14.1+cu130`, `cupy-cuda13x 14.3.0` (installed with `[ctk]` extra) |
| Safe RAM fraction | 0.6 (harness default) |

### GPU detection and VRAM check

After installing CUDA-enabled PyTorch (from the PyTorch `cu130` wheel index) and CuPy (`cupy-cuda13x`), both libraries were checked against `nvidia-smi`. There is exactly **1 GPU** on this host, and every source reports the same device and capacity:

| Source | Device count | GPU 0 name | Total VRAM | Free VRAM |
|---|---:|---|---:|---:|
| `torch` (`torch.cuda.is_available() == True`) | 1 | NVIDIA GeForce RTX 4060 Laptop GPU | 8188 MiB | 7106 MiB |
| `CuPy` | 1 | NVIDIA GeForce RTX 4060 Laptop GPU | 8188 MiB | 7106 MiB |
| `nvidia-smi` | 1 | NVIDIA GeForce RTX 4060 Laptop GPU | 8188 MiB | — |

The harness probe on the final run independently reported GPU 0 as `NVIDIA GeForce RTX 4060 Laptop GPU`, `backend: "cuda"`, `total_bytes: 8,585,216,000` (~8188 MiB), `free_bytes: 7,451,181,056`. Detection and VRAM capacity are correct.

## 2. Test suite results

Command (repo root):

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Result:

```text
Ran 13 tests in 3.148s

OK (skipped=2)
```

This matches the initial pre-GPU-install run (13 tests, 11 passed, 2 skipped). No tests were modified or disabled. Full log: `results/tests_verbose.log`.

| # | Test | Result | Notes / skip reason |
|---:|---|---|---|
| 1 | `Guards.test_free_ram_low` | PASS | Monkeypatches `rb.ram_available` to a low value; stop reason `free RAM low`. |
| 2 | `Guards.test_gpu_temperature` | PASS | Monkeypatches `rb.gpu_temp_c` to 90 °C; both `ramp_burgers` and `ramp_qubits` stop with `GPU temp 90C`. |
| 3 | `Guards.test_memory_budget` | PASS | Verifies `memory budget` stop reason. |
| 4 | `Guards.test_qubit_ramp_runs` | PASS | CPU ramp up to 20 qubits; device `cpu`. |
| 5 | `Guards.test_time_budget` | PASS | Verifies `time budget` stop reason. |
| 6 | `HardLimit.test_guard_prevents_crash_under_hard_limit` | SKIPPED | `RLIMIT_AS test is Linux-only` — `@unittest.skipUnless(sys.platform.startswith("linux"), ...)`; host is Windows. |
| 7 | `HardLimit.test_without_guard_crashes_under_hard_limit` | SKIPPED | `RLIMIT_AS test is Linux-only` — same Linux-only decorator. |
| 8 | `Probe.test_probe_keys` | PASS | Probe returns `limits` and `cpu_threads >= 1`. |
| 9 | `Probe.test_unknown_ram_falls_back` | PASS | Monkeypatches `hp._ram` to `(None, None)`; probe omits RAM budget and ramp still runs. |
| 10 | `Solver.test_deterministic` | PASS | Repeated solver runs are bit-identical. |
| 11 | `Solver.test_finite_across_regimes` | PASS | Finite output across grids and viscosities. |
| 12 | `Solver.test_grid_convergence` | PASS | Error decreases with grid refinement and meets tolerance. |
| 13 | `Solver.test_mean_conserved_and_energy_decays` | PASS | Mean conserved; energy decays. |

**Totals:** 11 passed, 0 failed, 2 skipped.

## 3. Ramp runs

All runs used:

```powershell
.\.venv\Scripts\python.exe burgers\run_burgers.py --mode ramp --max-minutes 3 --out results
```

Each run was wrapped by an external monitor (`monitor_run.py`, sampling every 0.5 s) that read free RAM via `psutil` and GPU temperature/VRAM via `nvidia-smi`. The monitor's stop conditions were **free RAM < 15%** or **GPU temperature >= 85 °C**; it would kill the child process if either was breached. The harness's own guards were left unchanged.

### Summary

| Run | Qubit device | Burgers: largest grid | Burgers stop reason | Qubits: largest count | Qubit stop reason | Exit code | Elapsed |
|---|---|---|---:|---|---:|---|---:|---:|
| Run 1 — CPU baseline (pre-GPU packages) | `cpu` (NumPy) | 4096 | `reached cap` | 26 | `reached cap` | 0 | 54.18 s |
| Run 2 — first GPU attempt | `gpu-cupy` (crashed) | not recorded (no report written) | — | not recorded | `RuntimeError: Failed to find CUDA headers...` | 1 | 33.48 s |
| Run 3 — GPU rerun after fix | `gpu-cupy` (CuPy) | 4096 | `reached cap` | 26 | `reached cap` | 0 | 31.18 s |

`reached cap` is the harness's normal completion of the configured ramp, not a safety-guard trip:

- Burgers grid cap is fixed at `n_cap = 4096`; grids run 64, 128, 256, 512, 1024, 2048, 4096.
- Qubit cap was `max_qubits_cpu = 27` / `max_qubits_gpu = 27`; `range(8, cap + 1, 2)` runs even counts 8 through 26.

### Run 1 — CPU baseline (before installing GPU packages)

- **Exit code:** 0; **elapsed:** 54.18 s; **monitor samples:** 99.
- **Probe:** `ram_available_bytes = 9,373,339,648`, `ram_budget_bytes = 5,624,003,788`, `max_qubits_cpu = 27`, `max_qubits_gpu = 27`. At this point torch/CuPy were not installed, so the probe listed the GPU via `nvidia-smi` (`backend: "nvidia-smi"`, `total_bytes: 8,585,740,288`, `free_bytes: 8,243,904,512`), while `ramp_qubits` ran on `cpu` using NumPy (`cupy` unavailable).
- **Burgers stage:** largest grid **4096**, stop reason **`reached cap`**.
- **Qubit stage:** device **`cpu`**, largest qubit count **26**, stop reason **`reached cap`**.
- **Monitoring:** minimum free RAM **21.11%** (7,192,928,256 bytes, above the 15% kill threshold); peak GPU temperature **40.34 °C** (below 85 °C); peak VRAM used **95 MiB / 8188 MiB** (baseline usage by another process, no GPU workload from this run). Monitor killed nothing.
- **Evidence:** `results/run1_stdout.log`, `results/run1_stderr.log`, `results/run1_monitor.json`. The full JSON from run 1 was overwritten by the final run's `results/Prady_report.json`; the stage summaries are preserved in `run1_stdout.log`.

### Run 2 — first GPU ramp attempt (failed)

- **Exit code:** 1; **elapsed:** 33.48 s; **monitor samples:** 61.
- **Probe:** `ram_available_bytes = 9,169,604,608`, `ram_budget_bytes = 5,501,762,764`, `max_qubits_cpu = 27`, `max_qubits_gpu = 27`, GPU 0 detected via `torch` (`backend: "cuda"`, `total_bytes: 8,585,216,000`, `free_bytes: 7,451,181,056`).
- **Failure:** The process crashed inside `ramp_qubits` at `burgers/run_burgers.py:98` (`psi[0] = 1`) on the first CuPy elementwise kernel. CuPy attempted JIT compilation and failed:

  ```text
  File "...\cupy\_core\core.pyx", line 2603, in cupy._core.core.add_runtime_include_dirs
  RuntimeError: Failed to find CUDA headers. Please install CUDA toolkit headers (e.g., pip install cupy-cuda12x[ctk]) or specify CUDA_PATH environment variable.
  ```

  Because the crash occurred before `main()` wrote the report, no ramp results or JSON were produced for this attempt.
- **Monitoring:** minimum free RAM **24.87%** (8,473,145,344 bytes); peak GPU temperature **42.97 °C**; peak VRAM used **180 MiB / 8188 MiB**. Monitor killed nothing; the failure was purely the CuPy runtime error.
- **Root cause:** The host has the NVIDIA display/runtime driver (621.40) but no system CUDA Toolkit headers installed (`CUDA_PATH` unset, no CUDA toolkit directory). The base `cupy-cuda13x` wheel includes the CUDA runtime pieces but not the headers needed to JIT-compile kernels at runtime. CuPy therefore failed when compiling its elementwise kernel for `psi[0] = 1`.
- **Evidence:** `results/run2_stdout.log`, `results/run2_stderr.log`, `results/run2_monitor.json`.

### Run 3 — GPU ramp after fix (success)

- **Exit code:** 0; **elapsed:** 31.18 s; **monitor samples:** 57.
- **Probe at start:**

  | Limit / reading | Value |
  |---|---:|
  | `ram_available_bytes` | 9,222,864,896 |
  | `ram_budget_bytes` | 5,533,718,937 |
  | `gpu_budget_bytes` | [4,470,708,633] |
  | `max_qubits_cpu` | 27 |
  | `max_qubits_gpu` | 27 |
  | `cpu_threads` | 24 |

  GPU 0: `NVIDIA GeForce RTX 4060 Laptop GPU`, `backend: "cuda"`, `total_bytes: 8,585,216,000`, `free_bytes: 7,451,181,056`.

- **Burgers stage** (runs on CPU/NumPy): largest grid **4096**, stop reason **`reached cap`**.

  | Grid | Batch | Viscosities | Seconds |
  |---:|---:|---|---:|
  | 64 | 16 | 0.1, 0.01, 0.001 | 0.042 |
  | 128 | 16 | 0.1, 0.01, 0.001 | 0.046 |
  | 256 | 16 | 0.1, 0.01, 0.001 | 0.079 |
  | 512 | 16 | 0.1, 0.01, 0.001 | 0.134 |
  | 1024 | 16 | 0.1, 0.01, 0.001 | 0.422 |
  | 2048 | 16 | 0.1, 0.01, 0.001 | 1.948 |
  | 4096 | 16 | 0.1, 0.01, 0.001 | 22.547 |

- **Qubit stage:** device **`gpu-cupy`**, largest qubit count **26**, stop reason **`reached cap`**.

  | Qubits | Estimated bytes | Seconds |
  |---:|---:|---:|
  | 8 | 6,144 | 0.971 (includes first CuPy kernel compile) |
  | 10 | 24,576 | 0.002 |
  | 12 | 98,304 | 0.004 |
  | 14 | 393,216 | 0.003 |
  | 16 | 1,572,864 | 0.004 |
  | 18 | 6,291,456 | 0.015 |
  | 20 | 25,165,824 | 0.089 |
  | 22 | 100,663,296 | 0.474 |
  | 24 | 402,653,184 | 0.165 |
  | 26 | 1,610,612,736 | 0.690 |

- **Monitoring (external `nvidia-smi` / `psutil`):**
  - Peak VRAM used: **3936 MiB / 8188 MiB** (~48.1% of GPU memory; includes ~95 MiB baseline from another process; below the 4263.6 MiB safe GPU budget).
  - Peak GPU temperature: **40.91 °C** (well below the 85 °C stop threshold).
  - Minimum free RAM: **25.06%** (8,537,264,128 bytes; well above the 15% kill threshold).
  - Monitor killed nothing.
- **Evidence:** `results/run3_stdout.log`, `results/run3_stderr.log`, `results/run3_monitor.json`, `results/Prady_report.json`.

### Monitoring summary across all runs

| Run | Samples | Min free RAM | Peak GPU temp | Peak VRAM used | Monitor kill |
|---|---:|---:|---:|---:|---|
| Run 1 — CPU baseline | 99 | 21.11% (7,192,928,256 B) | 40.34 °C | 95 MiB / 8188 MiB | No |
| Run 2 — first GPU attempt | 61 | 24.87% (8,473,145,344 B) | 42.97 °C | 180 MiB / 8188 MiB | No |
| Run 3 — GPU rerun | 57 | 25.06% (8,537,264,128 B) | 40.91 °C | 3936 MiB / 8188 MiB | No |

No run came close to the free-RAM < 15% or GPU temperature >= 85 °C stop conditions.

## 4. Fix applied

- **Failure:** First GPU ramp (Run 2) raised `RuntimeError: Failed to find CUDA headers` when CuPy JIT-compiled its first elementwise kernel (`psi[0] = 1`).
- **Fix (environment only):** Installed the `[ctk]` extra for the installed CuPy CUDA 13 package:

  ```powershell
  .\.venv\Scripts\python.exe -m pip install "cupy-cuda13x[ctk]"
  ```

  This brought in the CUDA toolkit headers (`cuda-toolkit 13.5.1`, `cuda-bindings 13.5.1`, `cuda-core 1.3.1`, `cuda-pathfinder 1.10.1`, plus the `nvidia-*` runtime libraries) into `.venv`, so CuPy can find CUDA headers at runtime without a system-wide CUDA Toolkit install.
- **Verification:** A post-install smoke test (`cp.zeros`, assignment, norm) passed. Re-running the torch/CuPy check showed both libraries detect the single RTX 4060 Laptop GPU with 8188 MiB. Run 3 then completed successfully with both stages reaching their caps.
- **Scope:** No changes were made to `burgers/run_burgers.py`, `burgers/hwprobe.py`, `tests/test_harness.py`, or any other tracked source/test file. No safety guard was disabled or weakened; the free-RAM/temperature/budget guards are unchanged. Only the Python environment (`.venv`) was adjusted and verification artifacts/report were added.

## 5. Not tested

- **macOS / Apple MPS:** No macOS host was available; the `torch.backends.mps` branch and any Darwin-specific behavior were not exercised.
- **Linux hard-limit tests:** `HardLimit.test_guard_prevents_crash_under_hard_limit` and `HardLimit.test_without_guard_crashes_under_hard_limit` were skipped with `RLIMIT_AS test is Linux-only` because this host is Windows. Correspondingly, the Linux `RLIMIT_AS` and cgroup (`_process_cap`) branches of `hwprobe.py` were not exercised on Linux.
- **Multi-GPU systems:** This host has exactly one GPU. Multi-GPU detection, per-GPU free-memory budgets, and the selection of `max(gpu_budget)` across multiple GPUs were not tested.
- **Live trip of safety thresholds:**
  - Free RAM below 15% (external monitor kill) never occurred (minimum observed 21.11% during Run 1, 25.06% during Run 3).
  - GPU temperature >= 85 °C never occurred live (peak 40.91 °C); the harness temperature guard was only verified in `Guards.test_gpu_temperature` via a monkeypatched 90 °C reading. The external monitor's temperature kill path was not triggered.
  - Harness guards for `free RAM low`, `memory budget`, and `time budget` were verified only by unit tests / monkeypatching, not by a live ramp stop, because all ramps ended at `reached cap` before those guard conditions triggered.
- **Longer runs and larger sizes:** Only `--max-minutes 3` was tested. Runs at the default `--max-minutes 10`, on the full time budget, at Burgers grids above the hardcoded `n_cap = 4096`, or at qubit counts above the computed cap (27, last even step 26) were not tested.
- **Other hardware:** The planned dual RTX PRO 6000 workstation from `docs/hardware.md`, AMD/ROCm GPUs, Intel GPUs, and CPU-only hosts without an NVIDIA driver were not tested. The CPU-only fallback with a broken/misconfigured CuPy install (as opposed to CuPy not installed) was not tested either.
- **Out-of-scope components:** The neural operator and quantum adapter comparison are not part of this harness, and the Burgers stage is a NumPy/CPU solver, so no GPU-accelerated Burgers solver or adapter comparison was tested.

## 6. Evidence files

All paths are relative to the repository root:

- `results/REPORT_Prady.md` — this report
- `results/Prady_report.json` — final (Run 3) GPU ramp JSON output
- `results/tests_verbose.log` — complete unittest verbose log
- `results/run1_stdout.log`, `results/run1_stderr.log`, `results/run1_monitor.json` — CPU baseline run
- `results/run2_stdout.log`, `results/run2_stderr.log`, `results/run2_monitor.json` — first GPU attempt and CUDA-header traceback
- `results/run3_stdout.log`, `results/run3_stderr.log`, `results/run3_monitor.json` — successful GPU rerun
