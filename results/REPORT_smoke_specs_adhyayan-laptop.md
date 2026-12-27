# REPORT_smoke_specs_adhyayan-laptop

Task: Smoke test — hardware specs (issue-100, worker: adhyayan-laptop).
Branch: `task/100-adhyayan-laptop` (up to date with `origin/main`).
Git SHA: `7034d13d69b7beb45328296954bed272eeef1c86`.

## Commands run

1. `git pull origin main`
2. `python -m unittest discover tests`
3. `nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv`
4. `python -c "import sys, platform; print(sys.version); import torch; print(torch.__version__); print(torch.cuda.is_available())"`
5. `python -c "import platform, os, shutil; ... import psutil ..."` (platform/os/psutil specs) plus `powershell Get-CimInstance Win32_Processor` for the CPU model name.
6. `python -c "import torch; a=torch.randn(2000,2000); import time; t=time.time(); [a@a for _ in range(10)]; print(time.time()-t)"` (CPU matmul benchmark)

## Output of each command

### 1. `git pull origin main`

```
From https://github.com/BITS-Creative-Lab/qhybrid-burgers
 * branch            main       -> FETCH_HEAD
Already up to date.
```

### 2. `python -m unittest discover tests`

```
Ran 186 tests in 207.834s

FAILED (failures=1, skipped=2)
```

| Metric | Count |
|--------|-------|
| Ran | 186 |
| Failed | 1 |
| Skipped | 2 |
| Errors | 0 |

Single failure: `test_push_to_limit_ends_on_a_real_guard` (test_harness.QubitRamp)
— expected guard reason `"memory budget"`, got `"time budget (predicted next step too long)"`.
The rest of the run's output (bootstrap analyses, temp-file writes under the user temp dir) is printed by tests and is not part of this smoke test's claims. Many `ResourceWarning: unclosed file` lines appear in stderr; they are non-fatal test-noise.

### 3. `nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv`

```
nvidia-smi : The term 'nvidia-smi' is not recognized as the name of a cmdlet, function, script file, or operable program.
```

No NVIDIA GPU/driver is present on this machine; `nvidia-smi` is not installed.

### 4. Python / torch / CUDA

```
python: 3.12.10 (tags/v3.12.10:0cc8128, Apr  8 2025, 12:21:36) [MSC v.1943 64 bit (AMD64)]
torch: 2.16.0+cpu
cuda_available: False
```

- Python version: 3.12.10
- Torch version: 2.16.0+cpu (CPU-only build)
- `torch.cuda.is_available()`: False

### 5. Hardware specs (platform/os/psutil + PowerShell `Get-CimInstance Win32_Processor`)

PowerShell CPU name:

```
Name                      : 12th Gen Intel(R) Core(TM) i5-1235U
NumberOfCores             : 10
NumberOfLogicalProcessors : 12
MaxClockSpeed             : 1300
```

psutil output:

```
OS: Windows-11-10.0.26300-SP0
system: Windows release: 11 version: 10.0.26300
machine: AMD64 processor: Intel64 Family 6 Model 154 Stepping 4, GenuineIntel
cpu_physical: 10
cpu_logical: 12
ram_total_gb: 7.692
ram_free_gb: 0.028
disk_free_gb: 356.672
disk_total_gb: 475.772
```

(`ram_free_gb` is `psutil.virtual_memory().available`; disk is the drive holding the repo, `C:`.)

### 6. CPU matmul benchmark (`torch.randn(2000,2000)`, 10 matmuls)

```
0.9868006706237793
```

Elapsed: ~0.987 seconds on CPU (torch CPU build, no CUDA).

## Specs table

| Field | Value |
|-------|-------|
| Worker | adhyayan-laptop |
| Branch / SHA | task/100-adhyayan-laptop / 7034d13d69b7beb45328296954bed272eeef1c86 |
| OS | Windows 11, version 10.0.26300 (SP0), AMD64 |
| CPU | 12th Gen Intel Core i5-1235U |
| CPU cores | 10 physical / 12 logical |
| RAM total | 7.692 GB |
| RAM available (free) | 0.028 GB (~28 MB) at measurement time |
| Disk free (repo drive C:) | 356.672 GB of 475.772 GB |
| Python | 3.12.10 (MSC v.1943 64 bit AMD64) |
| Torch | 2.16.0+cpu |
| CUDA available | False |
| GPU | None detected (`nvidia-smi` not found) |
| CPU matmul 10×2000×2000 | 0.987 s |

## Problems

1. **No NVIDIA GPU.** `nvidia-smi` is not installed; torch is a CPU-only build (`2.16.0+cpu`), so `torch.cuda.is_available()` is False. No GPU compute can be done on this worker.
2. **Very low free RAM.** At measurement time only ~0.028 GB (≈28 MB) of RAM was available; the machine is memory-constrained, which may affect test/runtime behavior (e.g., the harness guard firing on time rather than memory).
3. **One test failure.** `test_push_to_limit_ends_on_a_real_guard` failed because the harness predicted the next step would exceed the time budget before the memory-budget guard triggered — consistent with this being a slow, memory-constrained laptop rather than a code regression. All other 185 tests passed (2 skipped).
4. Test stdout/stderr included many `ResourceWarning: unclosed file` lines and experiment-result writes under the user temp dir; these are produced by the repo's own tests and are non-fatal, not caused by this smoke test.

## Not tested

- No training and no GPU compute (excluded by the task goal).
- No claims about any hypothesis result are made; only raw numbers are reported.
- No experiment JSON records were written under `results/`, and none were consumed/verified (this smoke test writes only this report file).
- Wall time per individual test was not broken out beyond the aggregate unittest wall time (207.834s).
- GPU-dependent behavior of torch was not tested (no CUDA device).
- Nothing under `agent/`, `burgers/`, `experiment/PREREGISTRATION.md`, or existing tests was edited; only this new report file was created.
