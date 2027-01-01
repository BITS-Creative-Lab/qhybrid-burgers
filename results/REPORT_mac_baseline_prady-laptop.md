# REPORT_mac_baseline_prady-laptop

Task: #170 Mac baseline — environment record, test run, float64/complex128 audit (read-only). Worker: prady-laptop.

## Shell / platform note

This worker runs on **Windows (win32) with PowerShell**, **not macOS**. The task is Mac-specific (MPS backend). macOS version, chip, RAM, zsh/bash, and MPS-on-macOS availability **cannot be obtained here**. `torch.backends.mps.is_available()` returns `False` because this is Windows (CUDA backend), not because macOS lacks MPS. No claims about macOS/MPS behavior are made.

## Commands run

1. `git pull origin main`
2. `python -m unittest discover tests`
3. `python -c "import sys, torch; ..."`
4. grep audit of `experiment/` and `tests/` for `float64|double|complex128|cdouble|np.float64|\.double\(\)`

### 1. `git pull origin main`

Already up to date.

- Branch: `task/170-prady-laptop`
- Git SHA: `4bf20065230b973c7c5f939d285a9809248086af`

### 2. `python -m unittest discover tests`

```
Ran 195 tests in 67.922s
OK (skipped=2)
```

Test results:

| Metric | Count |
|--------|-------|
| Ran | 195 |
| Passed | 193 |
| Skipped | 2 |
| Failed | 0 |
| Errors | 0 |

The 2 skipped tests are the `RLIMIT_AS` Linux-only hard-limit guard tests in `test_harness.py` (`HardLimit` class), which skip on Windows (`sys.platform.startswith("linux")`). There were **no failed or errored tests**, so no error text to report.

### 3. Python / torch / platform

```
3.12.12 | packaged by conda-forge | (main, Oct 22 2025, 23:13:34) [MSC v.1944 64 bit (AMD64)]
2.6.0+cu124
cuda: True
mps: False
platform: win32
```

- Python version: 3.12.12
- Torch version: 2.6.0+cu124
- `torch.cuda.is_available()`: True (Windows CUDA backend)
- `torch.backends.mps.is_available()`: False (MPS is macOS-only; not applicable on Windows)

## Environment record

| Field | Value |
|-------|-------|
| Git SHA | 4bf20065230b973c7c5f939d285a9809248086af |
| Branch | task/170-prady-laptop |
| Shell / platform | PowerShell / win32 (Windows) |
| macOS version | not available (not macOS) |
| chip | not available (not macOS) |
| RAM | not available (not macOS) |
| Python | 3.12.12 |
| Torch | 2.6.0+cu124 |
| `torch.backends.mps.is_available()` | False (Windows; MPS is macOS-only) |

## Step 3 — float64 / complex128 audit

Hits in `experiment/` and `tests/`:

| File | Line | Hit | Would it run on MPS? |
|------|------|-----|----------------------|
| `experiment\analyze.py` | 143 | `np.float64` | CPU-only numpy post-processing; not an MPS tensor op (N/A) |
| `experiment\metrics.py` | 15 | `np.float64` (docstring) | CPU-only numpy (N/A) |
| `experiment\metrics.py` | 18 | `np.float64` | CPU-only numpy (N/A) |
| `experiment\models.py` | 393 | `torch.float64` | Conditional; default path uses `complex64`. `float64` input would FAIL on MPS (MPS has no float64) |
| `experiment\models.py` | 395 | `torch.complex128` | Conditional; same as above |
| `experiment\noise_eval.py` | 225 | `torch.float64` | Conditional; same as above |
| `experiment\noise_eval.py` | 227 | `torch.complex128` | Conditional; same as above |
| `tests\test_experiment.py` | 312 | `np.float64` | CPU-only numpy test (N/A) |

**StatevectorSimulator dtype:** `experiment\models.py:395` selects `torch.complex128` only when `angles.dtype == torch.float64`; otherwise `torch.complex64`. Default inputs (`torch.randn`) are `float32`, so `StatevectorSimulator` runs in **complex64 by default** and does **not** require complex128. MPS supports complex64. Passing `float64` angles would break on MPS. The `np.float64` hits in `metrics.py`, `analyze.py`, and `test_experiment.py` are CPU-side numpy post-processing and do not execute on MPS.

## Step 4 — MPS smoke check

**Skipped.** This worker is on Windows and has no MPS backend, so a 20-step `quantum_fm` run on MPS cannot be performed here, and no output was written under `results/smoke/`. Step 3 shows `StatevectorSimulator` defaults to complex64 (float64/complex128 is opt-in), so on a real Mac with MPS the default float32 path would run in complex64 — but this could not be verified on this worker. No experiment arm was run and no training was performed.

## Step 5 — compare with PR #148 (1 of 206 at 4a7b4b3)

**Not applicable.** This run had **no failing or errored tests**, so there is nothing to compare against the Prady cross-machine failure on PR #148. No web search was performed to inspect PR #148.

## Problems

- This worker is on Windows, not macOS, so macOS-specific environment fields (macOS version, chip, RAM) and the MPS smoke check (step 4) could not be performed.
- Step 1 asks for a new virtual environment outside tracked files; I used the existing Python environment because `torch` is already installed and a fresh venv would require a large network install for a read-only CPU test/audit. Noted as a deviation.
- Tests wrote temporary files to the system temp dir (outside tracked files); nothing was written under `results/exp/` or `results/mitigation/`.

## Not tested

- macOS / MPS behavior (no Mac available)
- Training quality
- CUDA equivalence (this worker has CUDA, but the task targets Mac/MPS)
- Qwen3.5-4B
- Any experiment arm or training run

## Compliance

No existing files were edited. Nothing under `agent/`, `burgers/`, `experiment/PREREGISTRATION.md`, or existing tests was touched. No secrets, keys, or tokens were written or printed. No experiment JSON records were consumed or verified. This is a read-only baseline record; no claims about results were made.
