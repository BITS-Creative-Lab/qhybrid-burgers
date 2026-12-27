# REPORT_smoke_env_prady-laptop

Task: Smoke test — environment report (issue-94 worker: prady-laptop).

## Commands run

1. `git pull origin main`
2. `python -m unittest discover tests`
3. `nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv`
4. `python -c "import sys, torch; print(sys.version); print(torch.__version__); print(torch.cuda.is_available())"`

## Output of each command

### 1. `git pull origin main`

```
From https://github.com/BITS-Creative-Lab/qhybrid-burgers
 * branch            main       -> FETCH_HEAD
Already up to date.
```

Branch: `task/94-prady-laptop` (up to date with `origin/main`). Git SHA: `1e025d409a5e62413f53b396b167981fede4cbcb`.

### 2. `python -m unittest discover tests`

Ran 186 tests in 70.928s.
Result: OK (skipped=2).

- Tests run: 186
- Failed: 0
- Skipped: 2
- Errors: 0

## Test results

| Metric | Count |
|--------|-------|
| Ran | 186 |
| Failed | 0 |
| Skipped | 2 |
| Errors | 0 |

### 3. `nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv`

```
name, memory.total [MiB], memory.used [MiB]
NVIDIA GeForce RTX 4060 Laptop GPU, 8188 MiB, 500 MiB
```

### 4. Python / torch / CUDA

```
3.12.12 | packaged by conda-forge | (main, Oct 22 2025, 23:13:34) [MSC v.1944 64 bit (AMD64)]
2.6.0+cu124
True
```

- Python version: 3.12.12
- Torch version: 2.6.0+cu124
- `torch.cuda.is_available()`: True

## Environment summary

| Field | Value |
|-------|-------|
| Git SHA | 1e025d409a5e62413f53b396b167981fede4cbcb |
| Branch | task/94-prady-laptop |
| Python | 3.12.12 |
| Torch | 2.6.0+cu124 |
| CUDA available | True |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU (8188 MiB total, 500 MiB used) |

## Problems

None. All commands ran successfully. `git pull origin main` reported the branch already up to date.

## Not tested

No training or GPU compute was performed (this is a read-only smoke test per the task goal). No claims about results were made. No experiment JSON records were consumed/verified beyond those already present under `results/exp/`. Nothing under `agent/`, `burgers/`, `experiment/PREREGISTRATION.md`, or existing tests was edited. Wall time for individual tests was not broken out beyond the aggregate unittest wall time (70.928s).
