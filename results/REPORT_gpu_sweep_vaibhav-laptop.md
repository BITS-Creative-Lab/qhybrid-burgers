# GPU resource sweep report — task #68 (vaibhav-laptop)

Measurement only: no hypothesis claim is made. See AGENTS.md rule 6.

## Hardware / environment

- GPU: NVIDIA GeForce RTX 5050 Laptop GPU (nvidia-smi)
- Total VRAM: 8151 MiB (nvidia-smi); torch reports 8150.5625 MiB
- Driver: 591.91 (nvidia-smi reports CUDA 13.1; torch is built on cu130 / CUDA 13.0)
- torch: 2.14.1+cu130
- Python: 3.12.10
- CUDA available: yes

## Pre-check (step 1)

- `git pull origin main`: already up to date on branch `task/68-vaibhav-laptop`.
- `python -m unittest discover tests`: Ran 147 tests, OK (skipped=2) → **145 pass, 0 fail, 2 skip**.

## Commands run

1. `git pull origin main`
2. `python -m unittest discover tests`
3. `python -m experiment.benchmark_quantum --out results/exp/quantum_resource_sweep_vaibhav-laptop.json` (measures 10, 12, 14 qubits; writes `results/exp/quantum_resource_sweep_vaibhav-laptop.json`)
4. `python -m experiment.benchmark_quantum --n-qubits 16` → errored (see Problems); no JSON line printed.
5. `--n-qubits 18`: not run (gate could not be evaluated — see Problems).
6. Saved extra JSON lines as a list in `results/exp/quantum_resource_extra_vaibhav-laptop.json` (empty list `[]`, since run 4 printed no JSON line and run 5 was not attempted).

## Results table

| qubits | simulator state bytes | peak allocated MiB | peak reserved MiB | median step ms |
|--------|----------------------:|-------------------:|------------------:|---------------:|
| 10 | 131072 | 70.03 | 72.0 | 42.38 |
| 12 | 524288 | 85.58 | 88.0 | 69.15 |
| 14 | 2097152 | 159.68 | 174.0 | 84.97 |

Source: `results/exp/quantum_resource_sweep_vaibhav-laptop.json` (torch `max_memory_allocated`/`max_memory_reserved`, stats reset post-warmup with base and data resident).

Largest qubit count that fitted: **14**.

## Estimates: 500 × median step time

These are **estimates, not measurements** (500 × the measured median step time per qubit count):

| qubits | median step ms | estimate = 500 × median (ms) | estimate (s) |
|--------|---------------:|-----------------------------:|-------------:|
| 10 | 42.38 | 21191.81 | ~21.2 |
| 12 | 69.15 | 34576.37 | ~34.6 |
| 14 | 84.97 | 42482.75 | ~42.5 |

## Problems

- `--n-qubits 16` did not complete. The `StateVectorSimulator` hard-caps `n_qubits` at `MAX_QUBITS = 14` (`experiment/models.py:34,306`), so the run raised `ValueError: n_qubits must be in [2, 14], got 16` before any GPU measurement. This is a simulator-capacity limit, **not** an out-of-memory or harness-guard stop (AGENTS.md rule 5 / TASK.md step 5: recorded exactly, not retried).
- Because run 16 produced no peak-allocated memory value, the gate "peak allocated under 50% of total VRAM" could not be evaluated, so `--n-qubits 18` was not attempted.
- The GPU was not exclusively idle: nvidia-smi showed WDDM display processes (browsers, Explorer, etc.) holding ~1255 MiB at idle. No dedicated GPU compute load ran alongside the benchmark beyond these display consumers.

## Not tested

- 16-qubit and 18-qubit runs: blocked by the simulator's `MAX_QUBITS = 14` cap; not an OOM outcome, so the 50%-VRAM gate for 18 was never reachable.
- No hypothesis testing (this run is measurement only; see AGENTS.md rule 6).
- Statistics beyond what the pinned `experiment.benchmark_quantum` script prints; no independent arithmetic claims beyond the labelled estimates above.
