# GPU Resource Sweep Report — task/70-prady-laptop

## Hardware & environment

| Item | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU |
| Total VRAM | 8188 MiB (nvidia-smi) / 8187.5 MiB (torch) |
| Driver | 621.40 |
| torch | 2.6.0+cu124 |
| CUDA | 12.4 |
| Python | 3.12.12 |

## Command run

`python -m experiment.benchmark_quantum --out results/exp/quantum_resource_sweep_prady-laptop.json` (measures 10, 12, 14 qubits).

Wrote `results/exp/quantum_resource_sweep_prady-laptop.json`.

## Measurement table

| qubits | simulator state bytes | peak allocated MiB | peak reserved MiB | median step ms |
|---|---|---|---|---|
| 10 | 131072 | 22.6 | 28.0 | 45.0 |
| 12 | 524288 | 37.8 | 44.0 | 71.2 |
| 14 | 2097152 | 111.9 | 130.0 | 89.4 |

Largest qubit count that fitted: **14**.

## Estimates (500 x median step time, estimates — not measurements)

| qubits | median step ms | estimate 500 x median step ms |
|---|---|---|
| 10 | 45.0 | 22495.8 |
| 12 | 71.2 | 35595.1 |
| 14 | 89.4 | 44699.6 |

## Extra runs (16 / 18 qubits)

`python -m experiment.benchmark_quantum --n-qubits 16` was run. It did **not** print a JSON line: it failed with

```
ValueError: n_qubits must be in [2, 14], got 16
```

raised from `experiment/models.py:311` (`MAX_QUBITS = 14`, models.py:34). This is the simulator's hard qubit cap (a harness guard), not an out-of-memory condition. Per task step 5 I recorded it exactly and did **not** retry with other settings, so `--n-qubits 18` was **not** run.

`results/exp/quantum_resource_extra_prady-laptop.json` contains `[]` (no successful JSON lines were produced by the 16/18 runs).

## Problems

- 16 qubits is not measurable on this build: the `StatevectorSimulator` caps `n_qubits` at 14 (`MAX_QUBITS = 14`), so `--n-qubits 16` raises `ValueError` before any allocation/timing. No JSON line was emitted and `--n-qubits 18` was not attempted (step 5).
- Tests print many `ResourceWarning: unclosed file` messages (harmless; tests themselves pass).

## Not tested

- `--n-qubits 16` and `--n-qubits 18` were not successfully measured (simulator cap at 14 qubits).
- No hypothesis claim is made (measurement only; see TASK.md goal).
- No claim about error budget / schedule suitability is made here; numbers feed docs/schedule.md weeks 12-15.

## Test suite (step 1)

`git pull origin main` → already up to date.

`python -m unittest discover tests` → **Ran 153 tests, OK (skipped=2)** — 0 failures.
