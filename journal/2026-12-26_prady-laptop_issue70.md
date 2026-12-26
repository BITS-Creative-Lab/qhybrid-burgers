# 2026-12-26 prady-laptop - issue #70: Quantum adapter GPU resource sweep on prady-laptop

- worker: prady-laptop (Windows, GPU: NVIDIA GeForce RTX 4060 Laptop GPU)
- base: main @ 4a7ef84
- models tried: nvidia/nvidia/nemotron-3.5-super-vl-120b-a12b
- finished with: nvidia/nvidia/nemotron-3.5-super-vl-120b-a12b
- wall time: 4.3 min
- python: 3.12.12

## Agent output (tail)

```
sults/exp/quantum_resource_extra_prady-laptop.json
?? results/exp/quantum_resource_sweep_prady-laptop.json

Task complete. Only three new files created, no existing files edited, on branch `task/70-prady-laptop`.

**Step 1 — tests:** `git pull origin main` (already up to date); `python -m unittest discover tests` → **Ran 153 tests, OK (skipped=2), 0 failures.**

**Step 3 — sweep (10/12/14 qubits):** wrote `results/exp/quantum_resource_sweep_prady-laptop.json`:
| qubits | state bytes | peak alloc MiB | peak reserved MiB | median step ms |
|---|---|---|---|---|
| 10 | 131072 | 22.6 | 28.0 | 45.0 |
| 12 | 524288 | 37.8 | 44.0 | 71.2 |
| 14 | 2097152 | 111.9 | 130.0 | 89.4 |

**Step 4/5 — 16 qubits:** `python -m experiment.benchmark_quantum --n-qubits 16` failed with `ValueError: n_qubits must be in [2, 14], got 16` — the simulator's hard cap `MAX_QUBITS = 14` (experiment/models.py:34) stopped it before any JSON line was produced. Per step 5 I recorded it exactly and did **not** run 18. `results/exp/quantum_resource_extra_prady-laptop.json` = `[]`.

**Environment:** RTX 4060 Laptop GPU, 8188 MiB VRAM, driver 621.40, torch 2.6.0+cu124, CUDA 12.4, Python 3.12.12.

**Report:** `results/REPORT_gpu_sweep_prady-laptop.md` — table, largest fitted qubit (14), 500× median-step estimates labelled as estimates, commands run, problems (16/18 not measurable due to simulator cap), and Not tested section.

Largest qubit count that fitted: **14**. No hypothesis claim made (measurement only).

```
