# 2026-12-26 vaibhav-laptop - issue #68: Quantum adapter GPU resource sweep on vaibhav-laptop

- worker: vaibhav-laptop (Windows, GPU: NVIDIA GeForce RTX 5050 Laptop GPU)
- base: main @ ae14bf5
- models tried: nvidia/nvidia/nemotron-3.5-super-vl-120b-a12b
- finished with: nvidia/nvidia/nemotron-3.5-super-vl-120b-a12b
- wall time: 3.8 min
- python: 3.12.10

## Agent output (tail)

```

**Step 3 — sweep (10/12/14 qubits):** `python -m experiment.benchmark_quantum --out results/exp/quantum_resource_sweep_vaibhav-laptop.json`

| qubits | state bytes | peak alloc MiB | peak reserved MiB | median step ms |
|--------|-------------|----------------|-------------------|----------------|
| 10 | 131,072 | 70.03 | 72.0 | 42.38 |
| 12 | 524,288 | 85.58 | 88.0 | 69.15 |
| 14 | 2,097,152 | 159.68 | 174.0 | 84.97 |

**Step 4 — extra runs:** `python -m experiment.benchmark_quantum --n-qubits 16` errored with `ValueError: n_qubits must be in [2, 14], got 16` — the simulator hard-caps at `MAX_QUBITS = 14` (`experiment/models.py`). No JSON line was printed, so the 50%-VRAM gate couldn't be evaluated and `--n-qubits 18` was not attempted. Saved empty list `[]` to `results/exp/quantum_resource_extra_vaibhav-laptop.json` (recorded exactly, not retried, per rule 5).

**Environment:** NVIDIA GeForce RTX 5050 Laptop GPU, 8151 MiB VRAM (nvidia-smi), driver 591.91, torch 2.14.1+cu130 (CUDA 13.0), Python 3.12.10.

**Deliverables (new files only):**
- `results/exp/quantum_resource_sweep_vaibhav-laptop.json`
- `results/exp/quantum_resource_extra_vaibhav-laptop.json`
- `results/REPORT_gpu_sweep_vaibhav-laptop.md` — contains the table, largest fitted qubit (14), 500× median estimates clearly labelled as estimates (10→~21.2s, 12→~34.6s, 14→~42.5s), commands run, problems, and a Not tested section.

No hypothesis claim was made (measurement only). Largest qubit count that fitted: **14**.

```
