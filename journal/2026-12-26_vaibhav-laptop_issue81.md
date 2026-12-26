# 2026-12-26 vaibhav-laptop - issue #81: Time and VRAM of the quantum_fm adapter at the preregistered config

- worker: vaibhav-laptop (Windows, GPU: NVIDIA GeForce RTX 5050 Laptop GPU)
- base: main @ 156bbc7
- models tried: nvidia/nvidia/nemotron-3.5-super-vl-120b-a12b
- finished with: nvidia/nvidia/nemotron-3.5-super-vl-120b-a12b
- wall time: 8.2 min
- python: 3.12.10

## Agent output (tail)

```
, `.github/` untouched.

**Step 5 — Measurement** (`python -m experiment.benchmark_quantum_fm --adapters quantum_fm quantum_ablated_fm --out results/exp/quantum_fm_resource_vaibhav-laptop.json`):

| adapter | n_qubits | layers | batch | peak alloc MiB | peak reserved MiB | median step ms |
|---|---:|---:|---:|---:|---:|---:|
| quantum_fm | 2 | 13 | 16 | 68.29 | 70.00 | 134.21 |
| quantum_ablated_fm | 2 | 13 | 16 | 68.29 | 70.00 | 223.79 |

Estimates (task-requested, **not measurements**): 300 × median → `quantum_fm` ≈ 40.3 s, `quantum_ablated_fm` ≈ 67.1 s. Full record in `results/exp/quantum_fm_resource_vaibhav-laptop.json`.

**Environment:** NVIDIA GeForce RTX 5050 Laptop GPU, 8150.6 MiB VRAM, driver 591.91, torch 2.14.1+cu130 (CUDA 13.0), Python 3.12.10. No OOM or guard stop.

**Report:** `results/REPORT_quantum_fm_resource_vaibhav-laptop.md` contains the table, the two 300× estimates clearly labelled as estimates, commands run, problems (GPU shared with user processes — step times carry noise; new script needed; base checkpoint used was the default `s400` rather than the addendum-named `s1200`, which is weight-irrelevant for time/memory), and a Not tested section. No hypothesis claim was made.

One caveat worth noting: concurrent GPU use by other user programs (Chrome, Valorant, etc.) could not be avoided in this shared session, and a standalone smoke run showed step-time variance (~221 ms vs 134 ms in the paired run), so the numbers are exactly as measured, not retried.

```
