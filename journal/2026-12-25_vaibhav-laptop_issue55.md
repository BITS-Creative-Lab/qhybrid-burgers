# 2026-12-25 vaibhav-laptop - issue #55: Cross-hardware repeat: seed 0 on vaibhav-laptop

- worker: vaibhav-laptop (Windows, GPU: NVIDIA GeForce RTX 5050 Laptop GPU)
- base: main @ 4739fc8
- models tried: nvidia/nvidia/nemotron-3.5-super-vl-120b-a12b
- finished with: nvidia/nvidia/nemotron-3.5-super-vl-120b-a12b
- wall time: 34.1 min
- python: 3.12.10

## Agent output (tail)

```
(not `main`), with no existing files modified.

## Summary

**Step 1 — `git pull origin main`**: already up to date. SHA `4739fc8f...`.

**Step 2 — tests**: `python -m unittest discover tests` → **112 tests, OK (skipped=2)**.

**Step 3 — driver**: `python -m experiment.real_run --seeds 0 --budget 300 --steps 500 --out-dir results/exp/repro_seed0_vaibhav-laptop` completed:
```
real-run driver finished in 1700.8s; base unchanged = True
```

**New files created only** (6 JSONs + report, nothing else):
- `results/exp/repro_seed0_vaibhav-laptop/`: `real_no_adapter_seed0.json`, `real_mlp_fm_seed0.json`, `real_fourier_fm_seed0.json`, `real_quantum_fm_seed0.json`, `real_quantum_ablated_fm_seed0.json`, `real_lora_fm_seed0.json`
- `results/REPORT_repro_seed0_vaibhav-laptop.md`

**Key results (no hypothesis claims):**
- Environment: RTX 5050 Laptop GPU, torch 2.14.1+cu130, cuda 13.0, python 3.12.10
- Wall time: driver 1700.8 s (~28.3 min); overall clock 01:02:17 → 01:31:24 (~28.8 min)
- Chosen LR matched for every adapter: **yes** (0.003 for all trained adapters; null for no_adapter on both)
- `base_unchanged = true` for every record: **yes**
- All 6 adapters' test shock-region relative L2 values moved only in the ~1e-8 to 1e-10 range vs. main's `results/exp/real/real_<adapter>_seed0.json`.

The repeat files live in the separate `results/exp/repro_seed0_vaibhav-laptop/` directory (not in `results/exp/real/`) and are a reproducibility check only, not part of the preregistered analysis.

```
