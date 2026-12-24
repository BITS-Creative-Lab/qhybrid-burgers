# 2026-12-24 vaibhav-laptop - issue #47: Real run: seeds 5-9 on vaibhav-laptop

- worker: vaibhav-laptop (Windows, GPU: NVIDIA GeForce RTX 5050 Laptop GPU)
- base: main @ 958e3d9
- models tried: nvidia/nvidia/nemotron-3.5-super-vl-120b-a12b
- finished with: nvidia/nvidia/nemotron-3.5-super-vl-120b-a12b
- wall time: 161.8 min
- python: 3.12.10

## Agent output (tail)

```
antum_fm_seed8.json
	results/exp/real/real_quantum_fm_seed9.json

nothing added to commit but untracked files present (use "git add" to track)
> build · nvidia/nemotron-3.5-super-vl-120b-a12b
Task complete. Here's a summary of everything accomplished:

## Completed Task #47: Real Run Seeds 5-9 on vaibhav-laptop

### Steps Completed
1. **`git pull origin main`** — already up to date on branch `task/47-vaibhav-laptop`
2. **`python -m unittest discover tests`** — 112 tests, OK (skipped=2)
3. **`python -m experiment.real_run --seeds 5 6 7 8 9 --budget 300 --steps 500 --out-dir results/exp/real`** — finished successfully in 7963.7s with `base unchanged = True`

### Files Created
- 30 JSON records in `results/exp/real/` (5 seeds × 6 adapters including `no_adapter`)
- `results/REPORT_real_run_seeds5-9_vaibhav-laptop.md`

### Report Contents
- **Git SHA**: `bfff3fcaf07701d5337d5f1a340fbbb8f4f15bbe`
- **GPU**: NVIDIA GeForce RTX 5050 Laptop GPU (CUDA 13.0, torch 2.14.1)
- **Wall time**: 7963.7s (driver reported)
- **JSON files**: 30 written
- **base_unchanged**: `true` for every record
- **Chosen LR**: 0.003 for all trainable adapters across all seeds; `None` for no_adapter
- **Shock-region relative L2**: table included per (seed, adapter), ranging from ~0.49–0.55 for adapters vs 0.610327 for no_adapter
- **Tests**: 112 passed, 2 skipped

All AGENTS.md rules followed — no existing files modified, no hypothesis claims, no edits to agent/, .github/, burgers/, or PREREGISTRATION*.md.

```
