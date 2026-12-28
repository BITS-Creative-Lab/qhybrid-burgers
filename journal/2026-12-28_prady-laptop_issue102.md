# 2026-12-28 prady-laptop - issue #102: Save trained adapter weights and re-run seeds 0-9 (prady-laptop)

- worker: prady-laptop (Windows, GPU: NVIDIA GeForce RTX 4060 Laptop GPU)
- base: main @ 81649ee
- models tried: nvidia/nvidia/nemotron-3.5-super-vl-120b-a12b
- finished with: nvidia/nvidia/nemotron-3.5-super-vl-120b-a12b
- wall time: 51.6 min
- python: 3.12.12

## Agent output (tail)

```
y point here (it already passed: 195 tests, 193 passed, 2 skipped). Git status shows only intended changes; `.pt` checkpoints are gitignored and not committed.
Done. Task #102 complete on branch `task/102-prady-laptop`.

**Changes (small, reviewable):**
- `experiment/real_run.py:221` — `run_adapter` now saves `adapter.state_dict()` via `torch.save` to `results/exp/real/checkpoints/real_<adapter>_seed<seed>.pt` after best-LR selection, never overwriting an existing file; `out_dir=None` skips checkpointing (existing unit tests unaffected). `main()` passes `args.out_dir`. Over-5 MB checkpoints would go to `checkpoints/ignored/` and be logged in `results/exp/real/checkpoints_manifest_prady-laptop.json` (none were).
- `experiment/headroom.py` — `sweep_lr_instrumented` now also returns `"best_adapter"` (backward compatible; no keys removed, JSON serialization untouched).
- `tests/test_real_run_checkpoints.py` — new CPU tests (write/loadable, never-overwrite, no manifest for small checkpoints, placement).

**Results:** All 20 checkpoints produced (`quantum_fm` + `quantum_ablated_fm`, seeds 0–9, 3,404 bytes each, gitignored `.pt` not committed). `shock_relative_l2` matches earlier `results/exp/real/` records to within 1.94e-06 (reported as numbers, no hypothesis claim). Base checksum unchanged.

**Tests:** before 191 (189 pass, 2 skip); after 195 (193 pass, 2 skip) — all pre-existing tests pass. Report at `results/REPORT_checkpoints_prady-laptop.md`. Nothing committed (not asked).

```
