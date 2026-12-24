# 2026-12-24 prady-laptop - issue #39: Build experiment/real_run.py (real-run driver, part 1 of 2)

- worker: prady-laptop (Windows, GPU: NVIDIA GeForce RTX 4060 Laptop GPU)
- base: main @ d4639cf
- models tried: nvidia/nvidia/nemotron-3.5-super-vl-120b-a12b
- finished with: nvidia/nvidia/nemotron-3.5-super-vl-120b-a12b
- wall time: 23.7 min
- python: 3.12.12

## Agent output (tail)

```
quired files, no existing files edited, on branch `task/39-prady-laptop`:

- **`experiment/real_run.py`** — real-run driver (part 1 of 2). CLI: `--seeds` (default 0..9), `--adapters` (default the 5 `_fm` adapters), `--budget` (default 300), `--steps` (default 500), `--device`, `--out-dir` (default `results/exp/real`). For each seed/adapter it reuses `experiment.headroom.sweep_lr_instrumented` over `{1e-4, 3e-4, 1e-3, 3e-3}`, selects LR on TARGET validation shock-region rel-L2 only, reports TARGET test metrics once, records `no_adapter` per seed, writes `real_<adapter>_seed<seed>.json` with skip-on-existing (resume-safe), and verifies the frozen base checkpoint against pinned sha256 `e18705c8...` before and after. Each JSON carries git SHA, full config, seed, chosen LR, val/test metrics (shock/all/non-shock), torch/CUDA/python versions, GPU name, wall time, parameter count.
- **`tests/test_real_run_driver.py`** — CPU-only, each < 10 s, tiny 2-step config, temp out dir: file naming, no-overwrite + resume, JSON schema.
- **`results/REPORT_real_run_driver_prady-laptop.md`** — report with specs, commands, results, problems, not-tested (no hypothesis claims).

## Verification

`python -m unittest discover -s tests` → **96 passed, 0 failed, 2 skipped** (the 2 skips are pre-existing Linux-only `test_harness` tests; no regressions, no existing test modified).

The real experiment was intentionally **not run** per the task; no hypothesis claim is made. Not committing (not requested).

```
