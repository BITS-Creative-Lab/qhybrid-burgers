# Report: real run seeds 0-4 on prady-laptop (task #46)

## Commands run

1. `git pull origin main` — already up to date with `origin/main`; no changes fetched.
2. `python -m unittest discover tests` — Ran 112 tests, OK (skipped=2). All tests pass.
3. `python -m experiment.real_run --seeds 0 1 2 3 4 --budget 300 --steps 500 --out-dir results/exp/real`

## Specs

- Git SHA: `bfff3fcaf07701d5337d5f1a340fbbb8f4f15bbe`
- GPU: NVIDIA GeForce RTX 4060 Laptop GPU
- CUDA: 12.4 (available), torch 2.6.0+cu124, Python 3.12.12
- Device resolved: cuda
- Seeds: 0, 1, 2, 3, 4
- Adapters (default): quantum_fm, quantum_ablated_fm, mlp_fm, fourier_fm, lora_fm; no_adapter recorded automatically (6 entries per seed)
- Budget: 300 trainable parameters; steps: 500; batch size 16; LR grid {1e-4, 3e-4, 1e-3, 3e-3}
- Base checkpoint: results/exp/checkpoints/base_w44_m12_b3_s1200_seed0.pt, pinned sha256 e18705c8227f272a8c595486ae6515f5eb28cf340c7ddc912f72bd01190109a4

## Wall time

Total wall time for the real-run driver: 3952.4 s (~65.9 min).

Driver final line: `real-run driver finished in 3952.4s; base unchanged = True`

## JSON files written

Number of JSON files written under results/exp/real/: 30 (5 seeds × 6 adapters).

Files: real_<adapter>_seed<seed>.json for adapters mlp_fm, fourier_fm, quantum_fm, quantum_ablated_fm, lora_fm, no_adapter and seeds 0-4. No existing files were edited or overwritten.

## Chosen LR per (seed, adapter)

| seed | mlp_fm | fourier_fm | quantum_fm | quantum_ablated_fm | lora_fm | no_adapter |
|------|--------|------------|------------|--------------------|---------|------------|
| 0 | 0.003 | 0.003 | 0.003 | 0.003 | 0.003 | None |
| 1 | 0.003 | 0.003 | 0.003 | 0.003 | 0.003 | None |
| 2 | 0.003 | 0.003 | 0.003 | 0.003 | 0.003 | None |
| 3 | 0.003 | 0.003 | 0.003 | 0.001 | 0.003 | None |
| 4 | 0.003 | 0.003 | 0.003 | 0.003 | 0.003 | None |

`no_adapter` has no training and no LR (recorded as null).

## Test shock-region relative L2 per (seed, adapter)

| seed | mlp_fm | fourier_fm | quantum_fm | quantum_ablated_fm | lora_fm | no_adapter |
|------|--------|------------|------------|--------------------|---------|------------|
| 0 | 0.532752 | 0.547055 | 0.491652 | 0.500476 | 0.546219 | 0.610327 |
| 1 | 0.531810 | 0.549712 | 0.498545 | 0.497798 | 0.547294 | 0.610327 |
| 2 | 0.543450 | 0.547932 | 0.501515 | 0.502422 | 0.544766 | 0.610327 |
| 3 | 0.544214 | 0.550350 | 0.499711 | 0.510096 | 0.546976 | 0.610327 |
| 4 | 0.532317 | 0.547689 | 0.497956 | 0.524345 | 0.547687 | 0.610327 |

Values are `test_metrics.shock_relative_l2` from each JSON record.

## Frozen base checksum

`base_unchanged` was true for every one of the 30 records. The base checksum before and after each adapter run matched the pinned sha256 `e18705c8...` and the final post-run checksum also matched, so the driver's `base unchanged = True` holds.

## Not tested / not done

- Seeds 5-9 are not part of this task (run on the other worker per TASK.md).
- The paired bootstrap and decision rule are computed by the pinned `experiment/analyze.py` script, not by this task; no hypothesis result is claimed here.
- No existing file, experiment code, PREREGISTRATION*.md, burgers/, agent/ or .github/ was edited.
