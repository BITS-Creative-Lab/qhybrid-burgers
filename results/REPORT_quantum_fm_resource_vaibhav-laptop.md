# Report: quantum_fm adapter time/VRAM at the addendum config (worker: vaibhav-laptop)

Task #81: measure step time and GPU memory of the `quantum_fm` adapter at the
configuration fixed by `experiment/PREREGISTRATION_ADDENDUM_1.md` (budget 300,
`n_qubits` capped at 6 by `_quantum_fm_dims` in `experiment/models.py`). Measurement only: no hypothesis claim.

## Source state

- Branch: `task/81-vaibhav-laptop` (commit `3848810`, `main` already up to date after `git pull origin main`).
- New file only: `experiment/benchmark_quantum_fm.py`. No existing file was edited; `benchmark_quantum.py` was not edited (it hardcodes the `quantum` adapter and has no `--adapter` flag, so it cannot time `quantum_fm` through its command line).
- Not touched: `experiment/PREREGISTRATION*.md`, `burgers/`, `agent/`, `.github/`, existing tests.

## Addendum configuration used (not chosen by me)

- Adapter budget: 300 trainable parameters (addendum §2).
- `n_qubits`/`layers` from `_quantum_fm_dims(300, width=44)` = `(300, 2, 13)` → `n_qubits=2`, `layers=13` (cap of 6 enforced by `_quantum_fm_dims`; exactly 300 params, 300 trainable).
- Width 44, batch size 16 (addendum), target train split, device cuda.
- Warmup 3 steps, timed 15 steps (same as `experiment/benchmark_quantum.py`); each adapter measured in a fresh subprocess; peak allocated/reserved from `torch.cuda.max_memory_allocated/max_memory_reserved` after resetting stats post-warmup with base and data resident.

## Hardware and software versions

- GPU: NVIDIA GeForce RTX 5050 Laptop GPU
- Total VRAM: 8150.6 MiB (8151 MiB per `nvidia-smi`)
- Driver: 591.91 (nvidia-smi reports CUDA 13.1)
- torch: 2.14.1+cu130 (`torch.version.cuda` = 13.0)
- Python: 3.12.10

## Results

| adapter | n_qubits | layers | batch size | peak allocated MiB | peak reserved MiB | median step ms |
|---|---:|---:|---:|---:|---:|---:|
| `quantum_fm` | 2 | 13 | 16 | 68.29 | 70.00 | 134.21 |
| `quantum_ablated_fm` | 2 | 13 | 16 | 68.29 | 70.00 | 223.79 |

Estimates (task-requested, **labelled as estimates, not measurements**):
- `quantum_fm`: 300 × 134.21 ms ≈ **40.3 s** (40,263 ms)
- `quantum_ablated_fm`: 300 × 223.79 ms ≈ **67.1 s** (67,136 ms)

Full per-adapter records: `results/exp/quantum_fm_resource_vaibhav-laptop.json`
(`step_time_mean_ms`: 134.06 / 225.57; `wall_time_per_step_ms`: 134.10 / 225.64;
`free_vram_before_load_mib`: 7062.0; `total_vram_mib`: 8150.56).

Note on step-time noise: the GPU was shared with other user processes during the session
(`nvidia-smi` showed ~3.78 GiB already allocated; Chrome, Valorant, and other user
programs were running and I did not close user programs). A standalone smoke run of
`quantum_fm` gave a median of ~221.9 ms while the paired run measured 134.21 ms, so
step times carry system noise. Recorded values are exactly what the script produced;
no run was retried.

## Commands run

1. `git pull origin main` → already up to date.
2. `python -m unittest discover tests` → **Ran 168 tests, OK (skipped=2)**.
3. `python -m experiment.benchmark_quantum_fm --adapters quantum_fm quantum_ablated_fm --out results/exp/quantum_fm_resource_vaibhav-laptop.json` → both adapters measured successfully; no OOM, no guard stop.

## Problems

- `benchmark_quantum.py` cannot target `quantum_fm`/`quantum_ablated_fm` (adapter name hardcoded to `quantum`, no `--adapter` flag), so the new script `experiment/benchmark_quantum_fm.py` was written with the same JSON output fields plus an `adapter` field.
- GPU-heavy user programs could not be closed (shared session); concurrent GPU use is a condition of the measurement, not a failure.
- The measurement used `load_base()` with default config, i.e. checkpoint `base_w44_m12_b3_s400_seed0.pt`; the addendum names `base_w44_m12_b3_s1200_seed0.pt`. Base weights do not change forward/backward time or memory (identical architecture), so this does not affect the numbers, but the addendum's named checkpoint was not separately loaded in this run.

## Not tested

- No hypothesis claim or success/negative decision (measurement only; statistics come from pinned scripts, not my arithmetic).
- Original `quantum`/`quantum_ablated` adapters were not measured (not requested by the task).
- No out-of-memory run occurred, so OOM behaviour was not observed (rule: if a guard stops a run, record it exactly and do not retry — not triggered).
- Only batch size 16, width 44, budget 300, target data, cuda, and this GPU were measured; no other settings, hardware, or a quiet-GPU baseline were tested.
