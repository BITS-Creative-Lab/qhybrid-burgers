# Report: Task #85 — Clean-conditions rerun of the quantum_fm timing (worker: vaibhav-laptop)

## Goal (from TASK.md)
Repeat the #81 measurement of `quantum_fm` and `quantum_ablated_fm` under controlled conditions, measurement only — no hypothesis claim. This run was **blocked before any timed measurement** because the machine could not be made quiet (see Problems).

## Specs / environment
- git SHA: `b26e9d38083e40a711027d9d68cf2eed70d1643f` (HEAD, branch `task/85-vaibhav-laptop`, [ahead 1] of `origin/main`)
- Worker: `vaibhav-laptop`
- GPU: NVIDIA GeForce RTX 5050 Laptop GPU, total VRAM 8150.56 MiB
- Driver: 591.91 (nvidia-smi), CUDA 13.1 (nvidia-smi) / torch CUDA 13.0
- torch: 2.14.1+cu130
- Python: 3.12.10
- Prerequisite check: `experiment/benchmark_quantum_fm.py` (from PR #83 / Task #81) IS present on `main`/`origin/main` (commit `94707bd`), so the prerequisite is satisfied; `HEAD == origin/main == d689982` at task start and the WIP commit `b26e9d3` ("WIP task #85") already contained `experiment/benchmark_quantum_fm_clean.py`.

## Commands run
1. `git pull origin main` → "Already up to date."
2. `python -m unittest discover tests` → **Ran 177 tests, OK (skipped=2)** → 175 passed, 0 failed, 2 skipped.
3. `python -m experiment.benchmark_quantum_fm_clean --out results/exp/quantum_fm_clean_vaibhav-laptop.json` → ran, wrote `results/exp/quantum_fm_clean_vaibhav-laptop.json`; all 6 runs refused (see below).

## Result data file
`results/exp/quantum_fm_clean_vaibhav-laptop.json` (new file, untracked). Contains the run payload, per-run nvidia-smi before/after readings, and the per-adapter summary (all null because every run was refused).

## Result table
Per TASK.md the table needs: adapter, n_qubits, layers, batch size, peak allocated MiB, peak reserved MiB, median-of-medians step ms, spread across repeats.

| adapter | n_qubits | layers | batch size | peak allocated MiB | peak reserved MiB | median-of-medians step ms | spread across repeats |
|---|---|---|---|---|---|---|---|
| quantum_fm | 2 (configured) | 13 (configured) | 16 (configured) | not measured | not measured | not measured | not measured |
| quantum_ablated_fm | 2 (configured) | 13 (configured) | 16 (configured) | not measured | not measured | not measured | not measured |

n_qubits/layers come from `_quantum_fm_dims(budget=300, width=44)` = (2, 13), giving exactly 300 trainable params at the addendum budget; batch size 16 per the addendum. All values are **configured only — no measurement was taken**, because every run was refused by the quiet-machine guard before any GPU work.

## Estimate: 300 x median step time
Per adapter, labelled as an estimate and not a measurement:
- quantum_fm: **not available** (no median step time measured — all runs refused)
- quantum_ablated_fm: **not available** (no median step time measured — all runs refused)

## Spread under 5%?
- quantum_fm: **not available** (cannot compute spread without measured medians)
- quantum_ablated_fm: **not available**

## Clock and temperature log summary
The guard queries nvidia-smi before (and after) each run, so clock/temperature/utilization readings were captured even though the runs were refused. Across the 6 refused runs (order: quantum_fm, quantum_ablated_fm, quantum_ablated_fm, quantum_fm, quantum_fm, quantum_ablated_fm):

- GPU clock (SM): ~2730–2842 MHz
- Temperature: ~74–77 °C
- GPU utilization: ~79–98 %
- GPU memory used: ~3328–3409 MiB (of 8150 MiB)

These readings confirm the GPU was under sustained heavy load (clocks high, temperature mid-70s, utilization mostly 86–98%) and far above the 300 MiB used-memory limit — the machine was **not quiet**.

## Problems
1. **Machine not quiet.** At the start of the task `nvidia-smi` showed ~24 GPU processes (Google Chrome, VALORANT, RazerAppEngine, WhatsApp, Edge WebView, Windows Shell/Explorer/etc.) and GPU memory used of ~4.5–4.6 GiB (>300 MiB limit). The task requires closing Chrome/games/every GPU program; I am unable to close the user's programs, so per TASK.md I did not start the timed runs and report this here.
2. **Script refused to run.** `experiment/benchmark_quantum_fm_clean.py` guard (requirement (a)) checks nvidia-smi before every run and refuses if another GPU process is present or GPU memory used > 300 MiB. All 6 runs in the required order (`quantum_fm, quantum_ablated_fm, quantum_ablated_fm, quantum_fm, quantum_fm, quantum_ablated_fm`) were refused with reason "machine not quiet: 24 other GPU process(es) and/or ~3328–3409 MiB GPU memory used (limit 300 MiB)". No timed steps were executed, no OOM occurred.
3. **Checkpoint (requirement (c)):** `load_base` accepts the checkpoint via config fields (no existing file edited). The script targets `base_w44_m12_b3_s1200_seed0.pt` (base_steps=1200 → `base_checkpoint_path` resolves to `results/exp/checkpoints/base_w44_m12_b3_s1200_seed0.pt`, which exists). The default would have been `base_w44_m12_b3_s400_seed0.pt` (base_steps=400). Because the loader can take the checkpoint name without editing an existing file, **no problem is recorded for (c)**; the named checkpoint would be used on a quiet machine. It was not actually loaded because all runs were refused first.

## Files changed / created
- Created: `experiment/benchmark_quantum_fm_clean.py` — the clean-conditions wrapper script (new file; `experiment/benchmark_quantum_fm.py` was NOT edited). Note: commit `b26e9d3` ("WIP task #85") on this branch already contained a version of this file; my version is a strict superset of it (0 deletions) and only adds the AGENTS.md rule-5 result-record fields (git SHA, seed, wall time).
- Created: `results/exp/quantum_fm_clean_vaibhav-laptop.json` — result record (all runs refused).
- No existing files were edited; `experiment/PREREGISTRATION*.md`, `burgers/`, `agent/`, `.github/` were not touched.

## Not tested
Because the machine could not be quieted and the script refused every run, the following were NOT tested / NOT measured:
- The actual 20 warmup + 200 timed step measurement for either adapter.
- Per-run median, 10th/90th percentile, mean, standard deviation of step time.
- Peak allocated / reserved MiB per run.
- Median-of-medians across 3 repeats and the spread (max-min as % of median).
- Whether the spread is under 5% for either adapter.
- The estimate 300 x median step time for either adapter.
- Loading of `base_w44_m12_b3_s1200_seed0.pt` during an actual run (loader accepts it, but no run reached `load_base`).
- Any GPU-out-of-memory behaviour (no allocations were attempted).

## Bottom line
No timing measurement was obtained. The guard worked as designed (refused a busy machine), but the prerequisite condition of TASK.md (a quiet machine) could not be met because the user's GPU-using programs could not be closed. To complete the measurement, close Chrome/VALORANT and other GPU users, re-run `python -m experiment.benchmark_quantum_fm_clean --out results/exp/quantum_fm_clean_vaibhav-laptop.json`, and confirm `refused_runs` is 0 with non-null medians/spreads in the summary.
