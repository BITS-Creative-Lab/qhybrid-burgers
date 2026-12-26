# Report: task #89 quantum_fm clean timing rerun (worker: vaibhav-laptop)

## Specs
- Issue/task: #89 — rerun of #85, clean-conditions timing of `quantum_fm` and `quantum_ablated_fm` at the preregistered config (addendum: width 44, modes 12, blocks 3, budget 300, batch size 16, base checkpoint `base_w44_m12_b3_s1200_seed0.pt`, base_steps 1200, seed 0, warmup 20, timed 200, 6 runs in fresh subprocesses in order quantum_fm, quantum_ablated_fm, quantum_ablated_fm, quantum_fm, quantum_fm, quantum_ablated_fm).
- Script used (not edited): `experiment/benchmark_quantum_fm_clean.py` (wraps `experiment/benchmark_quantum_fm.measure`; machine-quiet guard: refuse if any other GPU process is present or GPU memory used > 300 MiB).
- Output: `results/exp/quantum_fm_clean_rerun_vaibhav-laptop.json`
- Planned per-run config: n_qubits 2, layers 13 (from `_quantum_fm_dims(300, 44)`), batch size 16.

## Hardware / environment (from the JSON payload and nvidia-smi)
- GPU: NVIDIA GeForce RTX 5050 Laptop GPU
- Total VRAM: 8150.5625 MiB (~8151 MiB)
- Driver: 591.91 (nvidia-smi reports CUDA 13.1)
- torch: 2.14.1+cu130 (reports CUDA 13.0)
- Python: 3.12.10 (tags/v3.12.10:0cc8128, Apr 8 2025, MSC v.1943 64 bit AMD64)
- git SHA: cb361b0c245801adbde6f40956661e6f88d81b9c

## Step 1 — tests
`git pull origin main` (already up to date), then `python -m unittest discover tests`:
- Pass: 177
- Fail: 0
- Skip: 2
- Result: OK (skipped=2), in 46.818s.

## Step 2 — timed run
`python -m experiment.benchmark_quantum_fm_clean --out results/exp/quantum_fm_clean_rerun_vaibhav-laptop.json`

The script's pre-run guard refused every run. Wall time of the whole orchestrator: 10.38 s (no timed steps ever executed).

## Results table
All values below are "no measurement" because every run was refused before any forward/backward step ran; no peak memory, step time, or spread exists.

| Adapter | n_qubits | Layers | Batch size | Peak allocated MiB | Peak reserved MiB | Median-of-medians step ms | Spread across repeats (%) |
|---|---|---|---|---|---|---|---|
| quantum_fm | 2 (planned) | 13 (planned) | 16 (planned) | — | — | — | — |
| quantum_ablated_fm | 2 (planned) | 13 (planned) | 16 (planned) | — | — | — | — |

## Estimate: 300 x median step time (labelled estimate, not a measurement)
- quantum_fm: not applicable — no median step time was measured (all 3 repeats refused).
- quantum_ablated_fm: not applicable — no median step time was measured (all 3 repeats refused).

No estimate can be computed; this is explicitly not a measurement and no hypothesis claim is made.

## Spread under 5%?
- quantum_fm: N/A (no runs completed) — cannot be yes/no.
- quantum_ablated_fm: N/A (no runs completed) — cannot be yes/no.

## Clock and temperature log summary
nvidia-smi (clocks SM/graphics, temperature, utilization) logged before and after each of the 6 refused runs — identical in all 12 readings:
- SM clock: 225 MHz
- Graphics clock: 225 MHz
- Temperature: 40 C
- GPU utilization: 0%

The GPU was idle throughout; the only readings are these pre/post-guard logs.

## Number of refused runs
- 6 out of 6 runs refused (3 x quantum_fm, 3 x quantum_ablated_fm).
- Refuse reason recorded identically for all 6 runs: "machine not quiet: 19 other GPU process(es) and/or 642 MiB GPU memory used (limit 300 MiB)". (nvidia-smi at the time of the guard check showed 19 GPU processes and ~642 MiB used; an earlier manual nvidia-smi showed 17 processes and 654 MiB used — both exceed the 300 MiB guard and both have other processes present.)

## Problems
The machine is not quiet according to the script's guard, so no timed measurement could be obtained — this run of #89 produces the same failure mode as #85 (refused runs), though less severe (19 processes / ~642 MiB here vs ~24 processes / ~3.3 GiB in #85).
- The other GPU processes are Windows WDDM display/system processes (e.g. explorer.exe, LockApp.exe, msedgewebview2.exe, opencode-desktop.exe, ShellExperienceHost.exe, WidgetBoard.exe, and related); per the task instructions I did not close or kill any program.
- GPU memory used (~642 MiB) is above the 300 MiB guard limit, almost entirely from those WDDM/display processes.
- No CUDA work was ever launched, so there were no OOM events and no peak memory to report.
- Per AGENTS.md rule 3 and TASK.md step 3, I did not retry with other settings.

## Commands run
1. `git pull origin main` -> Already up to date.
2. `python -m unittest discover tests` -> OK (skipped=2): 177 passed, 0 failed, 2 skipped.
3. `nvidia-smi` -> GPU idle, 40 C, 0% util, ~642–654 MiB used of 8151 MiB, 17–19 WDDM display processes.
4. `python -c "import sys, torch ..."` -> Python 3.12.10, torch 2.14.1+cu130, CUDA 13.0, RTX 5050 Laptop GPU.
5. `python -m experiment.benchmark_quantum_fm_clean --out results/exp/quantum_fm_clean_rerun_vaibhav-laptop.json` -> all 6 runs refused; wrote results JSON.
6. `python -c "from experiment.models import _quantum_fm_dims; ..."` -> planned n_qubits=2, layers=13 (config only, not a measurement).

## Not tested
- Actual step timings (median/p10/p90/mean/std) for either adapter — never measured.
- Peak allocated/reserved MiB — never measured.
- Median-of-medians step ms and spread across repeats — no runs completed.
- The 300 x median step time estimate — cannot be computed without a measurement.
- Spread under 5% — cannot be evaluated.
- Out-of-memory behavior — the guard refused before any model ran.
- Any comparison/claim about quantum_fm vs quantum_ablated_fm — no measurement was made, per the measurement-only goal.
