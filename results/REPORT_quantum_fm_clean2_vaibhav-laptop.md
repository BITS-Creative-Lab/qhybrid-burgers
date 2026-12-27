# Report: task #91 — quantum_fm timing with a Windows-tolerant guard (worker: vaibhav-laptop)

## Specs

- New script: `experiment/benchmark_quantum_fm_clean2.py` (created; `benchmark_quantum_fm_clean.py` and `benchmark_quantum_fm.py` were NOT edited, per the task).
- New test: `tests/test_benchmark_guard2.py` (created; no existing file edited).
- Run order (6 fresh-process runs): quantum_fm, quantum_ablated_fm, quantum_ablated_fm, quantum_fm, quantum_fm, quantum_ablated_fm.
- 20 warmup + 200 timed steps per run; checkpoint `base_w44_m12_b3_s1200_seed0.pt`; config: width 44, modes 12, blocks 3, budget 300, batch 16, lr 1e-3, seed 0, device cuda.
- Computed dims: n_qubits=2, layers=13 (exact 300-param budget).
- Guard: refuse if any of 5 nvidia-smi utilization readings (1 s apart) is above 5%, or used GPU memory above 1024 MiB, or any listed process is type C or C+G other than this run's own Python PID. Type-G (display-only) processes are allowed and recorded.
- Result JSON: `results/exp/quantum_fm_clean2_vaibhav-laptop.json`.

## Commands run

1. `git pull origin main` — already up to date (SHA 17ae503a96ee054088dfb284e1e2ca22083d5d33).
2. `python -m unittest discover tests` — before changes: 177 tests, OK (skipped=2).
3. `python -m unittest tests.test_benchmark_guard2 -v` — 6 tests, OK.
4. `python -m unittest discover tests` — after changes: 183 tests, OK (skipped=2).
5. `python -m experiment.benchmark_quantum_fm_clean2 --out results/exp/quantum_fm_clean2_vaibhav-laptop.json`.

## Hardware / versions (from the result JSON)

- GPU: NVIDIA GeForce RTX 5050 Laptop GPU, total VRAM 8150.6 MiB, driver 591.91 (CUDA 13.0 per nvidia-smi; torch reports cuda 13.0).
- torch 2.14.1+cu130, Python 3.12.10, Windows.
- git SHA: 17ae503a96ee054088dfb284e1e2ca22083d5d33.
- Wall time: 57.2 s.

## Results

All 6 runs were **refused by the guard before any measurement ran**, so no step timings, peak memory, or medians were obtained. Per TASK.md rule 4 this refusal is the recorded result; no retry with other settings was done.

Guard readings per run (readings in %; memory in MiB):

| run | adapter | utilization readings | max util | memory used | nvidia-smi processes (type) | guard decision |
|-----|---------|----------------------|----------|-------------|-----------------------------|----------------|
| 0 | quantum_fm | 0, 0, 6, 0, 0 | 6 | 872 | 18 procs, all C+G | REFUSED (util 6% > 5; 18 compute procs) |
| 1 | quantum_ablated_fm | 0, 0, 0, 0, 6 | 6 | 877 | 18 procs, all C+G | REFUSED (util 6% > 5; 18 compute procs) |
| 2 | quantum_ablated_fm | 2, 2, 0, 0, 0 | 2 | 833 | 18 procs, all C+G | REFUSED (18 compute procs) |
| 3 | quantum_fm | 0, 0, 0, 0, 1 | 1 | 874 | 18 procs, all C+G | REFUSED (18 compute procs) |
| 4 | quantum_fm | 0, 0, 1, 1, 1 | 1 | 600 | 14 procs, all C+G | REFUSED (14 compute procs) |
| 5 | quantum_ablated_fm | 0, 2, 0, 2, 3 | 3 | — | 14 procs, all C+G | REFUSED (14 compute procs) |

Memory stayed between 600 and 877 MiB (limit 1024 MiB), so the memory guard never triggered. Utilization exceeded 5% once (a single 6% reading in runs 0 and 1); every refusal was driven by, or co-driven by, the presence of 14–18 compute-typed (C+G) processes.

Refused runs: **6 of 6**.

### Results table (measurement required, but all runs refused)

| adapter | n_qubits | layers | batch size | peak allocated MiB | peak reserved MiB | median-of-medians step ms | spread across repeats |
|---------|----------|--------|------------|--------------------|-------------------|---------------------------|-----------------------|
| quantum_fm | 2 | 13 | 16 | — (refused) | — (refused) | — | — |
| quantum_ablated_fm | 2 | 13 | 16 | — (refused) | — (refused) | — | — |

### 300 × median step time estimate (per adapter, an estimate, not a measurement)

No median step time was measured (all runs refused), so the 300 × median estimate cannot be computed for either adapter. This was NOT tested.

### Spread under 5%?

- quantum_fm: N/A (no completed repeats).
- quantum_ablated_fm: N/A (no completed repeats).

### Clock and temperature log summary

nvidia-smi clock/temperature/utilization logged before and after each run:

- Temperature: 40–42 °C throughout (idle).
- SM/graphics clock: 180–277 MHz in most before/after snapshots; one snapshot (run 4 before) showed 1830 MHz (P-state boost) with 0% utilization.
- Utilization snapshots: 0–10%; guard 5-reading samples stayed at 0–6%.
- Idle GPU behavior consistent with #89 background (idle ~225 MHz, 40 °C).

## Problems

The guard refuses every run on this Windows machine. On WDDM, `nvidia-smi` reports **all** display/system processes (explorer.exe, TextInputHost.exe, WidgetBoard.exe, ShellExperienceHost.exe, msedgewebview2.exe, ApplicationFrameHost, SearchHost, CrossDeviceResume, PhoneExperienceHost, ShellHost, WindowsTerminal, ArmouryCrate, StartMenuExperienceHost, opencode-desktop, WhatsApp.Root, and others) as type **C+G**, not type G. The task's guard rule refuses any C or C+G process other than this run's own PID, so the 14–18 display processes present on this idle machine cause every run to be refused before measurement. The memory limit (1024 MiB) was never exceeded (600–877 MiB used), and utilization was below 5% in all but isolated single readings.

Consequently the timing that #85 and #89 could not get was still not obtained: **0 of 6 runs produced measurements.** This matches TASK.md rule 4 (refusal is the result; no retry).

## Not tested

- Successful end-to-end measurement path (no run passed the guard on this machine).
- The memory-refusal path (used memory never exceeded 1024 MiB during the run).
- The 300 × median step-time estimate and the under-5% spread check (no medians to compute).
- Behavior on a Linux/display-type-G machine where the guard's type distinction behaves as designed.
