# 2026-12-26 vaibhav-laptop - issue #89: Run the clean quantum_fm timing on a quiet GPU (rerun of #85)

- worker: vaibhav-laptop (Windows, GPU: NVIDIA GeForce RTX 5050 Laptop GPU)
- base: main @ ff91aa4
- models tried: nvidia/nvidia/nemotron-3.5-super-vl-120b-a12b
- finished with: nvidia/nvidia/nemotron-3.5-super-vl-120b-a12b
- wall time: 3.6 min
- python: 3.12.10

## Agent output (tail)

```
eriment.benchmark_quantum_fm_clean --out results/exp/quantum_fm_clean_rerun_vaibhav-laptop.json`

**Result: no measurement obtained — all 6 runs refused** (3 × `quantum_fm`, 3 × `quantum_ablated_fm`). The script's pre-run guard refuses when another GPU process is present or GPU memory used > 300 MiB. The machine carries ~19 Windows WDDM/display system processes (explorer, LockApp, msedgewebview2, opencode-desktop, etc.) using ~642 MiB of the 8151 MiB VRAM, so every run was refused before any forward/backward step ran. Per TASK.md step 3 I recorded this exactly and did not retry or close/kill anything.

**Environment recorded:** NVIDIA GeForce RTX 5050 Laptop GPU, 8151 MiB VRAM, driver 591.91, torch 2.14.1+cu130 (CUDA 13.0), Python 3.12.10, git SHA cb361b0c. Clock/temp log across all 6 refused runs: 225 MHz, 40 C, 0% utilization — GPU idle.

**Files created (new files only):**
- `results/exp/quantum_fm_clean_rerun_vaibhav-laptop.json` — full script payload (6 refused runs, summary nulls)
- `results/REPORT_quantum_fm_clean_rerun_vaibhav-laptop.md` — report with the results table (all N/A, no measurement), the 300× median-step estimate section (not applicable — labelled as such, not a measurement), spread-under-5% (N/A), clock/temperature log summary, refused-run count (6), commands run, problems, and a Not tested section.

No hypothesis claim was made; this was measurement-only and the measurement could not be taken because the machine failed the script's quiet-machine guard.

```
