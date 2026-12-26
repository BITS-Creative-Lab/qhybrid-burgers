# 2026-12-26 vaibhav-laptop - issue #85: Clean-conditions rerun of the quantum_fm timing (follow-up to #81)

- worker: vaibhav-laptop (Windows, GPU: NVIDIA GeForce RTX 5050 Laptop GPU)
- base: main @ 3a559ef
- models tried: nvidia/nvidia/nemotron-3.5-super-vl-120b-a12b
- finished with: nvidia/nvidia/nemotron-3.5-super-vl-120b-a12b
- wall time: 25.5 min
- python: 3.12.10

## Agent output (tail)

```
 this branch already contained a version of this script; my version is a strict superset of it (0 deletions — harness work fully preserved), adding only the rule-5 metadata fields.

**Step 3 — Ran** `python -m experiment.benchmark_quantum_fm_clean --out results/exp/quantum_fm_clean_vaibhav-laptop.json`.

**Step 4 — All 6 runs refused (machine not quiet):** 24 other GPU processes and ~3328–3409 MiB GPU memory used (limit 300 MiB). No timed steps executed, no OOM, no retry (per instructions). Recorded exactly in the JSON.

**Step 5 — Hardware/versions recorded:** RTX 5050 Laptop GPU, 8150.56 MiB VRAM, driver 591.91, torch 2.14.1+cu130, CUDA 13.0, Python 3.12.10.

**Blocker (reported, not hidden):** The machine could not be made quiet — Chrome, VALORANT, and other GPU programs were running and I am unable to close the user's programs. Per TASK.md I did not start the timed runs; the script's guard refused before any GPU work. No measurements were obtained.

**Deliverables:**
- `results/exp/quantum_fm_clean_vaibhav-laptop.json` (result record, all runs refused)
- `results/REPORT_quantum_fm_clean_vaibhav-laptop.md` (full report: table, estimate labelled as estimate, spread<5%, clock/temp log summary, commands run, problems, Not tested section)

No existing files were edited; `experiment/PREREGISTRATION*.md`, `burgers/`, `agent/`, `.github/` were untouched. To complete the measurement, close the GPU-using programs and re-run the script — it will proceed only when the guard passes.

```
