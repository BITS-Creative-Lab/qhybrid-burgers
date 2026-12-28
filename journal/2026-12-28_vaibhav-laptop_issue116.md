# 2026-12-28 vaibhav-laptop - issue #116: Run the noise evaluation matrix on fresh checkpoints (vaibhav-laptop)

- worker: vaibhav-laptop (Windows, GPU: NVIDIA GeForce RTX 5050 Laptop GPU)
- base: main @ d100125
- models tried: nvidia/nvidia/nemotron-3.5-super-vl-120b-a12b
- finished with: nvidia/nvidia/nemotron-3.5-super-vl-120b-a12b
- wall time: 53.6 min
- python: 3.12.10

## Agent output (tail)

```
mparison:** New vs `results/exp/real/` shock_relative_l2 — **all diffs effectively zero**, confirming the regenerated checkpoints match the originals.

**Step 5 — Noise harness:** `python -m experiment.noise_eval --checkpoint-dir results/exp/real_ckpt_vaibhav-laptop/checkpoints --out-dir results/noise/vaibhav-laptop` (all defaults). First seed 0 confirmed (13 records), then full matrix. **260 JSON records written** (2 adapters × 10 seeds × 13 conditions), finished in 7.0s, base unchanged = True.

**Step 6 — Summary script:** New file `experiment/noise_summary_vaibhav.py` prints mean/sample-std of shock_relative_l2 per (adapter, noise type, strength) with n=10 and baseline mean. Full table in the report (e.g. depolarizing 0.05 raises quantum_fm mean to 0.828 vs baseline 0.501; readout has minimal effect).

**Step 7 — Tests again:** **195 tests, OK (skipped=2, 0 failures).**

**Report:** `results/REPORT_noise_run_vaibhav-laptop.md` written with commands, test counts, checkpoint comparison table, full summary table, record count (260), problems, and a Not-tested section. States plainly that noise results are exploratory and outside the preregistered decision rule.

**Committed:** noise records under `results/noise/vaibhav-laptop/`, the re-run metric JSONs, and the report. `.pt` checkpoints not committed (gitignored). No existing files, `agent/`, `.github/`, `burgers/`, or PREREGISTRATION files were edited; no secrets written. All paths relative, work stayed in the repo folder.

```
