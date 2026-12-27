# 2026-12-27 adhyayan-laptop - issue #105: Error-budget and hardware-spec draft from existing results (adhyayan-laptop)

- worker: adhyayan-laptop (Windows, GPU: none)
- base: main @ d3ea1b3
- models tried: nvidia/nvidia/nemotron-3.5-super-vl-120b-a12b
- finished with: nvidia/nvidia/nemotron-3.5-super-vl-120b-a12b
- wall time: 31.6 min
- python: 3.12.10

## Agent output (tail)

```
e GPU** — copied from the JSON `method` fields (fresh subprocess, batch 16/width 44/2 layers/budget 5000, state bytes, `max_memory_allocated/reserved` post-warmup, 25% safety budget, step time = forward+loss+backward+Adam, warmup 3/timed 15, device cuda).
- **Noise parameters** — shots {64, 256, 1024, 4096}, depolarizing p {0, 1e-3, 1e-2, 5e-2}, readout p {0, 1e-3, 1e-2, 5e-2}; **none measured** (noise eval is future work, no trained weights persisted by `real_run.py`).
- **Missing/unknown numbers** — 16/18-qubit timings, 50%-VRAM gate for 18, all noise-condition results, feature-map config on RTX 4060, per-condition noise runtime, addendum's named base checkpoint vs. what was loaded.
- **Open questions** — 500-step run time, LR-sweep time, total noise GPU-time envelope, safety-budget sufficiency (listed, not computed, per the no-arithmetic rule).

**Step 5 — PR #101 / Task #100:** Not reviewed (not permitted). No Task #100 hardware-report file exists for this laptop, so **no fields from it were used**; the report documents which fields would be compared (GPU, total VRAM, driver, torch, CUDA, Python) if it becomes available.

**Report:** `results/REPORT_hardware_spec_draft_adhyahan-laptop.md` written with commands, files read, problems, and a Not tested section.

No existing files, `PREREGISTRATION*.md`, `burgers/`, `agent/`, or `.github/` were edited; no secrets or environment variables were written; no training/GPU use/hypothesis claims were made (this laptop has no GPU).

```
