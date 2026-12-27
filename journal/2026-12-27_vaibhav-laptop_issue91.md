# 2026-12-27 vaibhav-laptop - issue #91: Clean quantum_fm timing with a guard that tolerates Windows display processes

- worker: vaibhav-laptop (Windows, GPU: NVIDIA GeForce RTX 5050 Laptop GPU)
- base: main @ 17ae503
- models tried: nvidia/nvidia/nemotron-3.5-super-vl-120b-a12b
- finished with: nvidia/nvidia/nemotron-3.5-super-vl-120b-a12b
- wall time: 11.7 min
- python: 3.12.10

## Agent output (tail)

```
0 steps, fresh subprocess per run, checkpoint `base_w44_m12_b3_s1200_seed0.pt`, nvidia-smi before/after logging, and result fields; only the guard is replaced.
- `tests/test_benchmark_guard2.py` — 6 guard unit tests with faked nvidia-smi output.
- `results/exp/quantum_fm_clean2_vaibhav-laptop.json` — experiment record (git SHA, config, seed, GPU/torch/CUDA/python versions, wall time, guard thresholds/readings/processes per run).
- `results/REPORT_quantum_fm_clean2_vaibhav-laptop.md` — full report.

**Guard behavior (new, vs old clean script):**
- Refuse if any of 5 utilization readings (1 s apart) > 5%.
- Refuse if used GPU memory > 1024 MiB.
- Refuse if any process is type C/C+G other than this run's own PID; type-G display processes allowed and recorded.

**Result: all 6 runs refused.** On this WDDM Windows machine, `nvidia-smi` reports all 14–18 display/system processes (explorer.exe, msedgewebview2.exe, WidgetBoard.exe, ShellExperienceHost.exe, etc.) as type **C+G**, so the compute-process check refuses every run before measurement. Memory (600–877 MiB) never exceeded 1024 MiB; utilization exceeded 5% in isolated single readings (6%). No timings were obtained — per TASK.md rule 4, this refusal is the recorded result, no retries. GPU was idle (40–42 °C, clocks mostly 180–277 MHz, one 1830 MHz boost snapshot).

**Tests:** `python -m unittest discover tests` → 183 tests, OK (skipped=2), including the 6 new guard tests. No claims made about the hypothesis; measurement only.

```
