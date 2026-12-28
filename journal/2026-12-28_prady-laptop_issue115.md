# 2026-12-28 prady-laptop - issue #115: Run the noise evaluation matrix on fresh checkpoints (prady-laptop)

- worker: prady-laptop (Windows, GPU: NVIDIA GeForce RTX 4060 Laptop GPU)
- base: main @ 023d226
- models tried: nvidia/nvidia/nemotron-3.5-super-vl-120b-a12b, nvidia/nvidia/nemotron-3.5-super-vl-120b-a12b
- finished with: nvidia/nvidia/nemotron-3.5-super-vl-120b-a12b
- wall time: 158.1 min
- python: 3.12.12

## Agent output (tail)

```
 results/exp/real_ckpt_prady-laptop | Measure-Object | Select-Object Count; echo "noise_summary.py:"; git cat-file -e HEAD:experiment/noise_summary.py 2>&1 && echo committed || echo missing
=== report exists ===
True
=== final git status ===
?? results/REPORT_noise_run_prady-laptop.md
=== committed deliverable counts ===
noise json:

Count
-----
  260
real_ckpt json:
   30
noise_summary.py:
committed

Task complete. All steps done:

1. **Tests run 1:** 195 tests, OK (skipped=2)
2. **Read** NOISE_TEST_PLAN.md, noise_eval.py, real_run.py
3. **Regenerated checkpoints:** 20 `real_<adapter>_seed<seed>.pt` files under `results/exp/real_ckpt_prady-laptop/checkpoints/` (budget=300, steps=500, seeds 0-9, both adapters). Resumed after a shell timeout; base checksum unchanged.
4. **Checkpoint comparison:** seeds 0-4 bit-identical; seeds 5-9 differ by ~1e-7–2e-6 (GPU nondeterminism per addendum).
5. **Noise harness:** smoke test (seed 0) then full matrix — **260 records** written under `results/noise/prady-laptop/`, base unchanged, existing records skipped.
6. **New file** `experiment/noise_summary.py` — ran, full table in report.
7. **Tests run 2:** 195 tests, OK (skipped=2)

Deliverables committed in HEAD (260 noise JSONs, 30 real_ckpt JSONs, noise_summary.py); `.pt` files gitignored and not committed. Report written at `results/REPORT_noise_run_prady-laptop.md`.

Noise results are **exploratory and outside the preregistered decision rule** — no hypothesis claims made.

```
