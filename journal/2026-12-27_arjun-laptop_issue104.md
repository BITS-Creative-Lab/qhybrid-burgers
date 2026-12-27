# 2026-12-27 arjun-laptop - issue #104: Build noise evaluation harness experiment/noise_eval.py (arjun-laptop)

- worker: arjun-laptop (Windows, GPU: NVIDIA GeForce RTX 5060 Laptop GPU)
- base: main @ bd430fe
- models tried: opencode/deepseek-v4.1-flash-free
- finished with: opencode/deepseek-v4.1-flash-free
- wall time: 9.5 min
- python: 3.12.10

## Agent output (tail)

```
/record/noise_quantum_fm_seed0_depolarizing_s0.05.json
 create mode 100644 tests/test_noise_eval.py
commit 89b68084db2e86b181696497b3d7d10098e044bf
Author: council-arjun-laptop <council-arjun-laptop@users.noreply.github.com>
Date:   Sun Dec 27 19:06:46 2026 +0400

    WIP task #104 [arjun-laptop]

 experiment/noise_eval.py | 729 +++++++++++++++++++++++++++++++++++++++++++++++
 1 file changed, 729 insertions(+)
 create mode 100644 experiment/noise_eval.py
> build · deepseek-v4.1-flash-free
Implemented Task #104 on branch `task/104-arjun-laptop`.

- Added `experiment/noise_eval.py`: evaluation-only noise harness wrapping `adapter.sim` externally, supporting shots/depolarizing/readout noise, checkpoint loading/validation, atomic non-overwriting records, shared noiseless baselines, and CLI resume behavior.
- Added `tests/test_noise_eval.py`: CPU tests with synthetic data covering zero-strength equivalence, missing checkpoints, non-overwrite behavior, invalid strengths, reproducibility, and base immutability.
- Ran one tiny CPU smoke condition (`depolarizing`, strength `0.05`) with a random untrained adapter; record at `results/noise/smoke/record/noise_quantum_fm_seed0_depolarizing_s0.05.json`.
- Test counts:
  - Before: **186 tests — OK (skipped=2)**
  - After: **191 tests — OK (skipped=2)**
- Full 240-condition matrix was not run. Missing trained checkpoints make the CLI stop with a clear error and exit code 2.
- Report written to `results/REPORT_noise_eval_arjun-laptop.md`.

```
