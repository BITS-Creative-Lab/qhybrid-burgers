# 2026-12-27 adhyayan-laptop - issue #100: Smoke test: hardware specs (adhyayan-laptop)

- worker: adhyayan-laptop (Windows, GPU: none)
- base: main @ 0296087
- models tried: nvidia/nvidia/nemotron-3.5-super-vl-120b-a12b
- finished with: nvidia/nvidia/nemotron-3.5-super-vl-120b-a12b
- wall time: 7.2 min
- python: 3.12.10

## Agent output (tail)

```
w file only, per the task rules).
← Write results/REPORT_smoke_specs_adhyayan-laptop.md
Created file successfully: results/REPORT_smoke_specs_adhyayan-laptop.md
> build · nvidia/nemotron-3.5-super-vl-120b-a12b
Done. All six task steps are complete and the report has been written as a new file only (`results/REPORT_smoke_specs_adhyayan-laptop.md`); no existing files were edited.

Summary of results:

1. `git pull origin main` — already up to date (SHA `7034d13d...`, branch `task/100-adhyayan-laptop`).
2. `python -m unittest discover tests` — **Ran 186, Failed 1, Skipped 2, Errors 0** in 207.834s. The single failure (`test_push_to_limit_ends_on_a_real_guard`) is environment-related: the harness hit the time budget before the memory-budget guard on this slow/memory-constrained laptop, not a code regression.
3. `nvidia-smi` — not recognized; no NVIDIA GPU on this machine.
4. Python 3.12.10, torch 2.16.0+cpu, `torch.cuda.is_available()` = False.
5. Specs: Windows 11 10.0.26300 (SP0) AMD64; 12th Gen Intel Core i5-1235U (10 physical / 12 logical cores); 7.692 GB RAM total, only ~0.028 GB free at measurement time; 356.672 GB free of 475.772 GB on the repo drive (C:).
6. CPU matmul benchmark (10 × 2000×2000): **0.987 seconds**.

Problems noted in the report: no GPU, very low free RAM, and the one test failure above. Nothing under `agent/`, `burgers/`, `experiment/PREREGISTRATION.md`, or existing tests was touched, and no training or GPU compute was performed, per the task rules.

```
