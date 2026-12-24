# 2026-12-24 prady-laptop - issue #46: Real run: seeds 0-4 on prady-laptop

- worker: prady-laptop (Windows, GPU: NVIDIA GeForce RTX 4060 Laptop GPU)
- base: main @ bfff3fc
- models tried: nvidia/nvidia/nemotron-3.5-super-vl-120b-a12b
- finished with: nvidia/nvidia/nemotron-3.5-super-vl-120b-a12b
- wall time: 73.1 min
- python: 3.12.12

## Agent output (tail)

```
 shock=0.610327 unchanged=True

← Write results/REPORT_real_run_seeds0-4_prady-laptop.md
Wrote file successfully.

All data gathered. Now writing the report.
$ git status --short
?? results/REPORT_real_run_seeds0-4_prady-laptop.md
?? results/exp/cache/target_test_n32_b4.npz
?? results/exp/cache/target_train_n32_b8.npz
?? results/exp/cache/target_val_n32_b4.npz
?? results/exp/real/

Task complete. Summary:

- `git pull origin main`: already up to date on branch `task/46-prady-laptop`.
- `python -m unittest discover tests`: Ran 112 tests, OK (skipped=2). All pass.
- `python -m experiment.real_run --seeds 0 1 2 3 4 --budget 300 --steps 500 --out-dir results/exp/real`: finished `real-run driver finished in 3952.4s; base unchanged = True`.

Created only the intended new files:
- 30 JSON records under `results/exp/real/` (5 seeds × 6 adapters including `no_adapter`)
- `results/REPORT_real_run_seeds0-4_prady-laptop.md` with commands, wall time (3952.4 s), GPU (NVIDIA GeForce RTX 4060 Laptop GPU), git SHA (`bfff3fca...`), file count (30), chosen-LR table, test shock-region relative L2 table, and confirmation `base_unchanged` was true for every record.

No hypothesis claims or decision-rule statements included; no existing files, experiment code, PREREGISTRATION*.md, burgers/, agent/, or .github/ were edited. (Automatic data-split cache `.npz` files under `results/exp/cache/` are a side effect of the data loader, not authored result files.) No commit made, per instructions.

```
