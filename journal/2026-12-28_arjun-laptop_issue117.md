# 2026-12-28 arjun-laptop - issue #117: Run the noise evaluation matrix on fresh checkpoints (arjun-laptop)

- worker: arjun-laptop (Windows, GPU: NVIDIA GeForce RTX 5060 Laptop GPU)
- base: main @ f0dc982
- models tried: opencode/deepseek-v4.1-flash-free
- finished with: opencode/deepseek-v4.1-flash-free
- wall time: 113.4 min
- python: 3.12.10

## Agent output (tail)

```
n-laptop]
4d47911 WIP task #117 [arjun-laptop]
> build · deepseek-v4.1-flash-free
$ git status --short; (Get-ChildItem results/exp/real_ckpt_arjun-laptop/checkpoints -Filter "*.pt" | Measure-Object).Count; (Get-ChildItem results/noise/arjun-laptop -Filter "*.json" | Measure-Object).Count; (Get-ChildItem results/exp/real_ckpt_arjun-laptop -Filter "*.json" | Measure-Object).Count; git ls-files results/exp/real_ckpt_arjun-laptop/checkpoints; git ls-files results/REPORT_noise_run_arjun-laptop.md experiment/noise_summary_arjun.py
20
260
30
experiment/noise_summary_arjun.py
results/REPORT_noise_run_arjun-laptop.md
> build · deepseek-v4.1-flash-free
Task #117 completed on branch `task/117-arjun-laptop`.

- **Tests before:** 195 ran, OK (skipped=2), 111.458s
- **Checkpoints:** 20 `.pt` files regenerated under `results/exp/real_ckpt_arjun-laptop/checkpoints/` (gitignored, not committed)
- **Noise records:** 260 JSON files written under `results/noise/arjun-laptop/` (20 baselines + 240 matrix records)
- **Re-run metric JSONs:** 30 committed under `results/exp/real_ckpt_arjun-laptop/`
- **Summary script:** `experiment/noise_summary_arjun.py`
- **Tests after:** 195 ran, OK (skipped=2), 85.885s
- **Report:** `results/REPORT_noise_run_arjun-laptop.md` with the full checkpoint comparison table, summary table, commands, and Not tested section

All noise results are exploratory and outside the preregistered decision rule. Working tree is clean and all required results are committed.

```
