# 2026-12-27 prady-laptop - issue #94: Smoke test: environment report (prady-laptop)

- worker: prady-laptop (Windows, GPU: NVIDIA GeForce RTX 4060 Laptop GPU)
- base: main @ 1e025d4
- models tried: nvidia/nvidia/nemotron-3.5-super-vl-120b-a12b
- finished with: nvidia/nvidia/nemotron-3.5-super-vl-120b-a12b
- wall time: 3.7 min
- python: 3.12.12

## Agent output (tail)

```
e". Error: "String '/t' was not recognized as a valid DateTime."

← Write results/REPORT_smoke_env_prady-laptop.md
Wrote file successfully.

Now I'll write the report and the JSON record.
← Write results/exp/smoke_env_prady-laptop.json
Wrote file successfully.

Now the JSON record required by rule 5 (git SHA, config, seeds, torch/CUDA/python versions, hardware, wall time).
Both files written. Let me verify only new files were created (no existing files edited).
$ git status --short
?? results/REPORT_smoke_env_prady-laptop.md
?? results/exp/smoke_env_prady-laptop.json

Task complete. Summary:

- **Step 1:** `git pull origin main` — branch `task/94-prady-laptop` already up to date (SHA `1e025d4`).
- **Step 2:** `python -m unittest discover tests` — Ran **186**, Failed **0**, Skipped **2**, Errors **0** (wall time 70.928s).
- **Step 3:** `nvidia-smi` — `NVIDIA GeForce RTX 4060 Laptop GPU, 8188 MiB, 500 MiB`.
- **Step 4:** Python `3.12.12`, torch `2.6.0+cu124`, `torch.cuda.is_available()` = `True`.

Per rule 8, the report is at `results/REPORT_smoke_env_prady-laptop.md` with commands run, each output, problems (none), and a Not tested section. Per rule 5, a JSON record (git SHA, config, seeds, torch/CUDA/python versions, hardware, wall time) was added at `results/exp/smoke_env_prady-laptop.json` without overwriting any existing file.

Only two new files were created; no existing files were edited. Per the rules, I have not committed (no explicit request to do so).

```
