# 2026-12-25 vaibhav-laptop - issue #56: Independent check: rerun seeds 0-9 analysis on vaibhav-laptop

- worker: vaibhav-laptop (Windows, GPU: NVIDIA GeForce RTX 5050 Laptop GPU)
- base: main @ 6cd690e
- models tried: nvidia/nvidia/nemotron-3.5-super-vl-120b-a12b
- finished with: nvidia/nvidia/nemotron-3.5-super-vl-120b-a12b
- wall time: 4.2 min
- python: 3.12.10

## Agent output (tail)

```
e2`.

2. **Confirmed 60 `real_*.json` files** in `results/exp/real/` (6 per seed × seeds 0-9: fourier_fm, lora_fm, mlp_fm, no_adapter, quantum_ablated_fm, quantum_fm). None missing.

3. **`python -m unittest discover tests`**: Ran 112 tests, **OK (skipped=2)** — all pass.

4. **Ran exactly** `python -m experiment.analyze --in-dir results/exp/real --seeds 0 1 2 3 4 5 6 7 8 9 --out results/exp/analysis_check_vaibhav-laptop/analysis.json` — exited 0 with no error and wrote the output file.

5. **Created only the two permitted new files:**
   - `results/exp/analysis_check_vaibhav-laptop/analysis.json` (written by the command)
   - `results/REPORT_analysis_check_vaibhav-laptop.md`

**Script output (decision line):** `DECISION: success -- both 95% CIs (D_classical and D_ablated) lie strictly below zero.`

- D_classical: mean -0.0364, 95% CI [-0.0405, -0.0315], ci_below_zero=True
- D_ablated: mean -0.0090, 95% CI [-0.0172, -0.0007], ci_below_zero=True
- D_classical_sensitivity: mean -0.0364, 95% CI [-0.0405, -0.0315], ci_below_zero=True

**Comparison note:** `results/exp/real/analysis.json` (from issue #54) does not exist yet, so no per-seed/means/CIs/decision comparison was possible — stated as such in the report.

No existing files, experiment code, PREREGISTRATION, burgers/, agent/, or .github/ were edited; `--allow-partial` was not used; nothing from `results/exp/repro_seed0_vaibhav-laptop/` was included. The full report is at `results/REPORT_analysis_check_vaibhav-laptop.md`.

```
