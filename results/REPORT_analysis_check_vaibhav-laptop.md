# Report: task #56 — analysis_check_vaibhav-laptop

## Commands run

```
git pull origin main
git rev-parse HEAD
python -m unittest discover tests
python -m experiment.analyze --in-dir results/exp/real --seeds 0 1 2 3 4 5 6 7 8 9 --out results/exp/analysis_check_vaibhav-laptop/analysis.json
```

Note: `git pull main` was rejected by git (no remote named `main`); the equivalent `git pull origin main` was run instead and fast-forwarded the branch.

## Git SHA

8460ad77c02118454bdbdc5e08457795d6cd2fe2

## Result files found

60 real_*.json files in results/exp/real/ (6 per seed × 10 seeds: fourier_fm, lora_fm, mlp_fm, no_adapter, quantum_ablated_fm, quantum_fm for seeds 0-9). None missing.

## Tests

`python -m unittest discover tests`: Ran 112 tests, OK (skipped=2). All pass.

## analyze.py run

Command: `python -m experiment.analyze --in-dir results/exp/real --seeds 0 1 2 3 4 5 6 7 8 9 --out results/exp/analysis_check_vaibhav-laptop/analysis.json`
Exit code: 0 (no error).
Output written to: results/exp/analysis_check_vaibhav-laptop/analysis.json

## Full table printed by analyze.py

```
Paired-bootstrap analysis of real adapter runs (preregistered decision rule)
  in-dir: C:\Users\vaibh\council-work\issue-56-vaibhav-laptop\results\exp\real
  seeds:  [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
  n_seeds: 10 (minimum 10)
  exploratory: False

  seed  quantum_fm  best_classical  D_classical   D_ablated     D_classical_sens
    0     0.4917         0.5328      -0.0411    -0.0088     -0.0411
    1     0.4985         0.5318      -0.0333     0.0007     -0.0333
    2     0.5015         0.5435      -0.0419    -0.0009     -0.0419
    3     0.4997         0.5442      -0.0445    -0.0104     -0.0445
    4     0.4980         0.5323      -0.0344    -0.0264     -0.0344
    5     0.5049         0.5366      -0.0316    -0.0183     -0.0316
    6     0.4927         0.5363      -0.0436    -0.0294     -0.0436
    7     0.5029         0.5404      -0.0375    -0.0040     -0.0375
    8     0.4955         0.5339      -0.0384    -0.0114     -0.0384
    9     0.5212         0.5392      -0.0181     0.0190     -0.0181

  D_classical: mean -0.0364, 95% CI [-0.0405, -0.0315] ci_below_zero=True
  D_ablated: mean -0.0090, 95% CI [-0.0172, -0.0007] ci_below_zero=True
  D_classical_sensitivity: mean -0.0364, 95% CI [-0.0405, -0.0315] ci_below_zero=True

  DECISION: success -- both 95% CIs (D_classical and D_ablated) lie strictly below zero.
wrote C:\Users\vaibh\council-work\issue-56-vaibhav-laptop\results\exp\analysis_check_vaibhav-laptop\analysis.json
```

## Mean and 95% CI for each of the three quantities

- D_classical: mean -0.0364, 95% CI [-0.0405, -0.0315], ci_below_zero=True
- D_ablated: mean -0.0090, 95% CI [-0.0172, -0.0007], ci_below_zero=True
- D_classical_sensitivity: mean -0.0364, 95% CI [-0.0405, -0.0315], ci_below_zero=True

## Decision line exactly as printed by the script

DECISION: success -- both 95% CIs (D_classical and D_ablated) lie strictly below zero.

## Comparison with results/exp/real/analysis.json (issue #54)

results/exp/real/analysis.json does not exist on this checkout yet, so no comparison with issue #54's output is possible.

## Files created

- results/exp/analysis_check_vaibhav-laptop/analysis.json (written by the analyze command)
- results/REPORT_analysis_check_vaibhav-laptop.md (this report)

No other files were created or modified. No existing files, experiment code, PREREGISTRATION*.md, burgers/, agent/, or .github/ were touched. No result file in results/exp/real/ was deleted or modified. --allow-partial was not used. Nothing from results/exp/repro_seed0_vaibhav-laptop/ was included.
