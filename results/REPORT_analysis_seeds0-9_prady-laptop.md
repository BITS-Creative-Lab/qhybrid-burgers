# Report: Task #54 analysis (paired bootstrap on seeds 0-9, prady-laptop)

## Commands run

1. `git pull origin main` — Already up to date.
2. `python -m unittest discover tests` — Ran 112 tests, OK (skipped=2).
3. `python -m experiment.analyze --in-dir results/exp/real --seeds 0 1 2 3 4 5 6 7 8 9 --out results/exp/real/analysis.json` — exited 0, wrote `results/exp/real/analysis.json`.

## git SHA

4739fc8f3961d9e9f63c79114580ff6793e7fd58

## Result files found

60 result files found in `results/exp/real/` (seeds 0-9, 6 entries per seed including no_adapter). None missing.

## Full table printed by analyze.py

```
Paired-bootstrap analysis of real adapter runs (preregistered decision rule)
  in-dir: C:\Users\prady\council-work\issue-54-prady-laptop\results\exp\real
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
wrote C:\Users\prady\council-work\issue-54-prady-laptop\results\exp\real\analysis.json
```

## Mean and 95% CI for each quantity

- D_classical: mean -0.0364, 95% CI [-0.0405, -0.0315], ci_below_zero=True
- D_ablated: mean -0.0090, 95% CI [-0.0172, -0.0007], ci_below_zero=True
- D_classical_sensitivity: mean -0.0364, 95% CI [-0.0405, -0.0315], ci_below_zero=True

## Decision line (exactly as printed)

DECISION: success -- both 95% CIs (D_classical and D_ablated) lie strictly below zero.

## base_unchanged check

No result file had `base_unchanged` false. All 60 files have `base_unchanged: True`.

## Not tested / not done

- Did not train anything, did not use the GPU.
- Did not change seeds, resamples, RNG seed, or CI level.
- Did not use `--allow-partial`.
- Did not tune anything.
- Did not edit any existing file, experiment code, PREREGISTRATION*.md, burgers/, agent/, or .github/.
- Only new files created: `results/exp/real/analysis.json` (written by the command) and this report.
