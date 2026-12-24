# Report: task #40 — experiment/analyze.py (paired bootstrap, part 2 of 2)

Worker: vaibhav-laptop
Branch: task/40-vaibhav-laptop
Date: 2026-12-24

## Specs implemented

Created exactly three new files, no existing files edited:

- `experiment/analyze.py` — paired-bootstrap analysis script implementing the decision rule from `experiment/PREREGISTRATION.md` and `experiment/PREREGISTRATION_ADDENDUM_1.md`:
  - CLI: `--in-dir` (default `results/exp/real`), `--seeds` (ints, default `0..9`), `--out` (default `results/exp/real/analysis.json`), `--allow-partial`.
  - Reads `real_<adapter>_seed<seed>.json` for adapters `quantum_fm`, `quantum_ablated_fm`, `mlp_fm`, `fourier_fm`, `lora_fm`; fails with a clear message listing any missing file.
  - Reads the test shock-region relative L2 from `metrics.shock_relative_l2` (the field `experiment.headroom` writes via `experiment.metrics.all_errors`); top-level `shock_relative_l2` accepted as fallback. Non-finite or missing values fail with a clear message.
  - Per seed: `D_classical = quantum_fm - min(lora_fm, fourier_fm, mlp_fm)`, `D_ablated = quantum_fm - quantum_ablated_fm`, and sensitivity `D_classical = quantum_fm - min(fourier_fm, mlp_fm)`.
  - Paired bootstrap over seeds: 10,000 resamples, `numpy.random.default_rng(2026)`, 95% percentile CI (2.5th/97.5th percentiles); same resampled indices for all differences so bootstrap stays paired.
  - Decision: success iff the CI for `D_classical` AND the CI for `D_ablated` both lie strictly below zero; otherwise negative result. Sensitivity CI reported only, never changes the decision.
  - Refuses to run with fewer than 10 seeds unless `--allow-partial`; with `--allow-partial` the output is labelled `EXPLORATORY` and no success/negative decision is printed.
  - Prints a short table and writes JSON with per-seed values, means, CIs, per-seed hardware fields, git SHA, bootstrap config, and the decision.
  - CPU-only: imports only numpy + stdlib; never trains, never touches the GPU.
- `tests/test_analyze.py` — 8 CPU-only tests, each under 5 s: clear success (negative differences), clear positive (negative result), mixed signs (negative result via AND rule), determinism on repeat, <10-seed refusal, `--allow-partial` EXPLORATORY labelling with no decision printed, missing-file error with clear message.
- `results/REPORT_analyze_vaibhav-laptop.md` — this file.

## Commands run

```
python -m unittest tests.test_analyze -v        # Ran 8 tests, OK
python -m unittest discover tests               # Ran 101 tests in 62.046s, OK (skipped=2)
```

Manual smoke runs of `python -m experiment.analyze --in-dir <tmp> --seeds ... --out <tmp>/analysis.json` confirmed success / negative / exploratory output paths and table printing. No training was run; `experiment/real_run.py` was not created (that is task #39).

## Results

- `tests/test_analyze.py`: 8 passed, 0 failed.
- Full suite `python -m unittest discover tests`: **101 tests ran, 0 failed, 2 skipped** (skips are pre-existing environment guards in other test files).
- No hypothesis claim is made; the bootstrap is seeded (`default_rng(2026)`) and deterministic — repeat runs produce byte-identical `analysis.json` (verified by the determinism test).
- Exit codes: 0 on success/exploratory runs; non-zero on refusal (<10 seeds without `--allow-partial`) and missing-file errors, with the error message printed to stderr.

## What was NOT tested

- The actual real run (`experiment/real_run.py`) does not exist yet (task #39), so no real `real_<adapter>_seed<seed>.json` files exist; analyze.py was validated only on synthetic known-answer JSONs.
- GPU behavior: analyze.py is CPU-only and never imports torch; GPU runs of real_run.py are out of scope for this task.
- Statistics come only from the pinned bootstrap in analyze.py (numpy percentile CI); no hand-computed statistics are claimed.

## Files changed

- experiment/analyze.py (new)
- tests/test_analyze.py (new)
- results/REPORT_analyze_vaibhav-laptop.md (new)
