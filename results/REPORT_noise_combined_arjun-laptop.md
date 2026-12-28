# Report: Task #122 — combined cross-GPU noise results table (arjun-laptop)

- **Worker:** arjun-laptop
- **Branch:** `task/122-arjun-laptop`
- **Task:** #122
- **CPU only:** no GPU use, no training, no new noise evaluation, no new statistics beyond the required plain subtraction.

All noise results referenced here are exploratory and outside the preregistered
decision rule. No claim is made for or against any hypothesis.

## Commands run

1. `git pull origin main` — already up to date.
2. `python -m unittest discover tests` — run 1 (after pull): **Ran 195 tests in 67.759s — OK (skipped=2)**, 0 failures, 0 errors.
3. `python -m experiment.noise_summary --out-dir results/noise/prady-laptop`
4. `python -m experiment.noise_summary --out-dir results/noise/vaibhav-laptop`
5. `python -m experiment.noise_summary --out-dir results/noise/arjun-laptop`
6. PowerShell/Python inspection of the JSON records under `results/noise/`:
   - confirmed 260 records in each worker folder (2 adapters x 10 seeds x 13 conditions),
   - confirmed the same `noise_seed` per condition/record filename across all three workers,
   - confirmed `config.adapters` metadata in all records (found the seed-0 vaibhav-laptop difference noted below).
7. Verified the generated table rows against the `experiment/noise_summary.py` output (26 rows, 0 mismatches).
8. Created `docs/NOISE_RESULTS_COMBINED.md` (new file only).
9. `python -m unittest discover tests` — run 2 (after adding the new doc): **Ran 195 tests in 66.759s — OK (skipped=2)**, 0 failures, 0 errors, exit code 0.

## Files read

- `AGENTS.md`
- `TASK.md`
- `docs/NOISE_TEST_PLAN.md`
- `experiment/PREREGISTRATION_ADDENDUM_1.md`
- `results/REPORT_noise_run_prady-laptop.md`
- `results/REPORT_noise_run_vaibhav-laptop.md`
- `results/REPORT_noise_run_arjun-laptop.md`
- `experiment/noise_summary.py`
- `experiment/noise_summary_arjun.py`
- `experiment/noise_summary_vaibhav.py`
- Noise records under `results/noise/prady-laptop/`, `results/noise/vaibhav-laptop/`, and `results/noise/arjun-laptop/` (including the `noise_quantum_fm_seed0_depolarizing_s0.01.json` and baseline records sampled for field checks).
- Checked checkpoint metric JSON counts under `results/exp/real_ckpt_prady-laptop/`, `results/exp/real_ckpt_vaibhav-laptop/`, and `results/exp/real_ckpt_arjun-laptop/` (30 each).

## Test counts

| Run | Tests | Result |
|---|---:|---|
| 1 (after `git pull`, before writing) | 195 | OK (skipped=2, 0 failures, 0 errors), 67.759s |
| 2 (after adding `docs/NOISE_RESULTS_COMBINED.md`) | 195 | OK (skipped=2, 0 failures, 0 errors), 66.759s |

## Results

- Wrote `docs/NOISE_RESULTS_COMBINED.md` with one table of 26 rows covering both
  adapters (`quantum_fm`, `quantum_ablated_fm`), all noise types (`baseline`,
  `depolarizing`, `readout`, `shots`) and all strengths, with:
  - mean `shock_relative_l2` per worker (10-decimal values from the pinned
    `experiment/noise_summary.py` run on each worker's JSON records; these match
    the per-worker reports at their printed precision),
  - pairwise worker-to-worker differences as plain subtraction
    (`prady - vaibhav`, `prady - arjun`, `vaibhav - arjun`),
  - source JSON file pattern for every row.
- Shots/readout (and baseline/zero-strength) differences are about 1e-5 or
  smaller: baseline/readout absolute differences range from 0.0000000689 to
  0.0000068909, shots absolute differences range from 0.0000000682 to
  0.0000347211 (largest: `quantum_ablated_fm`, shots 256, prady - arjun).
- Nonzero depolarizing differences range from 0.0007675303 to 0.0103945565 in
  magnitude (largest: `quantum_fm`, depolarizing 0.05, vaibhav - arjun).
- All three workers' records use the same harness `noise_seed` per condition
  (e.g. `noise_quantum_fm_seed0_depolarizing_s0.01.json` has `noise_seed =
  960303655` in all three); the depolarizing differences occur despite that.
  The cause is not explained in the document and is listed under Open
  questions.
- Missing/inconsistent figures listed in the document:
  - `baseline` rows are present in prady-laptop's summary table but omitted
    from the summary tables in `REPORT_noise_run_vaibhav-laptop.md` and
    `REPORT_noise_run_arjun-laptop.md` (their scripts skip `baseline` rows);
    all workers have the baseline JSON records and `baseline_mean` column.
  - prady-laptop reports 10 decimal places; vaibhav-laptop and arjun-laptop
    report 6 decimal places.
  - No condition, adapter, seed, or n is missing in the JSON records.
  - Non-figure metadata inconsistency: the 13 seed-0 `quantum_fm` JSON records
    in `results/noise/vaibhav-laptop/` have `config.adapters =
    ["quantum_fm"]`, while all other records have both adapters.

## Problems

- No step failed or was rejected.
- The per-worker reports use different printed precision and two omit the
  baseline row from their displayed summary table; documented rather than
  edited (new-files-only rule).
- No GPU was used and no existing file, test, `PREREGISTRATION*.md`, `burgers/`,
  `experiment/`, `agent/`, or `.github/` file was edited.

## Not tested

- No new noise evaluation, training, or GPU run.
- No density-matrix depolarizing, combined noise types, other adapters, other
  strengths, other seeds, or noise-aware training were tested.
- No hypothesis test, decision rule, confidence interval, p-value, ratio,
  percentage difference, or seed-variance comparison was computed; anything
  beyond the required plain subtraction is listed under Open questions in
  `docs/NOISE_RESULTS_COMBINED.md`.
- No causal explanation was tested for the depolarizing differences despite
  the shared harness `noise_seed`.
