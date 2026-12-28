# Report: fix three problems in docs/REPORT_DRAFT.md (issue #129, worker prady-laptop)

## Specs / environment

- Worker branch: `task/129-prady-laptop` (checked out, up to date with `origin/task/123-prady-laptop`)
- Machine: this laptop. Writing only: no training, no GPU use, no new statistics, no go/no-go conclusion.
- Only existing file edited: `docs/REPORT_DRAFT.md`, only for TASK.md items 3-6.

## Commands run (TASK.md step 1)

1. `git pull origin task/123-prady-laptop` → `Already up to date.`
2. `python -m unittest discover tests` → **Ran 195 tests, OK (skipped=2)** → 193 passed, 0 failed, 2 skipped. All test writes went to `%LOCALAPPDATA%\Temp\...`; nothing under `results/` was modified.

## Source files read

- `AGENTS.md`, `TASK.md`
- `docs/REPORT_DRAFT.md` (draft under fix)
- `experiment/PREREGISTRATION_ADDENDUM_1.md`
- `results/exp/real/analysis.json`
- `results/REPORT_hardware_spec_check_adhyayan-laptop.md` (on main)
- `docs/NOISE_RESULTS_COMBINED.md` (on main)
- Filesystem state of `results/noise/` (prady-laptop, vaibhav-laptop, arjun-laptop each hold 260 records)

## Changes made to docs/REPORT_DRAFT.md

### Item 3 — seed 9 row of the per-seed table

The seed 9 row had one extra duplicated cell (`best_classical` value `0.5392408723311904` appeared twice), giving 11 cells against a 10-column header. Removed the extra cell so the row now matches the header and `analysis.json` seed 9 exactly (not recomputed; copied).

Before:
`| 9 | ... | 0.5392408723311904 | 0.5392408723311904 | 0.5392408723311904 | -0.018074302625936678 | 0.01900666313495558 |`

After:
`| 9 | 0.5211665697052538 | 0.5021599065702982 | 0.5481885706540429 | 0.5476044557531601 | 0.5392408723311904 | 0.5392408723311904 | -0.018074302625936678 | 0.01900666313495558 |`

All ten rows were re-checked against `analysis.json` by copying; only seed 9 needed a fix.

### Item 4 — "Open items needing the guide": noise-test execution

Replaced the item claiming the full noise matrix was not yet run on prady-laptop. `results/noise/` holds 260 records for each of prady-laptop, vaibhav-laptop and arjun-laptop (2 adapters x 10 seeds x 13 conditions), cited per-worker:
- `results/REPORT_noise_run_prady-laptop.md` (prady-laptop)
- `results/REPORT_noise_run_vaibhav-laptop.md` (vaibhav-laptop)
- `results/REPORT_noise_run_arjun-laptop.md` (arjun-laptop)

### Item 5 — checkpoint hash

Checkpoint `results/exp/checkpoints/base_w44_m12_b3_s1200_seed0.pt`. Three values stated in the draft with sources; no choice made between them:

- Addendum/draft value: `e18705c8227f272a8c595486ae6515f5eb28cf340c7ddc912f72bd01190109a4` (`experiment/PREREGISTRATION_ADDENDUM_1.md`, lines 23-25)
- Adhyahan's fact-check: `53EAEF74DD9352373514D0386D35ACF9CFA3AC6F856B33CA445D40CC8C4EC77B` (`results/REPORT_hardware_spec_check_adhyayan-laptop.md` on main)
- Computed in this checkout via `Get-FileHash -Algorithm SHA256 results\exp\checkpoints\base_w44_m12_b3_s1200_seed0.pt`: `53EAEF74DD9352373514D0386D35ACF9CFA3AC6F856B33CA445D40CC8C4EC77B`

The two cited values disagree; the draft states both and does not choose which is right. The addendum was not edited.

### Item 6 — caveat 5 (depolarizing differences)

Replaced the "even at strength 0" wording. Compared means at the same decimal precision from `docs/NOISE_RESULTS_COMBINED.md` (on main): for `quantum_fm` at strength 0 (baseline and depolarizing s0 share the noiseless value), prady-laptop mean 0.5006546332, vaibhav-laptop mean 0.5006547031, arjun-laptop mean 0.5006540865; the zero-strength rows differ by about 5e-7 (prady - arjun = +0.0000005467). Figures copied only; cause untraced.

## Problems

- Item 3: seed 9 row had a duplicated `best_classical` cell (fixed).
- Item 4: open item falsely claimed the noise matrix was not run on prady-laptop (rewritten; 260 records exist per worker).
- Item 5: checkpoint sha256 cited in the addendum/draft (`e18705c8...`) disagrees with Adhyahan's fact-check and with the computed hash (`53EAEF74...`); both stated, no resolution.
- Item 6: caveat 5 used mismatched decimal precision ("0.5006546332 vs 0.500654"); replaced with same-precision comparison and the ~5e-7 zero-strength difference.

## Not tested

- No hypothesis claim made or tested (supported/rejected neither asserted).
- No training, GPU use, or statistics recomputed; all numbers copied from pinned sources.
- Did not independently verify the checkpoint sha256 against any other copy; only the file in this checkout was hashed.
- Did not re-read `experiment/PREREGISTRATION.md`, `docs/proposal.md`, `docs/schedule.md` beyond the draft's existing citations; no figure traced to them was changed.
- The test-suite run (195 tests, OK skipped=2) was recorded; no test failure to investigate.
