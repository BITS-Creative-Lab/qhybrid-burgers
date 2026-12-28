# Report: Task #131 — Correct docs/HARDWARE_SPEC_DRAFT.md using the fact-check (arjun-laptop)

## Specs / environment

- Worker: `arjun-laptop`
- Branch: `task/131-arjun-laptop` (starting commit `a513da9`)
- Task: correct the errors in `docs/HARDWARE_SPEC_DRAFT.md` listed in `results/REPORT_hardware_spec_check_adhyayan-laptop.md`
- CPU/reading/writing only: no GPU, no training, no hypothesis claim. Only `docs/HARDWARE_SPEC_DRAFT.md` was edited plus this report; no existing test, `experiment/PREREGISTRATION*.md`, `burgers/`, `agent/` or `.github/` file was touched.

## Commands run

1. `git status --short --branch`, `git log --oneline -5`
2. Read `TASK.md`, `AGENTS.md`, `results/REPORT_hardware_spec_check_adhyayan-laptop.md`, `docs/HARDWARE_SPEC_DRAFT.md`, `docs/NOISE_TEST_PLAN.md`, `docs/NOISE_RESULTS_COMBINED.md`, and the cited noise/checkpoint reports.
3. Read-only checks:
   - Python read of the four sweep/resource JSONs and comparison of all 11 hardware-table rows against the source values — 11 rows checked, 0 mismatches.
   - `git ls-files results/noise | Measure-Object` → 781 tracked records; PowerShell grouping by directory → 260 each in `arjun-laptop`, `prady-laptop`, `vaibhav-laptop`, 1 in `smoke/record`.
   - Python inspection of noise JSON record counts by adapter / noise type / seed (260 per worker, 13 conditions per seed per adapter; 1 smoke record with `smoke: true`, `checkpoint_trained: false`).
   - `Get-FileHash results/exp/checkpoints/base_w44_m12_b3_s1200_seed0.pt -Algorithm SHA256` → `53EAEF74DD9352373514D0386D35ACF9CFA3AC6F856B33CA445D40CC8C4EC77B`; s400 checkpoint → `E045EF443795D27BABD8405E3B10EB2B4C1BD033283CD8D81C76F6400E60ABD3`.
   - Read-only `torch.load` of `base_w44_m12_b3_s1200_seed0.pt` → 145,465 parameters.
4. Edited `docs/HARDWARE_SPEC_DRAFT.md`.
5. `python -m unittest discover tests` → **Ran 195 tests in 69.193s — OK (skipped=2)**, 0 failures, 0 errors.
6. `git diff --check`, `git diff --stat` → clean whitespace, 1 file changed (before adding this report).

## Results — fact-check items addressed

| Fact-check item | Status in this checkout | Action |
|---|---|---|
| 1. Hardware table step time wrong in all 11 rows (`16` instead of `step_time_median_ms`) | Not present: the draft on this branch already had the real `step_time_median_ms` values in every row | Re-verified all 11 rows against the source JSONs (0 mismatches); left unchanged |
| 2. Hardware table VRAM columns shifted and 12 values vs 11 header columns | Not present: the draft on this branch already had `peak_allocated_mib`, `peak_reserved_mib`, and `total_vram_mib` in the correct columns, 11 values per row | Re-verified all 11 rows against the source JSONs (0 mismatches); left unchanged |
| 3. False claim that `results/noise/` does not exist and no noise records exist; "none measured" | Present | Rewrote section 3 (heading and body) and the noise bullet in section 4 to report the tracked `results/noise/` tree with 781 JSON records (260 each for `prady-laptop`, `vaibhav-laptop`, `arjun-laptop`; 1 CPU smoke record), citing the per-worker reports and `docs/NOISE_RESULTS_COMBINED.md`; kept the exploratory / outside-decision-rule framing |
| 4. Checkpoint sha256 mismatch (`e18705c8...` vs actual `53EAEF74...`) | Present | Corrected the `base_w44_m12_b3_s1200_seed0.pt` sha256 to `53eaef74dd9352373514d0386d35acf9cfa3ac6f856b33ca445d40cc8c4ec77b` (verified by `Get-FileHash`); parameter count 145,465 confirmed |
| 5. Stale wording that `experiment/noise_channels.py` / `experiment/noise_eval.py` are future work | Present | Replaced with current status: `noise_channels.py` fixed in Task #86, `noise_eval.py` implemented (with report references) |
| Related stale sentence: `experiment/real_run.py` does not persist trained weights | Present in the same paragraph, and outdated after Task #102 | Updated to note `_save_checkpoint` persists trained adapter weights (`REPORT_checkpoints_prady-laptop.md`), `.pt` files are gitignored, and worker noise runs used fresh checkpoints under `results/exp/real_ckpt_<worker>/checkpoints/` |

Also added the newly cited noise/checkpoint reports and the `results/noise/` record set to the "Source files read" list.

## Problems

- The fact-check report's items 1-2 (hardware table columns/step time) did not reproduce on this checkout: the table already matched the source JSONs. I did not alter correct values. Recorded here for the owner.
- `docs/HARDWARE_SPEC_DRAFT.md` line 3 still refers to "TASK.md step 8" from the original drafting task; left as-is because this task only asked for the listed corrections.

## Not tested

- No GPU work, no training, no new noise evaluation, no experiment code run.
- Noise JSON record metric values (`shock_relative_l2` etc.) were not re-verified; only file existence, counts, types/strengths/seeds structure, and selected metadata fields were checked. Noise results remain exploratory and outside the preregistered decision rule.
- Did not re-check figures in drafts/reports outside the errors listed by the fact-check.
