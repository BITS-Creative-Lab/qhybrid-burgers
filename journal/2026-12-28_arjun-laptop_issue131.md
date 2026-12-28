# 2026-12-28 arjun-laptop - issue #131: Correct docs/HARDWARE_SPEC_DRAFT.md using the fact-check (arjun-laptop)

- worker: arjun-laptop (Windows, GPU: NVIDIA GeForce RTX 5060 Laptop GPU)
- base: main @ 48a8cb5
- models tried: opencode/deepseek-v4.1-flash-free
- finished with: opencode/deepseek-v4.1-flash-free
- wall time: 3.2 min
- python: 3.12.10

## Agent output (tail)

```
reate mode 100644 results/REPORT_hardware_spec_correction_arjun-laptop.md
48a8cb5 Task #131: Report corrections to docs/HARDWARE_SPEC_DRAFT.md (arjun-laptop)
94126ad WIP task #131 [arjun-laptop]
a513da9 Merge pull request #128 from BITS-Creative-Lab/task/124-adhyayan-laptop
## task/131-arjun-laptop...origin/main [ahead 2]
> build · deepseek-v4.1-flash-free
Completed Task #131 on branch `task/131-arjun-laptop`.

Summary:
- Corrected `docs/HARDWARE_SPEC_DRAFT.md`:
  - Updated noise section to state that `results/noise/` exists and contains 781 tracked JSON records (260 each for `prady-laptop`, `vaibhav-laptop`, `arjun-laptop`, plus 1 smoke record).
  - Replaced stale “future work” wording for `experiment/noise_channels.py`, `experiment/noise_eval.py`, and `experiment/real_run.py` weight persistence.
  - Corrected the `base_w44_m12_b3_s1200_seed0.pt` SHA-256 to `53eaef74dd9352373514d0386d35acf9cfa3ac6f856b33ca445d40cc8c4ec77b`; confirmed 145,465 parameters.
  - Updated section 4 noise/runtime unknowns to reflect existing records.
  - Added newly cited noise/checkpoint reports and records to “Source files read”.
- Fact-check items 1–2 (hardware table columns/step time): the table on this checkout already matched the source JSONs for all 11 rows, so it was left unchanged and re-verified.
- Added `results/REPORT_hardware_spec_correction_arjun-laptop.md`.
- Tests: `python -m unittest discover tests` → **195 tests, OK (skipped=2)**, 0 failures.
- Commits: `94126ad` and `48a8cb5`.

```
