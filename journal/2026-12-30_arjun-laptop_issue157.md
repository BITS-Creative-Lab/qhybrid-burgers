# 2026-12-30 arjun-laptop - issue #157: Review PR #148 (Addendum 2 noise-mitigation code) against the addendum, read-only (arjun-laptop)

- worker: arjun-laptop (Windows, GPU: NVIDIA GeForce RTX 5060 Laptop GPU)
- base: main @ cbb3b5e
- models tried: opencode/deepseek-v4.1-flash-free
- finished with: opencode/deepseek-v4.1-flash-free
- wall time: 7.6 min
- python: 3.12.10

## Agent output (tail)

```
 "choose another way or skip that step. Then finish the task. If a step cannot be done, still write the "
> build · deepseek-v4.1-flash-free
Review complete. I wrote the report at `results/REPORT_review_pr148_arjun-laptop.md` (new file only; left uncommitted for the wrapper’s final commit/PR flow).

Key results:
- Requirement table includes all requested Addendum 2 items with `matches` / `deviates` / `cannot tell` and file:line evidence.
- `mitigation_analyze.py` checks all match: pairing by seed, `best_classical` read from `results/exp/real/analysis.json`, correct Margin sign, and all arms reported.
- Main findings:
  - Medium: analyzer omits the addendum’s secondary quantities across all `p_eval` and parameter counts.
  - Medium: `mitigation_analyze.py` and production record-writing paths have no meaningful test coverage.
  - Low–Medium: A2 per-run JSON record omits the primary layer count.
  - Low: A2 one-layer fallback cannot remove a qubit at the 2-qubit minimum and mislabels the reason.
  - Low: A3 validation-factor RNG is reset per batch; analyzer overwrites output and hard-codes `r_draws`.
- Known issues (a) and (b) were noted but not re-reported as new.
- Tests on PR HEAD `4a7b4b3` in a detached worktree:
  - `python -m unittest discover tests` → **Ran 206 tests, OK (skipped=2)**
  - `python -m unittest tests.test_noise_mitigation -v` → **Ran 11 tests, OK**
- No arms or real-data experiments were run; nothing written under `results/exp/` or `results/mitigation/`.

```
