# Report: Task #155 — Fix A3 A0-dependency and add tiny-p noise test

Branch: `task/155-vaibhav-laptop`, commit `e36b264`, based directly on
`task/147-vaibhav-laptop` tip `4a7b4b3` (the #148 code branch), so a PR
opened from `task/155-vaibhav-laptop` against `task/147-vaibhav-laptop`
contains only this task's changes. No push to `main`; nothing force-pushed.

## Specs

- Worker: vaibhav-laptop (git user `council-vaibhav-laptop`)
- Repo: BITS-Creative-Lab/qhybrid-burgers, working dir
  `C:\Users\vaibh\council-work\issue-155-vaibhav-laptop`
- Python 3.12.10, torch 2.14.1+cu130, CUDA 13.0, Windows 11,
  NVIDIA GeForce RTX 5050 Laptop GPU (tests run on CPU; CUDA availability is
  mocked in the new A3 tests).
- Time budget: well within the 5-hour default.

## Changes

Only two files touched (the two permitted by TASK.md; `experiment/models.py`,
`experiment/noise_mitigation.py`, existing tests, `burgers/`, `agent/`,
`.github/` untouched):

1. `experiment/mitigation_run.py` — arm A3 block in `run_arm_seed`:
   - Removed the fallback that trained A0 noise-free at LR 3e-4 and saved it
     under the A0 name when the A0 checkpoint was missing.
   - A3 now requires the A0 record (`results/<out>/mitigation_A0_seedN.json`)
     for the same seed; fails with a clear error if it is missing.
   - A3 now requires the A0 checkpoint for the same seed; fails with
     `FileNotFoundError` saying "run A0 first on the same machine" if it is
     missing.
   - A3 never trains and never writes/touches an A0 checkpoint; it only loads
     the existing A0 weights.
   - The A3 record now stores `a0_seed` and `a0_best_lr` (best_lr of the
     matching A0 record); fails if `best_lr` is absent from the A0 record.

2. `tests/test_noise_mitigation.py` — additions only:
   - `test_tiny_p_matches_statevector_run`: `StochasticPauliSimulator` at
     `p = 1e-12` must match `StatevectorSimulator.run` output (statevector
     and Z expectations) within float tolerance, so the copied layer loop
     cannot drift from `experiment/models.py` undetected.
   - `A3ArmTests.test_a3_missing_a0_record_raises`: missing A0 record →
     `FileNotFoundError`.
   - `A3ArmTests.test_a3_missing_a0_checkpoint_raises`: record present,
     checkpoint missing → `FileNotFoundError` mentioning A0 first.
   - `A3ArmTests.test_a3_never_writes_a0_checkpoint`: record + checkpoint
     present → A3 run leaves the A0 checkpoint bytes/mtime and the
     checkpoints-directory listing unchanged, and writes its own record with
     `a0_best_lr == 3e-4` and `p_train == 0.0`.
   - A3 tests mock the frozen base, target data, base checksum and
     `torch.cuda.is_available`, so no arm is trained and no real data is
     used; all outputs go to temp directories, never `results/exp/` or
     `results/mitigation/`.

## Commands run

- `git fetch origin task/147-vaibhav-laptop`
- `git reset --hard FETCH_HEAD` (on `task/155-vaibhav-laptop`)
- `python -m py_compile experiment\mitigation_run.py tests\test_noise_mitigation.py` → OK
- `python -m unittest tests.test_noise_mitigation` → 15 tests, OK
- `python -m unittest discover tests` (before) → 206 tests, OK (skipped=2)
- `python -m unittest discover tests` (after) → 210 tests, OK (skipped=2)

## Results

- Baseline suite: 206 tests, OK (skipped=2).
- Post-change suite: 210 tests, OK (skipped=2) — +4 new tests, no failures,
  no regressions.
- New-file run: 15 tests, OK.
- No experiment records written under `results/exp/` or `results/mitigation/`;
  no claims about results made; no real arm run on real data.

## Problems

None. `git status --short` shows only the two intended modified files; commit
`e36b264` created locally (not pushed).

## Not tested

- Running an actual A3 arm end-to-end through the CLI on real target data
  (explicitly excluded by TASK.md); the GPU/CUDA code path of
  `run_arm_seed`; the `experiment/mitigation_analyze.py` interaction with
  the new `a0_best_lr`/`a0_seed` record fields (analyze.py reads neither the
  `checkpoint` field nor these new fields); PR creation — the PR must be
  opened manually from `task/155-vaibhav-laptop` against
  `task/147-vaibhav-laptop` (not `main`), per TASK.md.
