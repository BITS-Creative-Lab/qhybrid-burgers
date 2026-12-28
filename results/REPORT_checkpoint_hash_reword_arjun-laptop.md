# Report: Task #134 — Reword checkpoint hash bullet in hardware draft (arjun-laptop)

## Specs / environment

- Worker: `arjun-laptop`
- Branch: `task/134-arjun-laptop` (starting commit `ff0bc30`)
- Task: reword only the checkpoint hash bullet in `docs/HARDWARE_SPEC_DRAFT.md` so it states both the addendum hash and the computed hash, says they disagree, and claims no cause.
- CPU/reading/writing only: no GPU, no training, no hypothesis claim. Only `docs/HARDWARE_SPEC_DRAFT.md` was edited plus this report; no existing test, `experiment/PREREGISTRATION*.md`, `burgers/`, `agent/` or `.github/` file was touched.

## Commands run

1. Read `TASK.md`, `AGENTS.md`, `docs/HARDWARE_SPEC_DRAFT.md`, `experiment/PREREGISTRATION_ADDENDUM_1.md`, and `results/REPORT_hardware_spec_check_adhyayan-laptop.md` / `results/REPORT_hardware_spec_correction_arjun-laptop.md`.
2. Read-only hash verification: `Get-FileHash results/exp/checkpoints/base_w44_m12_b3_s1200_seed0.pt -Algorithm SHA256` → `53EAEF74DD9352373514D0386D35ACF9CFA3AC6F856B33CA445D40CC8C4EC77B`.
3. Edited only the checkpoint hash bullet (section 4) in `docs/HARDWARE_SPEC_DRAFT.md`.
4. `python -m unittest discover tests` → **Ran 195 tests in 69.127s — OK (skipped=2)**, 0 failures, 0 errors.
5. `git diff --check` → clean.

## Results

The checkpoint hash bullet in `docs/HARDWARE_SPEC_DRAFT.md` now:

- cites the addendum's sha256 `e18705c8227f272a8c595486ae6515f5eb28cf340c7ddc912f72bd01190109a4` (from `experiment/PREREGISTRATION_ADDENDUM_1.md`, frozen base section);
- cites the computed sha256 of the file on disk `53eaef74dd9352373514d0386d35acf9cfa3ac6f856b33ca445d40cc8c4ec77b` (verified with `Get-FileHash`);
- states that the two hashes disagree and that no cause for the disagreement is claimed here.

The rest of the bullet (path, 145,465 parameters, the separate `s400` checkpoint loaded by the `quantum_fm` resource measurement, and the report's statement that base weights do not change forward/backward time or memory) is unchanged. No other bullet or section was edited.

## Problems

- None.

## Not tested

- No GPU work, no training, no experiments, no new statistics.
- The `s400` checkpoint hash and parameter count were not re-verified in this task; only the hashes named in the reworded bullet and the test suite were checked.
