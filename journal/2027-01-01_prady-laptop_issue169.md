# 2027-01-01 prady-laptop - issue #169: Fix Addendum 2 A3 checkpoint bug and review findings F1-F3, F6 (replaces #155/#156)

- worker: prady-laptop (Windows, GPU: NVIDIA GeForce RTX 4060 Laptop GPU)
- base: main @ aee4279
- models tried: nvidia/nvidia/nemotron-3.5-super-vl-120b-a12b
- finished with: nvidia/nvidia/nemotron-3.5-super-vl-120b-a12b
- wall time: 15.6 min
- python: 3.12.12

## Agent output (tail)

```
onfined to 3 files:

**1. A3 fallback bug (mitigation_run.py:270-280)** — A3 no longer trains its own A0 at fixed LR 3e-4 when the A0 checkpoint is missing; it raises `FileNotFoundError` ("A3 never trains a fallback A0").

**F1 (mitigation_analyze.py)** — Degradation/Gain/Margin (and E) now computed for every preregistered `p_eval` in `{0, 1e-3, 3e-3, 1e-2, 5e-2}`, not only p=1e-2.

**F2 (tests)** — `test_records_are_never_overwritten` now calls the real `mitigation_run._write_record` (copied `_write_record_tmp` helper removed); added `MitigationAnalyzeTests` calling the real `mitigation_analyze.analyze`.

**F3 (mitigation_run.py)** — A2 record now includes `primary_layers` (13) / `primary_n_qubits`.

**F6 (mitigation_analyze.py)** — Output file is never overwritten (`[skip] ... already exists; not overwriting`); `r_draws` read from records (falls back to `R_DRAWS`), not hardcoded to 5.

**Added tests:** `A3FallbackTests.test_a3_fails_when_a0_checkpoint_missing` (fails on old behaviour) and `MitigationAnalyzeTests.test_analyzer_reports_every_p_eval_reads_r_draws_no_overwrite`.

**Test results:** `python -m unittest discover tests` → Ran 208, passed 205, failures=1, skipped=2. The single failure is `test_training_noise_changes_gradients_base_frozen` — the pre-existing Prady cross-machine failure (1 of 206 at 4a7b4b3), unchanged and not fixed per task instructions.

Report written at `results/REPORT_169_prady-laptop.md` (untracked, not committed — not pushing per repo rules).

```
