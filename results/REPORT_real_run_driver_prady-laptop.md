# Real-run driver report (`REPORT_real_run_driver_prady-laptop`)

- **Task:** #39 — build `experiment/real_run.py` (real-run driver, part 1 of 2).
- **Branch:** `task/39-prady-laptop`.
- **Worker:** prady-laptop.
- **Date:** 2026-12-24.

## Specs

Created only these new files (no existing file, test, `PREREGISTRATION*.md`, `burgers/`,
`agent/` or `.github/` was edited):

- `experiment/real_run.py` — real-run driver.
- `tests/test_real_run_driver.py` — CPU-only driver tests.
- `results/REPORT_real_run_driver_prady-laptop.md` — this report.

`experiment/real_run.py` implements the pre-registered real-run protocol from
`experiment/PREREGISTRATION.md` and `experiment/PREREGISTRATION_ADDENDUM_1.md`:

- CLI: `--seeds` (ints, default 0..9), `--adapters` (default
  `quantum_fm quantum_ablated_fm mlp_fm fourier_fm lora_fm`), `--budget`
  (default 300), `--steps` (default 500), `--device`, `--out-dir`
  (default `results/exp/real`).
- For each seed and adapter: reuses the existing instrumented LR sweep
  (`experiment.headroom.sweep_lr_instrumented`, see `experiment/headroom.py` and
  `experiment/redesign_sweep.py`) over the pre-registered grid
  `{1e-4, 3e-4, 1e-3, 3e-3}`, selects LR by TARGET validation shock-region
  relative L2 only, and reports TARGET test metrics once.
- Records the `no_adapter` reference once per seed (no training, no LR).
- Writes one JSON per `(seed, adapter)` as `real_<adapter>_seed<seed>.json`.
  Never overwrites: an existing file is skipped and reported, so an interrupted
  run can resume.
- Each JSON contains: git SHA, full config, seed, chosen LR, val and test
  metrics (shock / all / non-shock), torch/CUDA/python versions, GPU name,
  wall time, parameter count, and base checksums before/after.
- The frozen base checkpoint
  `results/exp/checkpoints/base_w44_m12_b3_s1200_seed0.pt` is verified against
  its pinned sha256
  `e18705c8227f272a8c595486ae6515f5eb28cf340c7ddc912f72bd01190109a4`
  before and after the run; the driver refuses to start or raises if it changed.

`tests/test_real_run_driver.py` (CPU only, each test well under 10 s, tiny
2-step config, temp out dir):

- output file naming (`real_<adapter>_seed<seed>.json` plus the `no_adapter`
  reference),
- no-overwrite and resume behaviour (second run skips all existing files;
  deleting one file rewrites only it),
- JSON schema (required top-level keys, metric keys, finite metrics,
  `base_unchanged == true`, base checksums equal the pinned value, `chosen_lr`
  in the pre-registered grid, `no_adapter` has `chosen_lr == None` and
  `parameter_count == 0`).

## Commands run

From the repo root (project Python with `torch`/`numpy`):

```
python -m unittest discover -s tests
python tests/test_real_run_driver.py -v   (individual driver suite)
```

## Results

Full suite (`python -m unittest discover -s tests`): **96 tests ran, 96
passed, 0 failed, 2 skipped**.

The 2 skips are the pre-existing Linux-only `RLIMIT_AS` tests in
`tests/test_harness.py` (`test_guard_prevents_crash_under_hard_limit`,
`test_without_guard_oom_is_caught_not_crash`), skipped with
`'RLIMIT_AS test is Linux-only'`. No regressions; no existing test was
modified.

Driver suite (`tests.test_real_run_driver`): **3 passed, 0 failed**.

A manual CPU smoke of `run_adapter`/`run_no_adapter` over `mlp_fm`,
`quantum_fm`, and `no_adapter` confirmed LR selection, frozen-base checksum
stability, and correct record fields.

## Problems

- `experiment.headroom.TrainConfig.resolve_device()` ignores `config.device` and
  returns CUDA whenever a GPU is present, while `experiment.train.resolve_device`
  respects its argument. The driver resolves the device once via
  `experiment.train.resolve_device` and loads the base on that device; real runs
  with `--device auto` therefore use the GPU consistently. Tests patch
  `torch.cuda.is_available` to `False` so `headroom`'s resolution also yields
  CPU, keeping the suite CPU-only and fast.
- A previous attempt reportedly timed out with 6 driver tests failing
  (e.g. `test_output_file_naming`: a record reported as skipped when it should
  not have been). The skip/resume logic here writes the skip check at record
  time in `_write_record`, and tests verify naming, skip, and resume explicitly;
  all pass.

## What was NOT tested / NOT done

- **The real experiment was not run.** Per the task, this driver only builds
  records; no real (non-smoke) training/evaluation over seeds 0..9 was executed,
  and no real-run metrics exist.
- **No statistical analysis.** `experiment/analyze.py` (part 2, PR #41) and the
  paired-bootstrap decision rule were not created or run; no hypothesis claim is
  made.
- **GPU runs.** The driver supports `--device cuda`/`--device auto`, but tests
  run on CPU only. GPU determinism and bit-identity across runs are not tested
  (accepted as non-identical per the addendum).
- **Full 500-step / budget-300 real runs.** Tests use a tiny 2-step config; the
  real defaults (500 steps, budget 300, seeds 0..9) were not executed.
- **CLI end-to-end.** `main()` was imported and reviewed but not invoked through
  `python -m experiment.real_run` end-to-end; tests exercise `run_adapter`,
  `run_no_adapter`, and `_write_record` directly.
- **Other regimes/widths/budgets.** Only the TARGET regime and the default base
  checkpoint were exercised.
