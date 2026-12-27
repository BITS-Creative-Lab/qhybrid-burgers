# Report: Task #104 — noise evaluation harness (arjun-laptop)

Date: 2026-12-27
Branch: `task/104-arjun-laptop`
Worker: `arjun-laptop`

## Files added (new files only)

- `experiment/noise_eval.py` — noise evaluation harness and CLI.
- `tests/test_noise_eval.py` — 5 CPU-only unit tests using a small random
  feature-map adapter and synthetic data.
- `results/noise/smoke/record/noise_quantum_fm_seed0_depolarizing_s0.05.json` —
  one tiny CPU smoke record (random untrained adapter; harness check only).
- `results/REPORT_noise_eval_arjun-laptop.md` — this report.

No existing file was edited. In particular `experiment/models.py`,
`experiment/real_run.py`, `experiment/noise_channels.py`, existing tests,
`experiment/PREREGISTRATION*.md`, `burgers/`, `agent/` and `.github/` were left
untouched by me.

## Commands run and results

1. Sync:
   - `git pull origin main` → `Already up to date.`

2. Baseline test suite (before changes):
   - `python -m unittest discover tests`
   - **Ran 186 tests in 70.845s — OK (skipped=2)**

3. New unit tests:
   - `python -m unittest tests.test_noise_eval -v`
   - **Ran 5 tests in 0.118s — OK**
   - Covers: strength 0 reproduces the noiseless metric exactly; missing
     checkpoint raises `MissingCheckpointError` with the path and a clear
     message (and the CLI stops with exit code 2 and no records written);
     existing records are never overwritten (content and mtime unchanged);
     invalid shots/probability/type strengths raise `ValueError`; active noise
     is reproducible with a fixed `noise_seed`, restores `adapter.sim`, and
     leaves the frozen base weights unchanged.

4. Full test suite (after changes):
   - `python -W ignore -m unittest discover tests -v`
   - **Ran 191 tests in 71.023s — OK (skipped=2)**, exit code 0.
   - Note: an earlier run of the full suite whose output was piped through
     `Select-Object -Last 8` returned a non-zero shell status with no failure
     summary visible; the clean verbose rerun above completed with 0 failures.

5. Missing-checkpoint CLI check:
   - `python -m experiment.noise_eval --seeds 0 --noise-types depolarizing --device cpu`
   - Exit code 2 with:
     `error: missing adapter checkpoint(s): results\exp\real\checkpoints\real_quantum_fm_seed0.pt; results\exp\real\checkpoints\real_quantum_ablated_fm_seed0.pt. ...`
   - This is the required behaviour while the separate checkpoint-persistence
     task has not written trained weights.

6. One tiny CPU smoke condition (not the matrix):
   - Built the pinned frozen base, a randomly initialised `quantum_fm` adapter
     at budget 300 (never trained), synthetic smoke checkpoint under
     `results/noise/smoke/smoke_checkpoints/`, and evaluated one condition:
     `depolarizing`, `strength=0.05`, CPU, TARGET test via cached data.
   - Wrote one record:
     `results/noise/smoke/record/noise_quantum_fm_seed0_depolarizing_s0.05.json`
   - Exploratory smoke metrics (random untrained adapter, not a scientific
     result): `shock_relative_l2 = 0.6101017417975234`,
     `relative_l2 = 0.32687555127614387`,
     `nonshock_relative_l2 = 0.24475411852743048`, wall time ≈ 0.121 s.
   - The record includes git SHA, config, seeds, torch/CUDA/python versions,
     hardware, wall time, `exploratory: true`,
     `outside_decision_rule: true`, `smoke: true`, `checkpoint_trained: false`.

## Design choices

- **Matrix** (`docs/NOISE_TEST_PLAN.md` §3): adapters `quantum_fm` and
  `quantum_ablated_fm`; seeds 0..9; noise types/strengths:
  - `shots`: `{64, 256, 1024, 4096}`
  - `depolarizing`: `{0, 1e-3, 1e-2, 5e-2}`
  - `readout`: `{0, 1e-3, 1e-2, 5e-2}`
  - Plus one shared noiseless `baseline` record per `(adapter, seed)`.
  - Total if fully run: 240 matrix records + 20 baselines = 260. The shared
    baseline is a separate condition; the zero-strength `depolarizing` and
    `readout` entries from the stated matrix are still emitted under their own
    names and are verified to equal the noiseless metric.
- **External wrapping**: `NoisySimulator` proxies the adapter's `sim` only
  during evaluation and is restored in `finally`. `run` mirrors
  `StatevectorSimulator.run` and applies `stochastic_depolarizing` after each
  rotation layer (after the CNOT ring; the same placement is used for
  `entangle=False`). `z_expectations` applies exact `readout_bitflip` and/or
  `shot_noise_expectations` (same sampled bitstrings for all qubits). When the
  active strength is 0 (or baseline), the wrapper is bypassed so strength 0 is
  exactly the noiseless forward pass.
- **Simulator/matrix guards**: invalid strengths are validated before any
  forward pass (`shots >= 1` integer; probabilities in `[0, 1]`; baseline 0).
- **Checkpoints**: expected at
  `results/exp/real/checkpoints/real_<adapter>_seed<seed>.pt`. The loader
  accepts a bare `state_dict` or a checkpoint dict with `"state_dict"` and
  optional `"config"` (uses `budget`/`safety_fraction` if present). Required
  checkpoints are preflighted before loading the base/data; missing files stop
  the run with a clear error (CLI exit 2). No fake weights are placed in the
  expected checkpoint directory.
- **Records**: `<out_dir>/noise_<adapter>_seed<seed>_<type>_s<strength>.json`,
  written atomically to a `.tmp` file and renamed. Existing records are skipped
  and never overwritten. Each record carries `metrics` and `test_metrics`
  from `metrics.all_errors` on TARGET test (`shock_relative_l2` included), the
  frozen-base checksums, a deterministic per-condition `noise_seed`, and the
  required environment/hardware/wall-time fields. Records are marked
  exploratory and outside the preregistered decision rule.
- **CLI** mirrors `experiment/real_run.py`: `--seeds`, `--adapters`,
  `--noise-types`, `--budget`, `--device`, `--out-dir`, `--checkpoint-dir`,
  plus `--no-baseline`, `--n`, `--t-end`, `--dt`, `--eval-batch`.

## Problems

- Trained adapter checkpoints do not exist yet
  (`results/exp/real/checkpoints/real_*_seed*.pt` are absent), so the real
  noise matrix cannot be run. The harness stops with a clear missing-checkpoint
  error, as required.
- CPU/CUDA environment observed here: torch `2.11.0+cu128`, CUDA available; all
  tests and the single smoke condition were run with the CPU device. No claim
  about GPU timing or VRAM is made.
- The smoke record uses a random, untrained adapter solely to exercise the
  harness end to end; its numbers are not a result.

## Not tested / not run

- The full 240-condition matrix (and baselines) was not run.
- No real trained adapter checkpoint was loaded (none exists yet).
- No GPU run; no GPU timing/VRAM measurement.
- No combined shot + readout noise, no training with noise, no density-matrix
  depolarizing simulation, and no original `quantum`/`quantum_ablated`
  adapters.
- No statistical analysis or decision-rule computation; noise outcomes are
  exploratory only.
