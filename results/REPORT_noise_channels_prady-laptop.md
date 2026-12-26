# Task #82 report — noise primitives for the quantum simulator

## Specs (from TASK.md / docs/NOISE_TEST_PLAN.md section 1)

- `experiment/noise_channels.py`: three CPU-torch noise primitives wrapping the simulator from outside, each taking explicit arguments and a `torch.Generator`:
  - `shot_noise_expectations(probs, signs, shots, generator)` — samples `shots` bitstrings per batch element from `probs`, returns empirical Pauli-Z expectations.
  - `readout_bitflip(probs, p, generator)` — exact pushforward of `probs` through independent per-bit flips (probability p); systematic bit-flip bias, distinct from shot noise.
  - `stochastic_depolarizing(state, p, generator)` — X/Y/Z each with probability p/3 per qubit, identity otherwise; preserves the pure statevector representation and the state norm.
  - Docstring on `stochastic_depolarizing` states it is an approximation of the true depolarizing channel, not the channel itself (true depolarizing needs a density matrix, which this simulator does not represent).
- `tests/test_noise_channels.py`: 9 CPU-only unit tests.
- No changes to `experiment/models.py`, no evaluation harness (`experiment/noise_eval.py`), no weight saving, no training, no GPU.

## Files read

- `AGENTS.md`, `TASK.md`
- `docs/NOISE_TEST_PLAN.md` (sections 1, 4, 5)
- `experiment/models.py` (`StatevectorSimulator`, `run`, `z_expectations`, gate/memory layout)
- `tests/test_adapter_fm.py` (test conventions / torch import guard pattern)

## Files created (new files only, no existing file edited)

- `experiment/noise_channels.py`
- `tests/test_noise_channels.py`

## Commands run

- `git pull origin main` → already up to date (branch `task/82-prady-laptop`)
- `python -m unittest discover tests` (before change): 168 tests, OK (skipped=2)
- `python -m unittest discover -s tests -p test_noise_channels.py -v`: 9 tests, OK
- `python -m unittest discover tests` (after change): 177 tests, OK (skipped=2)

## Test counts

- Before: 168 run, 0 failures, 0 errors, 2 skipped
- After: 177 run, 0 failures, 0 errors, 2 skipped (9 new tests, all pass)

## Problems

- None. All new tests pass; the full suite is green with the same 2 pre-existing skips.
- Note: `tests/` has no `__init__.py`, so the new test file is selected via `discover -p` (or run directly) rather than `tests.test_noise_channels` dotted import; this matches how `discover tests` already resolves the suite.

## Not tested

- `experiment/noise_eval.py` (evaluation harness) — explicitly out of scope per TASK.md.
- Weight saving / loading trained adapters — out of scope; `real_run.py` does not save adapter weights.
- Combining readout error and shot noise in one condition (confounded at low shots — flagged as open in NOISE_TEST_PLAN.md §5).
- Integration of noise into `StatevectorSimulator.run` / `z_expectations` — the primitives wrap the simulator externally per the MVP layout; `experiment/models.py` is untouched.
- Any claim about noise results or the preregistered decision rule — results are exploratory only (NOISE_TEST_PLAN.md §6).
- GPU / CUDA runs — CPU only.
- Depolarizing behavior beyond p in {0, 0.05, 0.2, 1.0} norm preservation and p = 0 identity.
