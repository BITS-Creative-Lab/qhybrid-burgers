# Report: Task #86 — Fix the noise primitives after review of PR #84

Worker: prady-laptop
Branch: task/86-prady-laptop (from origin/main d689982)

## Specs / goal
Fix the review findings from PR #84 in the noise primitives (`experiment/noise_channels.py`).
No training, no GPU use, no claims about results. Any noise result is exploratory and outside the preregistered decision rule.
Only `experiment/noise_channels.py` and `tests/test_noise_channels.py` may be edited; everything else untouched.

## Files read
- `TASK.md` (task spec)
- `AGENTS.md` (rules)
- `docs/NOISE_TEST_PLAN.md` (section 1 — injection points, sign conventions)
- `experiment/models.py` — `StatevectorSimulator._signs` (line 420) and `StatevectorSimulator.z_expectations` (line 429)
- `experiment/noise_channels.py` (before and after edit)
- `tests/test_noise_channels.py` (before and after edit)

## Commands run
- `git pull origin main` (already up to date; branch `task/86-prady-laptop`)
- `python -m unittest discover tests` — BEFORE change: 177 tests, OK (skipped=2); noise tests: 9, OK
- `python -m unittest discover -s tests -p test_noise_channels.py -v` — AFTER change: 12 tests, OK
- `python -m unittest discover tests` — AFTER change: 180 tests, OK (skipped=2)

## Item-by-item changes

### Item 1 — sign shape of `z_expectations`; generalize `shot_noise_expectations`
Finding (stated in report): `experiment/models.py:StatevectorSimulator._signs` (line 420-427) builds the sign tensor as `[n_qubits, 2**n]` (one row per qubit; qubit q is bit `n-1-q`, big-endian). `StatevectorSimulator.z_expectations` (line 429-432) returns `probs @ signs.t()` → shape `[B, n_qubits]`.

Change in `experiment/noise_channels.py`:
- `shot_noise_expectations` now accepts both a 1-D sign vector `[2**n]` (returns `[B]`, existing behaviour) and a `[n_qubits, 2**n]` sign matrix (returns `[B, n_qubits]`).
- Bitstrings are sampled once per batch element (`torch.multinomial` → `[B, shots]`) and reused for every qubit via `signs[:, samples]` → `[n_qubits, B, shots]`, then `.mean(dim=2).t()` → `[B, n_qubits]`.
- Docstring updated to document both shapes and the reuse behaviour.

### Item 2 — tests for the matrix case
Added `test_matrix_signs_returns_b_n_approaches_exact`: builds a `[n, 2**n]` sign matrix (one row per qubit), asserts output shape `[B, n]`, and asserts with `SHOTS_LARGE` shots the empirical result approaches `probs @ signs.t()` within `TOL_SHOTS`.
Added `test_vector_signs_returns_b`: asserts the 1-D sign vector still returns shape `[B]`.

### Item 3 — `stochastic_depolarizing` Pauli correctness test
Added `test_stochastic_depolarizing_pauli_matches_kronecker`: uses p=1 with `torch.multinomial` patched to force a specific Pauli (X/Y/Z) on a single qubit of the known state `|0...0>`, and compares against the explicit 2x2 Pauli matrices applied by Kronecker product (`_kron_pauli`, qubit 0 = MSB). Covers all 3 Paulis × all 3 qubits. Fails if the Y phase or the bit flip is wrong.

### Item 4 — tighten large-shots bound
`TOL_SHOTS` tightened from 0.05 to 0.01 in `tests/test_noise_channels.py`. Kept passing reliably with fixed seed (seed 42 / seed 0), 200_000 shots.

### Item 5 — `readout_bitflip` docstring memory note
Added a Note to `readout_bitflip` docstring: it builds the full `2**n x 2**n` bit-flip weight matrix, about 1 GB or more at 14 qubits (float32; more for wider dtypes), growing as 4**n, so only practical for small `n_qubits`.

## Test counts
- Before: 177 tests total (9 noise), OK (skipped=2).
- After: 180 tests total (12 noise), OK (skipped=2).
- Noise-channel file alone: 12 tests, OK (3 added).

## Problems
None. All tests pass, including the tightened 0.01 bound with fixed seeds. Full suite (180 tests) passes with no regressions; only the two permitted files were modified.

## Not tested
- No training and no GPU use were performed (out of scope per task goal).
- No claims about noise results; results are exploratory and outside the preregistered decision rule.
- Integration of noise primitives into `StatevectorSimulator`/`z_expectations` (models.py left untouched per task).
- Readout matrix memory behaviour at 14 qubits is documented but not empirically measured.
- `shot_noise_expectations` with a `[n_qubits, 2**n]` matrix at large n_qubits (memory) is not tested; only n=3 used.
