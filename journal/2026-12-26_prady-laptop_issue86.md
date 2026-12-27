# 2026-12-26 prady-laptop - issue #86: Fix the noise primitives after review of PR #84

- worker: prady-laptop (Windows, GPU: NVIDIA GeForce RTX 4060 Laptop GPU)
- base: main @ 94ba5f8
- models tried: nvidia/nvidia/nemotron-3.5-super-vl-120b-a12b
- finished with: nvidia/nvidia/nemotron-3.5-super-vl-120b-a12b
- wall time: 9.5 min
- python: 3.12.12

## Agent output (tail)

```
00 s (#80)

Task complete. Summary of what was done:

**Changes (only the two permitted files):**

`experiment/noise_channels.py`
- `shot_noise_expectations` now accepts both a 1-D sign vector `[2**n]` (returns `[B]`, existing behavior) and a `[n_qubits, 2**n]` sign matrix (returns `[B, n_qubits]`), sampling bitstrings once per batch element and reusing them for every qubit via `signs[:, samples]`.
- `readout_bitflip` docstring now notes it builds the full `2**n x 2**n` weight matrix (~1 GB or more at 14 qubits, growing as 4**n).

`tests/test_noise_channels.py`
- `TOL_SHOTS` tightened 0.05 → 0.01 (passes reliably with fixed seed, 200k shots).
- Added `test_vector_signs_returns_b` (1-D → `[B]`), `test_matrix_signs_returns_b_n_approaches_exact` (`[B, n]`, approaches `probs @ signs.t()`), and `test_stochastic_depolarizing_pauli_matches_kronecker` (X/Y/Z per qubit vs explicit Kronecker-product Paulis on `|0...0>`, fails if Y phase or bit flip is wrong).

**Verification:**
- `z_expectations` sign shape (models.py:420-432): `_signs` returns `[n_qubits, 2**n]`; `z_expectations` returns `probs @ signs.t()` → `[B, n_qubits]`.
- Tests: 180 total, OK (skipped=2) — up from 177; noise file: 12 tests, OK (3 added).
- Report written to `results/REPORT_noise_channels_fix_prady-laptop.md` (did not overwrite the existing `REPORT_noise_channels_prady-laptop.md` per rule 5).

No training, no GPU, no result claims. Working tree clean (changes are on branch `task/86-prady-laptop`, not pushed).

```
