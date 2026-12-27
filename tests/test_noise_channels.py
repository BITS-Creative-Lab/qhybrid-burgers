"""CPU-only unit tests for ``experiment/noise_channels.py``.

Only new files are added: ``experiment/models.py`` and every existing test are
left untouched.  No training, no GPU use, no claims about results.
"""

import math
import os
import sys
import unittest
from unittest import mock

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import torch  # noqa: E402

from experiment.noise_channels import (  # noqa: E402
    readout_bitflip,
    shot_noise_expectations,
    stochastic_depolarizing,
)

N_QUBITS = 3  # odd, so flipping every bit (readout p = 1) negates expectations
SHOTS_LARGE = 200_000
TOL_SHOTS = 0.01  # tightened bound: large shots approach the exact expectation


def _make_state(batch: int = 4, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    state = torch.randn(batch, 1 << N_QUBITS, generator=g) + 1j * torch.randn(batch, 1 << N_QUBITS, generator=g)
    return state / state.norm(dim=1, keepdim=True)


def _probs_and_signs(state: torch.Tensor):
    probs = state.real ** 2 + state.imag ** 2
    idx = torch.arange(1 << N_QUBITS)
    shifts = torch.arange(N_QUBITS - 1, -1, -1).unsqueeze(1)
    bits = ((idx.unsqueeze(0) >> shifts) & 1).to(probs.dtype)
    signs = 1.0 - 2.0 * (bits.sum(dim=0) % 2.0)
    return probs, signs


def _expectations(probs: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    return (probs * signs).sum(dim=1)


def _pauli_matrix(pauli: int) -> torch.Tensor:
    """Explicit 2x2 Pauli matrix: 0=I, 1=X, 2=Y, 3=Z."""
    if pauli == 0:
        return torch.eye(2, dtype=torch.complex64)
    if pauli == 1:  # X
        return torch.tensor([[0.0, 1.0], [1.0, 0.0]], dtype=torch.complex64)
    if pauli == 2:  # Y
        return torch.tensor([[0.0, -1j], [1j, 0.0]], dtype=torch.complex64)
    if pauli == 3:  # Z
        return torch.tensor([[1.0, 0.0], [0.0, -1.0]], dtype=torch.complex64)
    raise ValueError(f"unknown pauli {pauli}")


def _kron_pauli(n_qubits: int, qubit: int, pauli: int) -> torch.Tensor:
    """Kronecker product applying ``pauli`` to ``qubit`` (qubit 0 = MSB)."""
    mats = [_pauli_matrix(pauli if k == qubit else 0) for k in range(n_qubits)]
    op = mats[0]
    for m in mats[1:]:
        op = torch.kron(op, m)
    return op


class NoiseChannelTests(unittest.TestCase):
    def setUp(self):
        self.state = _make_state()
        self.probs, self.signs = _probs_and_signs(self.state)
        self.exact = _expectations(self.probs, self.signs)

    def test_shots_large_approaches_exact_within_stated_bound(self):
        g = torch.Generator().manual_seed(42)
        emp = shot_noise_expectations(self.probs, self.signs, SHOTS_LARGE, g)
        self.assertTrue(torch.all(torch.abs(emp - self.exact) < TOL_SHOTS))

    def test_shots_one_is_plus_minus_one(self):
        g = torch.Generator().manual_seed(3)
        emp = shot_noise_expectations(self.probs, self.signs, 1, g)
        self.assertTrue(torch.all((emp == 1.0) | (emp == -1.0)))

    def test_same_seed_gives_same_result(self):
        g1 = torch.Generator().manual_seed(7)
        g2 = torch.Generator().manual_seed(7)
        e1 = shot_noise_expectations(self.probs, self.signs, 5000, g1)
        e2 = shot_noise_expectations(self.probs, self.signs, 5000, g2)
        self.assertTrue(torch.equal(e1, e2))

        d1 = stochastic_depolarizing(self.state, 0.05, torch.Generator().manual_seed(7))
        d2 = stochastic_depolarizing(self.state, 0.05, torch.Generator().manual_seed(7))
        self.assertTrue(torch.equal(d1, d2))

    def test_readout_p0_leaves_input_unchanged(self):
        g = torch.Generator().manual_seed(0)
        noisy = readout_bitflip(self.probs, 0.0, g)
        self.assertTrue(torch.equal(noisy, self.probs))

    def test_depolarizing_p0_leaves_input_unchanged(self):
        g = torch.Generator().manual_seed(0)
        noisy = stochastic_depolarizing(self.state, 0.0, g)
        self.assertTrue(torch.equal(noisy, self.state))

    def test_readout_p1_negates_expectations(self):
        g = torch.Generator().manual_seed(0)
        noisy = readout_bitflip(self.probs, 1.0, g)
        neg = _expectations(noisy, self.signs)
        self.assertTrue(torch.allclose(neg, -self.exact, atol=1e-5))

    def test_readout_p_half_zeroes_expectations(self):
        g = torch.Generator().manual_seed(0)
        noisy = readout_bitflip(self.probs, 0.5, g)
        exp = _expectations(noisy, self.signs)
        self.assertTrue(torch.allclose(exp, torch.zeros_like(exp), atol=1e-5))

    def test_depolarizing_keeps_state_norm_one(self):
        g = torch.Generator().manual_seed(0)
        for p in (0.0, 0.05, 0.2, 1.0):
            noisy = stochastic_depolarizing(self.state, p, g)
            self.assertTrue(torch.allclose(noisy.norm(dim=1), torch.ones(self.state.shape[0]), atol=1e-5))

    def test_invalid_strengths_raise_value_error(self):
        g = torch.Generator().manual_seed(0)
        for p in (-0.1, 1.1):
            with self.assertRaises(ValueError):
                readout_bitflip(self.probs, p, g)
            with self.assertRaises(ValueError):
                stochastic_depolarizing(self.state, p, g)
        for shots in (0, -5):
            with self.assertRaises(ValueError):
                shot_noise_expectations(self.probs, self.signs, shots, g)

    def test_vector_signs_returns_b(self):
        g = torch.Generator().manual_seed(0)
        emp = shot_noise_expectations(self.probs, self.signs, SHOTS_LARGE, g)
        self.assertEqual(tuple(emp.shape), (self.probs.shape[0],))

    def test_matrix_signs_returns_b_n_approaches_exact(self):
        g = torch.Generator().manual_seed(0)
        n = N_QUBITS
        m = 1 << n
        idx = torch.arange(m)
        shifts = torch.arange(n - 1, -1, -1).unsqueeze(1)
        bits = ((idx.unsqueeze(0) >> shifts) & 1).to(self.probs.dtype)
        signs = 1.0 - 2.0 * bits  # [n, m]: row q is the sign pattern of qubit q
        emp = shot_noise_expectations(self.probs, signs, SHOTS_LARGE, g)
        self.assertEqual(tuple(emp.shape), (self.probs.shape[0], n))
        exact = self.probs @ signs.t()
        self.assertTrue(torch.all(torch.abs(emp - exact) < TOL_SHOTS))

    def test_stochastic_depolarizing_pauli_matches_kronecker(self):
        # p = 1 forces an error; patch multinomial to pick a specific Pauli per
        # (batch, qubit) so the comparison with the explicit Pauli is deterministic.
        b, n = 1, N_QUBITS
        state = torch.zeros(b, 1 << n, dtype=torch.complex64)
        state[0, 0] = 1.0  # |0...0>
        g = torch.Generator().manual_seed(0)

        for pauli in (1, 2, 3):  # X, Y, Z
            for qubit in range(n):
                errors = torch.zeros(b * n, dtype=torch.int64)
                errors[qubit] = pauli  # batch 0, this qubit gets the Pauli
                patched = mock.patch.object(
                    torch,
                    "multinomial",
                    side_effect=lambda *args, _e=errors, **kwargs: _e.reshape(-1, 1),
                )
                with patched:
                    noisy = stochastic_depolarizing(state, 1.0, g)
                expected = _kron_pauli(n, qubit, pauli) @ state[0]
                self.assertTrue(
                    torch.allclose(noisy[0], expected, atol=1e-5),
                    f"pauli={pauli} qubit={qubit} mismatch",
                )


if __name__ == "__main__":
    unittest.main()
