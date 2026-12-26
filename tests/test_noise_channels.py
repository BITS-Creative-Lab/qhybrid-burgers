"""CPU-only unit tests for ``experiment/noise_channels.py``.

Only new files are added: ``experiment/models.py`` and every existing test are
left untouched.  No training, no GPU use, no claims about results.
"""

import math
import os
import sys
import unittest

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
TOL_SHOTS = 0.05  # stated bound: large shots approach the exact expectation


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


if __name__ == "__main__":
    unittest.main()
