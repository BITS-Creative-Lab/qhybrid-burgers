"""CPU-only unit tests for ``experiment/smoke_pauli.py``."""

import os
import sys
import unittest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import torch  # noqa: E402

from experiment.smoke_pauli import pauli_matrices  # noqa: E402


class TestSmokePauli(unittest.TestCase):
    def setUp(self):
        self.matrices = pauli_matrices()
        self.keys = ("I", "X", "Y", "Z")
        self.identity = torch.eye(2, dtype=torch.complex64)

    def test_dict_keys_and_shapes_dtypes(self):
        self.assertEqual(set(self.matrices.keys()), set(self.keys))
        for name in self.keys:
            m = self.matrices[name]
            self.assertEqual(tuple(m.shape), (2, 2), name)
            self.assertTrue(m.is_complex(), name)

    def test_each_matrix_is_hermitian(self):
        for name in self.keys:
            m = self.matrices[name]
            self.assertTrue(torch.allclose(m, m.conj().T), name)

    def test_paulis_square_to_identity(self):
        for name in ("X", "Y", "Z"):
            m = self.matrices[name]
            self.assertTrue(torch.allclose(m @ m, self.identity), name)

    def test_x_times_y_equals_i_z(self):
        x = self.matrices["X"]
        y = self.matrices["Y"]
        z = self.matrices["Z"]
        self.assertTrue(torch.allclose(x @ y, 1j * z))

    def test_paulis_have_zero_trace(self):
        for name in ("X", "Y", "Z"):
            m = self.matrices[name]
            self.assertTrue(torch.allclose(torch.trace(m), torch.tensor(0.0, dtype=torch.complex64)), name)


if __name__ == "__main__":
    unittest.main()
