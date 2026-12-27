"""Smoke-test Pauli helper.

This module is a CPU-only smoke test: it provides the four single-qubit Pauli
matrices as 2x2 complex ``torch.Tensor`` objects.  No training, no GPU use and
no claims about results.
"""

import torch


def pauli_matrices():
    """Return the single-qubit Pauli matrices as 2x2 complex torch tensors.

    Returns a dict with keys ``"I"``, ``"X"``, ``"Y"`` and ``"Z"``.
    """
    return {
        "I": torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.complex64),
        "X": torch.tensor([[0.0, 1.0], [1.0, 0.0]], dtype=torch.complex64),
        "Y": torch.tensor([[0.0, -1.0j], [1.0j, 0.0]], dtype=torch.complex64),
        "Z": torch.tensor([[1.0, 0.0], [0.0, -1.0]], dtype=torch.complex64),
    }
