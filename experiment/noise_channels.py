"""Noise primitives for the quantum simulator.

These wrap the simulator from the outside: every function takes explicit
arguments (probability vectors, sign vectors, statevectors, strengths, shot
counts) and a :class:`torch.Generator`, and returns a noisy quantity.  Nothing
in ``experiment/models.py`` is modified and no training or GPU use happens here.
All numerics run on CPU in the tests.

Contents
--------
* ``shot_noise_expectations``: empirical Pauli-Z expectations from finite shots.
* ``readout_bitflip``: outcome probabilities after independent readout bit flips.
* ``stochastic_depolarizing``: stochastic-Pauli approximation of depolarizing
  noise after a gate layer.
"""

from __future__ import annotations

import math

import torch


def _outcome_bits(n_qubits: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Bit matrix ``[n_qubits, 2**n_qubits]`` of each outcome, big-endian order.

    Matches ``StatevectorSimulator`` (qubit ``q`` lives at bit ``n - 1 - q``).
    """
    idx = torch.arange(1 << n_qubits, device=device)
    shifts = torch.arange(n_qubits - 1, -1, -1, device=device).unsqueeze(1)
    return ((idx.unsqueeze(0) >> shifts) & 1).to(dtype)


def _check_power_of_two(m: int, what: str) -> int:
    n_qubits = m.bit_length() - 1
    if (1 << n_qubits) != m:
        raise ValueError(f"{what} last dim must be a power of 2, got {m}")
    return n_qubits


def shot_noise_expectations(
    probs: torch.Tensor,
    signs: torch.Tensor,
    shots: int,
    generator: torch.Generator,
) -> torch.Tensor:
    """Empirical Pauli-Z expectations from finite measurement shots.

    Draws ``shots`` bitstrings per batch element from ``probs`` (categorical
    over the ``2**n`` outcomes, sampled independently per batch element) and
    returns the mean ``sign`` over the sampled bitstrings.  The same sampled
    bitstrings are reused for every qubit when a sign matrix is given.

    With a 1-D sign vector this is the empirical Pauli-Z expectation of shape
    ``[B]``, approaching ``probs @ signs`` as ``shots`` grows.  With a
    ``[n_qubits, 2**n]`` sign matrix (one row per qubit, as produced by
    ``StatevectorSimulator._signs``) it returns one expectation per
    (batch, qubit) of shape ``[B, n_qubits]``, approaching ``probs @ signs.t()``.

    Args:
        probs: ``[B, 2**n]`` outcome probabilities (rows sum to 1).
        signs: ``[2**n]`` Pauli-Z sign (+1/-1) of each outcome, or a
            ``[n_qubits, 2**n]`` sign matrix with one row per qubit.
        shots: number of shots per batch element; must be >= 1.
        generator: :class:`torch.Generator` used for sampling; fixing its seed
            makes the result reproducible.
    """
    if shots < 1:
        raise ValueError(f"shots must be >= 1, got {shots}")
    samples = torch.multinomial(probs, shots, replacement=True, generator=generator)  # [B, shots]
    if signs.dim() == 1:
        # 1-D sign vector: one expectation per batch element.
        sampled_signs = signs[samples]  # [B, shots]
        return sampled_signs.mean(dim=1)
    # 2-D sign matrix [n_qubits, 2**n]: reuse the same sampled bitstrings for
    # every qubit, giving one expectation per (batch, qubit) -> [B, n_qubits].
    sampled_signs = signs[:, samples]  # [n_qubits, B, shots]
    return sampled_signs.mean(dim=2).t()  # [B, n_qubits]


def readout_bitflip(
    probs: torch.Tensor,
    p: float,
    generator: torch.Generator,
) -> torch.Tensor:
    """Outcome probabilities after independent readout bit flips.

    Each measured bit is flipped independently with probability ``p``.  The
    returned distribution is the exact pushforward of ``probs`` through that
    bit-flip channel:

        probs_noisy[j] = sum_i probs[i] * p**d(i, j) * (1 - p)**(n - d(i, j))

    where ``d`` is Hamming distance.  Equivalently, each outcome's sign is mixed
    with its negation; this is readout error (a systematic bit-flip bias),
    distinct from shot noise (sampling variance).

    Note: this builds the full ``2**n x 2**n`` bit-flip weight matrix, which is
    about 1 GB or more at 14 qubits (float32; more for wider dtypes) and grows
    as 4**n, so it is only practical for small ``n_qubits``.

    Args:
        probs: ``[B, 2**n]`` outcome probabilities.
        p: bit-flip probability in [0, 1].  ``p = 0`` leaves the input
            unchanged; ``p = 1`` flips every bit.
        generator: accepted for API consistency with the other primitives; the
            pushforward is exact so no sampling is performed.
    """
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"readout bit-flip probability p must be in [0, 1], got {p}")
    n_qubits = _check_power_of_two(probs.shape[-1], "probs")
    bits = _outcome_bits(n_qubits, probs.device, probs.dtype)  # [n, m]
    dist = (bits.unsqueeze(2) != bits.unsqueeze(1)).sum(dim=0)  # [m, m]
    weight = p ** dist * (1.0 - p) ** (n_qubits - dist)  # [m, m]
    return probs @ weight


def stochastic_depolarizing(
    state: torch.Tensor,
    p: float,
    generator: torch.Generator,
) -> torch.Tensor:
    """Stochastic-Pauli approximation of depolarizing noise after a gate layer.

    Applies, independently per qubit and per batch element, the identity with
    probability ``1 - p`` and each of X, Y, Z with probability ``p / 3``.  The
    pure statevector representation is preserved: each basis amplitude is moved
    to a single target basis state with a unit-modulus phase, so the state norm
    is exactly preserved (each column is permuted, never mixed).

    This is an *approximation* of the true depolarizing channel
    ``rho -> (1 - p) rho + p * I / 2**n``, which turns a pure statevector into
    a mixed state (a density matrix) and is not representable by this pure
    statevector simulator.  The stochastic Pauli map is not the channel itself.

    Args:
        state: ``[B, 2**n]`` complex statevector.
        p: depolarizing strength in [0, 1].  ``p = 0`` leaves the input
            unchanged.
        generator: :class:`torch.Generator` used for sampling the Pauli errors.
    """
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"depolarizing strength p must be in [0, 1], got {p}")
    b, m = state.shape
    n_qubits = _check_power_of_two(m, "state")
    real_dtype = state.real.dtype

    # Error type per (batch, qubit): 0 = I, 1 = X, 2 = Y, 3 = Z.
    error_probs = torch.full((b * n_qubits, 4), p / 3.0, device=state.device, dtype=real_dtype)
    error_probs[:, 0] = 1.0 - p
    errors = torch.multinomial(error_probs, 1, replacement=True, generator=generator).reshape(b, n_qubits)

    is_xy = (errors == 1) | (errors == 2)   # flips the bit
    is_zy = (errors == 3) | (errors == 2)   # contributes a sign
    count_y = (errors == 2).sum(dim=1).to(real_dtype)  # [b]

    bits = _outcome_bits(n_qubits, state.device, real_dtype)  # [n, m]
    idx = torch.arange(m, device=state.device)
    bitvals = (1 << torch.arange(n_qubits - 1, -1, -1, device=state.device)).to(real_dtype).unsqueeze(0)  # [1, n]
    xor_mask = (is_xy.to(real_dtype) * bitvals).sum(dim=1)  # [b]
    target = idx.unsqueeze(0) ^ xor_mask.unsqueeze(1).to(torch.int64)  # [b, m], a permutation per row

    zy_parity = (is_zy.unsqueeze(2) * bits.unsqueeze(0)).sum(dim=1)  # [b, m]
    sign = torch.where(zy_parity.fmod(2.0) == 0.0, 1.0, -1.0)  # [b, m]
    phase_rot = torch.exp(1j * (math.pi / 2.0) * count_y.unsqueeze(1))  # [b, 1]
    phase = sign.to(state.dtype) * phase_rot  # [b, m]

    noisy = torch.zeros_like(state)
    noisy.scatter_add_(1, target, state * phase)
    return noisy
