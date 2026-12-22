"""Evaluation metrics for the Burgers adapter experiment.

All functions work on numpy arrays (or objects convertible to numpy) with shape
``[B, N]`` or ``[B, 1, N]``.  The primary metric is the relative L2 error
restricted to the shock region of the reference solution, as fixed in
``experiment/PREREGISTRATION.md``.
"""

import math

import numpy as np


def _as_2d(a):
    """Return a float64 ``[B, N]`` array from ``[B, N]`` or ``[B, 1, N]`` input."""
    if hasattr(a, "detach"):  # torch tensor, without importing torch
        a = a.detach().cpu().numpy()
    a = np.asarray(a, dtype=np.float64)
    if a.ndim == 3:
        if a.shape[1] != 1:
            raise ValueError(f"expected [B, 1, N], got {a.shape}")
        a = a[:, 0, :]
    if a.ndim != 2:
        raise ValueError(f"expected [B, N] or [B, 1, N], got {a.shape}")
    return a


def periodic_gradient(u, dx=None):
    """Central-difference gradient with periodic boundaries.

    ``u`` has shape ``[B, N]``.  If ``dx`` is omitted the domain is assumed to
    be ``[0, 2*pi)``.
    """
    u = _as_2d(u)
    n = u.shape[-1]
    if dx is None:
        dx = 2.0 * math.pi / n
    return (np.roll(u, -1, axis=-1) - np.roll(u, 1, axis=-1)) / (2.0 * dx)


def shock_mask(ref, dx=None, threshold=0.5, dilate=3):
    """Boolean mask of shock-region cells for each reference sample.

    A cell is a shock cell when ``|du/dx|`` exceeds ``threshold`` times that
    sample's maximum ``|du/dx|``.  The mask is then dilated by ``dilate`` cells
    in both directions with periodic wrapping.
    """
    ref = _as_2d(ref)
    grad = np.abs(periodic_gradient(ref, dx=dx))
    peak = grad.max(axis=-1, keepdims=True)
    mask = grad > threshold * peak
    # A constant sample has no shock region; keep the mask empty rather than
    # marking every cell (0 > 0 is false already, but be explicit).
    mask &= peak > 0
    if dilate > 0:
        dilated = mask.copy()
        for shift in range(1, dilate + 1):
            dilated |= np.roll(mask, shift, axis=-1)
            dilated |= np.roll(mask, -shift, axis=-1)
        mask = dilated
    return mask


def relative_l2(pred, ref, mask=None):
    """Relative L2 error ``sqrt(sum((pred-ref)^2) / sum(ref^2))``.

    When ``mask`` is given, only masked points contribute.  Returns ``nan`` if
    the mask selects no points or the reference energy in the region is zero.
    """
    pred = _as_2d(pred)
    ref = _as_2d(ref)
    if pred.shape != ref.shape:
        raise ValueError(f"shape mismatch: {pred.shape} vs {ref.shape}")
    diff = pred - ref
    if mask is not None:
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != ref.shape:
            raise ValueError(f"mask shape mismatch: {mask.shape} vs {ref.shape}")
        if not mask.any():
            return float("nan")
        num = float(np.sum(diff[mask] ** 2))
        den = float(np.sum(ref[mask] ** 2))
    else:
        num = float(np.sum(diff ** 2))
        den = float(np.sum(ref ** 2))
    if den <= 0.0:
        return float("nan")
    return math.sqrt(num / den)


def all_errors(pred, ref, dx=None, threshold=0.5, dilate=3):
    """Return overall, shock-region, and non-shock relative L2 errors.

    The three keys match the per-run JSON output:
    ``relative_l2``, ``shock_relative_l2``, ``nonshock_relative_l2``.
    """
    ref = _as_2d(ref)
    pred = _as_2d(pred)
    mask = shock_mask(ref, dx=dx, threshold=threshold, dilate=dilate)
    return {
        "relative_l2": relative_l2(pred, ref),
        "shock_relative_l2": relative_l2(pred, ref, mask=mask),
        "nonshock_relative_l2": relative_l2(pred, ref, mask=~mask),
    }
