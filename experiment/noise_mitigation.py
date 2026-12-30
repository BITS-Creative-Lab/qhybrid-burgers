"""Noise-mitigation building blocks for the Addendum 2 exploratory study.

This file adds *only* new code and leaves every existing file untouched.  In
particular ``experiment/models.py`` is not modified: noise is applied by
wrapping the existing :class:`experiment.models.StatevectorSimulator` from the
outside, and the A2/A3 arms are built by constructing or wrapping the existing
adapters.

Contents
--------
* ``P_EVAL`` / ``R_DRAWS`` / ``LR_GRID``: the Addendum 2 evaluation grid.
* ``derive_noise_seed``: fixed noise seeds derived from ``(seed, p, index)``.
* ``StochasticPauliSimulator``: wraps a ``StatevectorSimulator`` and injects the
  stochastic-Pauli approximation of depolarizing noise after every gate layer
  at strength ``p`` (``p = 0`` is exactly noiseless).
* ``RescalingSimulator``: wraps a simulator and multiplies the measured Z
  expectations by a scalar before the linear head (arm A3).
* ``primary_config`` / ``a2_config``: the Addendum-1 budget-300 quantum_fm
  configuration and the reduced-depth A2 configuration, with actual trainable
  parameter counts.
* ``least_squares_rescaling``: the A3 per-``p_eval`` least-squares factor.
* evaluation helpers that average over ``R`` noise draws on TARGET test/val.

All numerics are deterministic for a fixed seed.  This module never trains,
never writes to ``results/exp/``, and makes no claims about results.
"""

from __future__ import annotations

import contextlib
import hashlib
import math
import os
import platform
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn.functional as F

from experiment import REPO_ROOT, RESULTS_DIR
from experiment.data import DEFAULT_SPLIT_SIZES, load_all
from experiment.models import (
    DEFAULT_BUDGET,
    DEFAULT_LAYERS,
    DEFAULT_QUBITS,
    DEFAULT_WIDTH,
    BaseOperator,
    build_feature_map_adapter,
    count_parameters,
    forward_with_adapter,
    rx_matrix,
    ry_matrix,
    rz_matrix,
    trainable_parameter_count,
)
from experiment.noise_channels import stochastic_depolarizing
from experiment.train import _sha256_module, resolve_device

# ---------------------------------------------------------------------------
# Addendum 2 constants
# ---------------------------------------------------------------------------

ARMS = ("A0", "A1a", "A1b", "A2", "A3")
P_EVAL = (0.0, 1e-3, 3e-3, 1e-2, 5e-2)
R_DRAWS = 5
LR_GRID = (1e-4, 3e-4, 1e-3, 3e-3)
DEFAULT_STEPS = 500
DEFAULT_BATCH_SIZE = 16
DEFAULT_BUDGET = 300.0
BASE_CHECKPOINT_SHA256 = (
    "e18705c8227f272a8c595486ae6515f5eb28cf340c7ddc912f72bd01190109a4"
)
DEFAULT_OUT_DIR = os.path.join(RESULTS_DIR, "mitigation")
DEFAULT_CHECKPOINT_SUBDIR = "checkpoints"

MITIGATION_RECORD_PREFIX = "mitigation_"


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------


def git_sha() -> str:
    import subprocess

    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True
        ).strip()
    except Exception:  # pragma: no cover - git may not be unavailable
        return "unknown"


def gpu_name() -> str | None:
    if torch.cuda.is_available():
        return torch.cuda.get_device_name(0)
    return None


def cuda_version() -> str | None:
    if torch.cuda.is_available():
        return getattr(torch.version, "cuda", None)
    return None


def hardware_info(device) -> dict:
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or None,
        "cpu_count": os.cpu_count(),
        "device": str(device),
        "gpu_name": gpu_name(),
    }


def p_tag(p: float) -> str:
    """Stable, collision-free tag for a float probability (used in seeds/names)."""
    return format(float(p), ".10g")


def derive_noise_seed(seed: int, p: float, index: int) -> int:
    """Deterministic noise seed derived from ``(seed, p, index)``."""
    material = f"{int(seed)}|{p_tag(float(p))}|{int(index)}".encode("utf-8")
    digest = hashlib.sha256(material).digest()
    return int.from_bytes(digest[:8], "little") % (2 ** 31 - 1)


def _make_generator(device, seed: int) -> torch.Generator:
    device = torch.device(device)
    generator = torch.Generator(device=device)
    generator.manual_seed(int(seed) % (2 ** 31 - 1))
    return generator


def _tensors(split: dict, device: torch.device):
    u0 = (
        torch.from_numpy(np.ascontiguousarray(split["u0"]))
        .float()
        .unsqueeze(1)
        .to(device)
    )
    uT = torch.from_numpy(np.ascontiguousarray(split["uT"])).float().to(device)
    return u0, uT


def _eval_metrics(base, adapter, split, device, eval_batch: int, dx: float) -> dict:
    """Forward pass over ``split`` and ``metrics.all_errors`` (no grad)."""
    from experiment.metrics import all_errors

    u0, _ = _tensors(split, device)
    base_training = base.training
    adapter_training = (
        adapter.training if adapter is not None and hasattr(adapter, "training") else None
    )
    base.eval()
    if adapter is not None and hasattr(adapter, "eval"):
        adapter.eval()
    preds = []
    try:
        with torch.no_grad():
            for start in range(0, u0.shape[0], int(eval_batch)):
                preds.append(
                    forward_with_adapter(
                        base, adapter, u0[start : start + int(eval_batch)]
                    ).cpu()
                )
    finally:
        base.train(base_training)
        if adapter is not None and adapter_training is not None:
            adapter.train(adapter_training)
    pred = torch.cat(preds, dim=0)[:, 0, :].numpy()
    return all_errors(pred, split["uT"], dx=dx)


# ---------------------------------------------------------------------------
# Simulator wrappers (noise applied outside models.py)
# ---------------------------------------------------------------------------


class StochasticPauliSimulator:
    """Wrap a ``StatevectorSimulator`` and inject stochastic-Pauli noise.

    ``run`` mirrors the layer loop of the wrapped simulator and applies
    ``stochastic_depolarizing`` (X/Y/Z each with probability ``p/3``,
    identity otherwise) after every gate layer.  With ``p = 0`` the wrapper
    delegates directly to the wrapped simulator, so strength zero is exactly
    the noiseless output.  ``z_expectations`` delegates unchanged.

    The wrapper is a *proxy*: attribute access falls through to the wrapped
    simulator, so the adapter keeps working with its existing ``forward``.
    """

    def __init__(self, inner, p: float, generator: torch.Generator):
        self.inner = inner
        self.p = float(p)
        self.generator = generator
        self.n = inner.n
        self.entangle = inner.entangle

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def run(self, angles, rotations=None):
        if self.p == 0.0 or rotations is None:
            return self.inner.run(angles, rotations)

        inner = self.inner
        b = angles.shape[0]
        itemsize = 16 if angles.dtype == torch.float64 else 8
        inner._check_memory(b, angles.device, itemsize=itemsize)
        dtype = torch.complex128 if angles.dtype == torch.float64 else torch.complex64
        state = inner.zero_state(b, device=angles.device, dtype=dtype)
        state = inner.encode_ry(state, angles)
        if rotations is not None:
            if rotations.shape[-1] != inner.n:
                raise ValueError(
                    f"rotations last dim {rotations.shape[-1]} != n_qubits {inner.n}"
                )
            for layer in range(rotations.shape[0]):
                for q in range(inner.n):
                    u = torch.matmul(
                        torch.matmul(
                            ry_matrix(rotations[layer, 1, q]),
                            rx_matrix(rotations[layer, 0, q]),
                        ),
                        rz_matrix(rotations[layer, 2, q]),
                    )
                    state = inner.apply_gate(state, u, q)
                if inner.entangle and inner.n > 1:
                    for q in range(inner.n):
                        state = inner.cnot(state, q, (q + 1) % inner.n)
                state = stochastic_depolarizing(state, self.p, self.generator)
        return state

    def z_expectations(self, state):
        return self.inner.z_expectations(state)


class RescalingSimulator:
    """Wrap a simulator and multiply measured Z expectations by a scalar.

    Used by arm A3: ``z_expectations`` returns ``inner.z_expectations(state) *
    z_scale``, i.e. the Z expectations are rescaled before the linear head,
    while ``run`` is delegated unchanged.
    """

    def __init__(self, inner, z_scale: float):
        self.inner = inner
        self.z_scale = float(z_scale)
        self.n = inner.n
        self.entangle = inner.entangle

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def run(self, angles, rotations=None):
        return self.inner.run(angles, rotations)

    def z_expectations(self, state):
        return self.inner.z_expectations(state) * self.z_scale


@contextlib.contextmanager
def wrapped_sim(adapter, p_eval: float, noise_seed: int, device, z_scale=None):
    """Temporarily wrap ``adapter.sim`` for one noise setting; restore on exit.

    Yields the adapter with its simulator replaced.  The original simulator is
    restored even if an exception is raised.  Because the autograd graph is
    built during the forward call (while the wrapper is in place), gradients
    still flow through the noise when this is used inside training.
    """
    original = adapter.sim
    sim = original
    if float(p_eval) > 0.0:
        sim = StochasticPauliSimulator(sim, float(p_eval), _make_generator(device, noise_seed))
    if z_scale is not None:
        sim = RescalingSimulator(sim, float(z_scale))
    adapter.sim = sim
    try:
        yield adapter
    finally:
        adapter.sim = original


def evaluate_shock_l2(
    base, adapter, split, device, eval_batch: int, dx: float,
    p_eval: float = 0.0, noise_seed: int = 0, z_scale=None,
) -> float:
    """Shock-region relative L2 on ``split`` under one noise setting."""
    with wrapped_sim(adapter, p_eval, noise_seed, device, z_scale=z_scale):
        return float(_eval_metrics(base, adapter, split, device, eval_batch, dx)[
            "shock_relative_l2"
        ])


def evaluate_mean_r(
    base, adapter, split, device, eval_batch: int, dx: float,
    p_eval: float = 0.0, seed: int = 0, r_draws: int = R_DRAWS, z_scale=None,
) -> float:
    """Mean shock-region relative L2 over ``r_draws`` fixed-seed noise draws."""
    values = []
    for draw in range(int(r_draws)):
        noise_seed = derive_noise_seed(seed, p_eval, draw)
        values.append(
            evaluate_shock_l2(
                base, adapter, split, device, eval_batch, dx,
                p_eval=p_eval, noise_seed=noise_seed, z_scale=z_scale,
            )
        )
    return float(np.mean(values))


# ---------------------------------------------------------------------------
# Arm configurations
# ---------------------------------------------------------------------------


def primary_config(base: BaseOperator, budget: float = DEFAULT_BUDGET) -> dict:
    """Primary Addendum-1 quantum_fm configuration at ``budget``.

    Reads the actual ``(n_qubits, layers)`` chosen by ``build_feature_map_adapter``
    and reports the actual trainable parameter count and its distance from
    ``budget``.
    """
    adapter = build_feature_map_adapter("quantum_fm", base, budget=budget)
    n_qubits = int(adapter.n_qubits)
    layers = int(adapter.layers)
    params = int(trainable_parameter_count(adapter))
    return {
        "n_qubits": n_qubits,
        "layers": layers,
        "params_trainable": params,
        "budget": float(budget),
        "distance_from_budget": float(abs(params - budget)),
        "pct_from_budget": float(abs(params - budget) / budget * 100.0),
        "adapter": adapter,
    }


def a2_config(base: BaseOperator, budget: float = DEFAULT_BUDGET) -> dict:
    """Reduced-depth A2 configuration: one fewer variational layer.

    If the primary already has one layer, A2 instead removes one qubit.  The
    width (n_qubits) is otherwise kept unchanged, which for the primary
    configuration (2 qubits, 13 layers) lands within 5% of the budget.
    Returns the A2 adapter plus a report of actual parameter counts.
    """
    primary = primary_config(base, budget=budget)
    n_qubits = primary["n_qubits"]
    layers = primary["layers"]
    if layers > 1:
        a2_n_qubits = n_qubits
        a2_layers = layers - 1
        reason = "one fewer variational layer"
    else:
        a2_n_qubits = max(2, n_qubits - 1)
        a2_layers = layers
        reason = "primary has one layer; removed one qubit"

    adapter = build_feature_map_adapter(
        "quantum_fm", base, budget=None, n_qubits=a2_n_qubits, layers=a2_layers
    )
    params = int(trainable_parameter_count(adapter))
    return {
        "reason": reason,
        "primary_n_qubits": n_qubits,
        "primary_layers": layers,
        "primary_params_trainable": primary["params_trainable"],
        "a2_n_qubits": int(a2_n_qubits),
        "a2_layers": int(a2_layers),
        "a2_params_trainable": params,
        "budget": float(budget),
        "distance_from_budget": float(abs(params - budget)),
        "pct_from_budget": float(abs(params - budget) / budget * 100.0),
        "within_5pct": bool(abs(params - budget) / budget <= 0.05),
        "adapter": adapter,
    }


# ---------------------------------------------------------------------------
# A3 rescaling
# ---------------------------------------------------------------------------


def least_squares_rescaling(z_noisy, z_noiseless) -> float:
    """Least-squares scalar ``c`` mapping noisy to noiseless Z expectations.

    Solves ``min_c sum((c * z_noisy - z_noiseless)^2)`` over the supplied
    (flattened) arrays, i.e. ``c = <z_noisy, z_noiseless> / <z_noisy, z_noisy>``.
    Returns ``1.0`` when the noisy energy is zero (nothing to rescale).
    """
    z_noisy = np.asarray(z_noisy, dtype=np.float64).reshape(-1)
    z_noiseless = np.asarray(z_noiseless, dtype=np.float64).reshape(-1)
    denom = float(np.sum(z_noisy * z_noisy))
    if denom <= 0.0:
        return 1.0
    numer = float(np.sum(z_noisy * z_noiseless))
    return float(numer / denom)


def _z_expectations_on(adapter, angles, device):
    """Pauli-Z expectations for ``angles`` using the adapter's own simulator."""
    state = adapter.sim.run(angles, adapter.rotations)
    return adapter.sim.z_expectations(state).detach().cpu().numpy()


def a3_rescaling_factors(
    base, a0_adapter, val_split, device, eval_batch: int, dx: float,
    seed: int = 0, r_draws: int = R_DRAWS,
) -> dict:
    """A3 per-``p_eval`` least-squares rescaling factors on TARGET validation.

    For each ``p_eval`` the scalar is the least-squares factor mapping the
    noisy Z expectations (at ``p_eval``, averaged over ``r_draws`` draws) to
    the noiseless Z expectations, computed on the TARGET validation split only.
    Returns ``{p_eval_tag: factor}`` plus the raw per-draw arrays.
    """
    a0_adapter.eval()
    base.eval()
    u0_val, _ = _tensors(val_split, device)
    dx = float(dx)
    factors = {}
    raw = {}
    for p_eval in P_EVAL:
        z_noiseless_list = []
        z_noisy_list = []
        # Noiseless reference (p = 0): same for every p_eval; reuse across them.
        if p_eval == P_EVAL[0]:
            z_noiseless_list = []
            for start in range(0, u0_val.shape[0], int(eval_batch)):
                batch = u0_val[start : start + int(eval_batch)]
                pooled = F.adaptive_avg_pool1d(batch, a0_adapter.bins).mean(dim=1)
                angles = a0_adapter.encode(pooled)
                z = _z_expectations_on(a0_adapter, angles, device)
                z_noiseless_list.append(z)
            z_noiseless = np.concatenate(z_noiseless_list, axis=0)
        for draw in range(int(r_draws)):
            noise_seed = derive_noise_seed(seed, p_eval, draw)
            noisy_per_batch = []
            noiseless_per_batch = []
            for start in range(0, u0_val.shape[0], int(eval_batch)):
                batch = u0_val[start : start + int(eval_batch)]
                pooled = F.adaptive_avg_pool1d(batch, a0_adapter.bins).mean(dim=1)
                angles = a0_adapter.encode(pooled)
                with wrapped_sim(a0_adapter, p_eval, noise_seed, device):
                    z_noisy_b = a0_adapter.sim.z_expectations(
                        a0_adapter.sim.run(angles, a0_adapter.rotations)
                    )
                z_noiseless_b = a0_adapter.sim.z_expectations(
                    a0_adapter.sim.run(angles, a0_adapter.rotations)
                )
                noisy_per_batch.append(z_noisy_b.detach().cpu().numpy())
                noiseless_per_batch.append(z_noiseless_b.detach().cpu().numpy())
            z_noisy_list.append(np.concatenate(noisy_per_batch, axis=0))
        z_noisy = np.mean(np.stack(z_noisy_list, axis=0), axis=0) if z_noisy_list else z_noiseless
        factors[p_tag(p_eval)] = least_squares_rescaling(z_noisy, z_noiseless)
        raw[p_tag(p_eval)] = {
            "z_noisy_mean": z_noisy.tolist(),
            "z_noiseless": z_noiseless.tolist(),
        }
    return {"factors": factors, "raw": raw}


# ---------------------------------------------------------------------------
# Data / checkpoint helpers
# ---------------------------------------------------------------------------


def load_target_data(config, device):
    return load_all(
        "target",
        sizes=config.get("sizes", dict(DEFAULT_SPLIT_SIZES)),
        n=int(config.get("n", 128)),
        t_end=float(config.get("t_end", 1.0)),
        dt=float(config.get("dt", 1e-3)),
        cache_dir=config.get("cache_dir"),
    )


def record_path(out_dir: str, arm: str, seed: int) -> str:
    return os.path.join(out_dir, f"{MITIGATION_RECORD_PREFIX}{arm}_seed{int(seed)}.json")


def checkpoint_path(out_dir: str, arm: str, seed: int) -> str:
    return os.path.join(
        out_dir, DEFAULT_CHECKPOINT_SUBDIR, f"{MITIGATION_RECORD_PREFIX}{arm}_seed{int(seed)}.pt"
    )


def save_checkpoint(adapter, out_dir: str, arm: str, seed: int) -> str | None:
    """Persist the trained adapter ``state_dict``; never overwrite an existing file."""
    if adapter is None:
        return None
    path = checkpoint_path(out_dir, arm, seed)
    if os.path.exists(path):
        print(f"[skip] {path} already exists; not overwriting")
        return path
    buffer = torch.utils._torchscript  # noqa: F841 (placeholder, see below)
    del buffer
    buf = torch.ByteBuffer() if hasattr(torch, "ByteBuffer") else None
    del buf
    import io

    buffer = io.BytesIO()
    torch.save(adapter.state_dict(), buffer)
    payload = buffer.getvalue()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as handle:
        handle.write(payload)
    print(f"[write] {path} ({len(payload)} bytes)")
    return path


def load_checkpoint_into_adapter(path: str, adapter_name: str, base, device, budget: float):
    """Load a trained adapter ``state_dict`` onto a freshly built adapter."""
    import torch

    if not os.path.exists(path):
        raise FileNotFoundError(f"adapter checkpoint not found at {path}")
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    state_dict = checkpoint["state_dict"] if isinstance(checkpoint, dict) and "state_dict" in checkpoint else checkpoint
    adapter = build_feature_map_adapter(adapter_name, base, budget=budget)
    adapter.load_state_dict(state_dict)
    adapter.to(device)
    adapter.eval()
    adapter.requires_grad_(False)
    return adapter


def base_checkpoint_path(config) -> str:
    name = (
        f"base_w{int(config.get('width', DEFAULT_WIDTH))}"
        f"_m{int(config.get('modes', 12))}"
        f"_b{int(config.get('blocks', 3))}"
        f"_s{int(config.get('base_steps', 1200))}"
        f"_seed{int(config.get('base_seed', 0))}.pt"
    )
    return os.path.join(RESULTS_DIR, "checkpoints", name)


def load_frozen_base(config, device, path: str | None = None) -> BaseOperator:
    """Load the frozen base operator from its checkpoint."""
    from experiment.train import _load_checkpoint

    path = path or base_checkpoint_path(config)
    if not os.path.exists(path):
        raise FileNotFoundError(f"base checkpoint not found at {path}")
    checkpoint = _load_checkpoint(path, device)
    saved = checkpoint.get("config", {})
    base = BaseOperator(
        width=int(saved.get("width", DEFAULT_WIDTH)),
        modes=int(saved.get("modes", 12)),
        blocks=int(saved.get("blocks", 3)),
    ).to(device)
    base.load_state_dict(checkpoint["state_dict"])
    base.eval()
    base.requires_grad_(False)
    return base


def verify_base_checksum(base, device, label: str) -> str:
    """Return the base checksum and raise if it does not match the pinned value."""
    checksum = _sha256_module(base)
    if checksum != BASE_CHECKPOINT_SHA256:
        raise RuntimeError(
            f"{label}: base checksum {checksum} != pinned {BASE_CHECKPOINT_SHA256}"
        )
    return checksum


if __name__ == "__main__":
        print("noise_mitigation.py: importable module; see experiment/mitigation_run.py")
