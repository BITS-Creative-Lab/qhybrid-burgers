"""Noise evaluation harness for frozen trained adapters.

This module implements the evaluation harness described in
``docs/NOISE_TEST_PLAN.md`` Section 4.  It loads the frozen base operator plus a
trained adapter checkpoint, applies one noise setting at evaluation time only
(by wrapping the adapter's statevector simulator externally), evaluates the
preregistered shock-region relative L2 metric on TARGET test via
``experiment.metrics.all_errors``, and writes one new JSON record per
``(adapter, seed, noise type, strength)`` condition.

Nothing in ``experiment/models.py``, ``experiment/real_run.py`` or
``experiment/noise_channels.py`` is modified.  Noise results are exploratory
and outside the preregistered decision rule.

Checkpoints are expected at
``results/exp/real/checkpoints/real_<adapter>_seed<seed>.pt`` (written by the
separate checkpoint-persistence task).  Until they exist the harness stops with
a clear error instead of silently substituting untrained weights.

Record files are named ``noise_<adapter>_seed<seed>_<type>_s<strength>.json``
under ``results/noise/`` and are never overwritten: existing records are
skipped so an interrupted run can be resumed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import time
from dataclasses import dataclass

import numpy as np
import torch

from experiment import REPO_ROOT
from experiment.data import DEFAULT_SPLIT_SIZES, load_all
from experiment.headroom import TrainConfig, load_base_instrumented
from experiment.metrics import all_errors
from experiment.models import (
    DEFAULT_BUDGET,
    DEFAULT_LAYERS,
    DEFAULT_QUBITS,
    build_adapter,
    count_parameters,
    forward_with_adapter,
    rx_matrix,
    ry_matrix,
    rz_matrix,
)
from experiment.noise_channels import (
    readout_bitflip,
    shot_noise_expectations,
    stochastic_depolarizing,
)
from experiment.real_run import BASE_CHECKPOINT_SHA256, cuda_version, gpu_name
from experiment.train import _sha256_module, resolve_device

# ---------------------------------------------------------------------------
# Noise matrix from docs/NOISE_TEST_PLAN.md Section 3
# ---------------------------------------------------------------------------

DEFAULT_ADAPTERS = ("quantum_fm", "quantum_ablated_fm")
DEFAULT_SEEDS = tuple(range(10))
NOISE_MATRIX = {
    "shots": (64, 256, 1024, 4096),
    "depolarizing": (0.0, 1e-3, 1e-2, 5e-2),
    "readout": (0.0, 1e-3, 1e-2, 5e-2),
}
NOISE_TYPES = tuple(NOISE_MATRIX)
BASELINE_TYPE = "baseline"

DEFAULT_OUT_DIR = os.path.join("results", "noise")
DEFAULT_CHECKPOINT_DIR = os.path.join("results", "exp", "real", "checkpoints")
CHECKPOINT_TEMPLATE = "real_{adapter}_seed{seed}.pt"


class MissingCheckpointError(FileNotFoundError):
    """Raised when an adapter checkpoint required for evaluation is missing."""


def git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True
        ).strip()
    except Exception:  # pragma: no cover - git may not be available
        return "unknown"


def hardware_info(device) -> dict:
    """Hardware description recorded in every JSON record."""
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or None,
        "cpu_count": os.cpu_count(),
        "device": str(device),
        "gpu_name": gpu_name(),
    }


# ---------------------------------------------------------------------------
# Noise configuration validation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class NoiseSpec:
    noise_type: str
    strength: float | int
    active: bool


def normalize_strength(noise_type: str, strength) -> float | int:
    """Validate and normalise a ``(noise type, strength)`` pair.

    * ``shots``: a positive integer number of shots.
    * ``depolarizing`` / ``readout``: ``p`` in ``[0, 1]``.
    * ``baseline``: noiseless reference, strength must be 0.
    """
    if noise_type not in (*NOISE_TYPES, BASELINE_TYPE):
        raise ValueError(
            f"unknown noise type {noise_type!r}; expected one of "
            f"{list(NOISE_TYPES) + [BASELINE_TYPE]}"
        )
    if isinstance(strength, bool):
        raise ValueError(f"invalid {noise_type} strength {strength!r}")
    if noise_type == "shots":
        try:
            value = float(strength)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid shots strength {strength!r}") from exc
        if not math.isfinite(value) or value < 1.0 or value != int(value):
            raise ValueError(
                f"shots must be a positive integer (>= 1), got {strength!r}"
            )
        return int(value)
    try:
        p = float(strength)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid {noise_type} strength {strength!r}") from exc
    if not math.isfinite(p) or not 0.0 <= p <= 1.0:
        raise ValueError(
            f"{noise_type} probability must be in [0, 1], got {strength!r}"
        )
    if noise_type == BASELINE_TYPE and p != 0.0:
        raise ValueError(f"baseline strength must be 0, got {strength!r}")
    return p


def validate_noise_spec(noise_type: str, strength) -> NoiseSpec:
    value = normalize_strength(noise_type, strength)
    active = noise_type == "shots" or (
        noise_type in ("depolarizing", "readout") and float(value) > 0.0
    )
    return NoiseSpec(noise_type=noise_type, strength=value, active=active)


def strength_tag(noise_type: str, strength) -> str:
    """Filename-safe, collision-free representation of a validated strength."""
    value = normalize_strength(noise_type, strength)
    if noise_type == "shots":
        return str(int(value))
    return format(float(value), ".12g")


def derive_noise_seed(seed: int, noise_type: str, strength) -> int:
    """Deterministic per-condition RNG seed derived from the condition tuple."""
    material = (
        f"{int(seed)}|{noise_type}|{strength_tag(noise_type, strength)}"
    ).encode("utf-8")
    digest = hashlib.sha256(material).digest()
    return int.from_bytes(digest[:8], "little") % (2**31 - 1)


def _make_generator(device, seed: int) -> torch.Generator:
    device = torch.device(device)
    if device.type == "cuda":
        generator = torch.Generator(device=device)
    else:
        generator = torch.Generator()
    generator.manual_seed(int(seed) % (2**31 - 1))
    return generator


# ---------------------------------------------------------------------------
# External simulator wrapper that applies noise at evaluation time
# ---------------------------------------------------------------------------


class NoisySimulator:
    """Proxy around ``StatevectorSimulator`` that injects noise externally.

    ``run`` mirrors the layer loop of ``StatevectorSimulator.run`` and applies
    ``stochastic_depolarizing`` after each rotation layer (after the CNOT ring
    when entanglement is enabled, and equally for ``entangle=False``).
    ``z_expectations`` applies readout bit-flip noise to the outcome
    probabilities and/or finite-shot sampling, reusing the sampled bitstrings
    across qubits.  With all noise strengths zero the wrapper delegates to the
    wrapped simulator directly, so strength 0 is exactly noiseless.
    """

    def __init__(self, inner, spec: NoiseSpec, generator: torch.Generator):
        self.inner = inner
        self.spec = spec
        self.generator = generator
        self.n = inner.n
        self.entangle = inner.entangle

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "inner"), name)

    def run(self, angles, rotations=None):
        if self.spec.noise_type != "depolarizing" or float(self.spec.strength) == 0.0:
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
                state = stochastic_depolarizing(
                    state, float(self.spec.strength), self.generator
                )
        return state

    def z_expectations(self, state):
        spec = self.spec
        if spec.noise_type == "readout" and float(spec.strength) == 0.0:
            return self.inner.z_expectations(state)
        if spec.noise_type not in ("shots", "readout"):
            return self.inner.z_expectations(state)

        probs = state.real ** 2 + state.imag ** 2
        signs = self.inner._signs(state.device, probs.dtype)
        if spec.noise_type == "readout":
            probs = readout_bitflip(probs, float(spec.strength), self.generator)
            return probs @ signs.t()
        return shot_noise_expectations(
            probs, signs, int(spec.strength), self.generator
        )


def evaluate_with_noise(
    base,
    adapter,
    split: dict,
    device,
    eval_batch: int,
    dx: float,
    noise_type: str,
    strength,
    noise_seed: int = 0,
) -> dict:
    """Evaluate one adapter on ``split`` with one evaluation-time noise setting.

    The noise wrapper is installed on ``adapter.sim`` only for the duration of
    the forward passes and restored afterwards.  Noise strengths are validated
    before any forward pass, so invalid values raise ``ValueError`` without
    touching the model.
    """
    spec = validate_noise_spec(noise_type, strength)
    device = torch.device(device)

    if not spec.active:
        return _eval_metrics(base, adapter, split, device, eval_batch, dx)

    if not hasattr(adapter, "sim"):
        raise TypeError(
            f"adapter {type(adapter).__name__} has no statevector simulator to apply "
            f"{spec.noise_type} noise to"
        )

    generator = _make_generator(device, noise_seed)
    original_sim = adapter.sim
    adapter.sim = NoisySimulator(original_sim, spec, generator)
    try:
        return _eval_metrics(base, adapter, split, device, eval_batch, dx)
    finally:
        adapter.sim = original_sim


def _eval_metrics(base, adapter, split: dict, device, eval_batch: int, dx: float) -> dict:
    """Forward pass over ``split`` and ``metrics.all_errors`` (TEST metric)."""
    u0 = (
        torch.from_numpy(np.ascontiguousarray(split["u0"]))
        .float()
        .unsqueeze(1)
        .to(device)
    )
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
# Checkpoints and records
# ---------------------------------------------------------------------------


def checkpoint_path(checkpoint_dir: str, adapter_name: str, seed: int) -> str:
    return os.path.join(
        checkpoint_dir,
        CHECKPOINT_TEMPLATE.format(adapter=adapter_name, seed=int(seed)),
    )


def load_adapter_checkpoint(
    path: str,
    adapter_name: str,
    base,
    device,
    budget: float = DEFAULT_BUDGET,
    safety_fraction: float = 0.25,
):
    """Load one trained adapter checkpoint onto the frozen base.

    Accepts either a bare ``state_dict`` or a checkpoint dict containing
    ``"state_dict"`` (and optionally ``"config"`` with a ``budget``).  A missing
    file raises :class:`MissingCheckpointError` with an actionable message.
    """
    if not os.path.exists(path):
        raise MissingCheckpointError(
            f"adapter checkpoint not found at {path}. The noise evaluation harness "
            "expects checkpoints written by the adapter training task at "
            "results/exp/real/checkpoints/real_<adapter>_seed<seed>.pt; "
            "refusing to run without trained weights."
        )
    try:
        checkpoint = torch.load(path, map_location=device, weights_only=True)
    except TypeError:  # older torch without ``weights_only``
        checkpoint = torch.load(path, map_location=device)
    except Exception:
        # Checkpoints may contain non-tensor metadata that older ``weights_only``
        # loaders reject; these are local, trusted artifacts.
        checkpoint = torch.load(path, map_location=device, weights_only=False)

    saved_config = {}
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
        saved_config = checkpoint.get("config") or checkpoint.get("adapter_config") or {}
    else:
        state_dict = checkpoint
    if not isinstance(state_dict, dict):
        raise ValueError(f"unrecognised adapter checkpoint format at {path}")

    def _saved(key, default):
        if isinstance(saved_config, dict):
            return saved_config.get(key, default)
        return getattr(saved_config, key, default)

    effective_budget = _saved("budget", budget)
    if effective_budget is None:
        effective_budget = budget
    effective_safety = _saved("safety_fraction", safety_fraction)
    if effective_safety is None:
        effective_safety = safety_fraction

    adapter = build_adapter(
        adapter_name,
        base,
        budget=float(effective_budget),
        n_qubits=DEFAULT_QUBITS,
        layers=DEFAULT_LAYERS,
        safety_fraction=float(effective_safety),
    )
    adapter.load_state_dict(state_dict)
    adapter.to(device)
    adapter.eval()
    adapter.requires_grad_(False)
    return adapter


def record_path(
    out_dir: str, adapter_name: str, seed: int, noise_type: str, strength
) -> str:
    tag = strength_tag(noise_type, strength)
    return os.path.join(
        out_dir,
        f"noise_{adapter_name}_seed{int(seed)}_{noise_type}_s{tag}.json",
    )


def _write_record(
    out_dir: str,
    adapter_name: str,
    seed: int,
    noise_type: str,
    strength,
    record: dict,
) -> str:
    """Write one new record atomically; skip and never overwrite existing files."""
    os.makedirs(out_dir, exist_ok=True)
    path = record_path(out_dir, adapter_name, seed, noise_type, strength)
    if os.path.exists(path):
        print(f"[skip] {path} already exists; not overwriting")
        return path
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2)
    os.replace(tmp, path)
    print(f"[write] {path}")
    return path


def preflight_checkpoints(checkpoint_dir: str, pairs) -> None:
    """Fail fast with one clear error if any required adapter checkpoint is missing."""
    seen = []
    missing = []
    for adapter_name, seed in pairs:
        key = (adapter_name, int(seed))
        if key in seen:
            continue
        seen.append(key)
        path = checkpoint_path(checkpoint_dir, adapter_name, seed)
        if not os.path.exists(path):
            missing.append(path)
    if missing:
        raise MissingCheckpointError(
            "missing adapter checkpoint(s): "
            + "; ".join(missing)
            + ". The noise evaluation harness requires trained checkpoints at "
            "results/exp/real/checkpoints/real_<adapter>_seed<seed>.pt "
            "(written by the adapter training task) before it can run."
        )


def matrix_conditions(noise_types):
    """Yield ``(noise_type, strength)`` for the plan's matrix."""
    for noise_type in noise_types:
        if noise_type not in NOISE_MATRIX:
            raise ValueError(
                f"unknown noise type {noise_type!r}; expected one of {list(NOISE_TYPES)}"
            )
        for strength in NOISE_MATRIX[noise_type]:
            yield noise_type, strength


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_config(args) -> TrainConfig:
    return TrainConfig(
        n=int(args.n),
        t_end=float(args.t_end),
        dt=float(args.dt),
        sizes=dict(DEFAULT_SPLIT_SIZES),
        steps=0,
        batch_size=16,
        lr=1e-3,
        weight_decay=0.0,
        budget=float(args.budget),
        n_qubits=DEFAULT_QUBITS,
        layers=DEFAULT_LAYERS,
        safety_fraction=0.25,
        device=args.device if args.device else "auto",
        eval_batch=int(args.eval_batch),
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--seeds", type=int, nargs="*", default=list(DEFAULT_SEEDS),
        help="seeds to evaluate (default 0..9)",
    )
    parser.add_argument(
        "--adapters", nargs="*", default=list(DEFAULT_ADAPTERS),
        help="adapters to evaluate (default: quantum_fm quantum_ablated_fm)",
    )
    parser.add_argument(
        "--noise-types", nargs="*", default=list(NOISE_TYPES),
        choices=list(NOISE_TYPES),
        help="noise types from the plan's matrix (default: all three)",
    )
    parser.add_argument(
        "--no-baseline", action="store_true",
        help="do not write the shared noiseless baseline record per (adapter, seed)",
    )
    parser.add_argument(
        "--budget", type=float, default=300.0,
        help="adapter parameter budget used when building from checkpoints (default 300)",
    )
    parser.add_argument(
        "--n", type=int, default=128, help="grid size (default 128)",
    )
    parser.add_argument(
        "--t-end", type=float, default=1.0, help="final time (default 1.0)",
    )
    parser.add_argument(
        "--dt", type=float, default=1e-3, help="time step (default 1e-3)",
    )
    parser.add_argument(
        "--eval-batch", type=int, default=64, help="evaluation batch size (default 64)",
    )
    parser.add_argument(
        "--device", default=None, help="cpu, cuda, or auto (default auto)",
    )
    parser.add_argument(
        "--out-dir", default=DEFAULT_OUT_DIR,
        help=f"output directory for JSON records (default {DEFAULT_OUT_DIR})",
    )
    parser.add_argument(
        "--checkpoint-dir", default=DEFAULT_CHECKPOINT_DIR,
        help=f"adapter checkpoint directory (default {DEFAULT_CHECKPOINT_DIR})",
    )
    args = parser.parse_args(argv)

    try:
        # Validate every strength up front (invalid strengths raise ValueError).
        for noise_type in args.noise_types:
            if noise_type not in NOISE_MATRIX:
                raise ValueError(
                    f"unknown noise type {noise_type!r}; expected one of {list(NOISE_TYPES)}"
                )
            for strength in NOISE_MATRIX[noise_type]:
                validate_noise_spec(noise_type, strength)
        validate_noise_spec(BASELINE_TYPE, 0.0)

        config = _build_config(args)
        device = resolve_device(config.device)

        # Build the full condition list: one shared baseline per (adapter, seed)
        # plus every (type, strength) in the plan's matrix.
        conditions = []
        for seed in args.seeds:
            for adapter_name in args.adapters:
                if not args.no_baseline:
                    conditions.append((adapter_name, int(seed), BASELINE_TYPE, 0.0))
                for noise_type, strength in matrix_conditions(args.noise_types):
                    conditions.append(
                        (adapter_name, int(seed), noise_type, strength)
                    )

        # Skip existing records before checking checkpoints / loading anything.
        pending = []
        for adapter_name, seed, noise_type, strength in conditions:
            path = record_path(
                args.out_dir, adapter_name, seed, noise_type, strength
            )
            if os.path.exists(path):
                print(f"[skip] {path} already exists; not recomputing")
                continue
            pending.append((adapter_name, seed, noise_type, strength))

        if not pending:
            print("all requested noise records already exist; nothing to do")
            return 0

        # Missing checkpoints stop the harness with a clear message.
        preflight_checkpoints(
            args.checkpoint_dir, [(a, s) for a, s, _nt, _st in pending]
        )

        # Load the frozen base once and pin its checksum.
        base = load_base_instrumented(config, device)
        base_checksum = _sha256_module(base)
        if base_checksum != BASE_CHECKPOINT_SHA256:
            raise RuntimeError(
                f"base checkpoint checksum {base_checksum} != pinned "
                f"{BASE_CHECKPOINT_SHA256}; refusing to run"
            )

        data = load_all(
            "target",
            sizes=config.sizes,
            n=config.n,
            t_end=config.t_end,
            dt=config.dt,
        )
        dx = 2.0 * math.pi / config.n

        full_config = dict(vars(config))
        full_config["seeds"] = [int(s) for s in args.seeds]
        full_config["adapters"] = list(args.adapters)
        full_config["noise_types"] = list(args.noise_types)
        full_config["noise_matrix"] = {
            key: list(values) for key, values in NOISE_MATRIX.items()
        }
        full_config["include_baseline"] = not args.no_baseline
        full_config["budget"] = float(args.budget)
        full_config["device"] = str(device)
        full_config["out_dir"] = args.out_dir
        full_config["checkpoint_dir"] = args.checkpoint_dir
        full_config["exploratory"] = True
        full_config["outside_decision_rule"] = True

        record_template = {
            "git_sha": git_sha(),
            "config": full_config,
            "torch_version": torch.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
            "cuda_version": cuda_version(),
            "python_version": sys.version,
            "gpu_name": gpu_name(),
            "device": str(device),
            "hardware": hardware_info(device),
            "exploratory": True,
            "outside_decision_rule": True,
        }

        adapter_cache = {}
        started_all = time.perf_counter()
        for adapter_name, seed, noise_type, strength in pending:
            key = (adapter_name, seed)
            if key not in adapter_cache:
                adapter_cache[key] = load_adapter_checkpoint(
                    checkpoint_path(args.checkpoint_dir, adapter_name, seed),
                    adapter_name,
                    base,
                    device,
                    budget=config.budget,
                )
            adapter = adapter_cache[key]

            noise_seed = derive_noise_seed(seed, noise_type, strength)
            started = time.perf_counter()
            metrics = evaluate_with_noise(
                base,
                adapter,
                data["test"],
                device,
                config.eval_batch,
                dx,
                noise_type,
                strength,
                noise_seed=noise_seed,
            )
            wall_time = time.perf_counter() - started

            record = dict(record_template)
            record.update(
                {
                    "adapter": adapter_name,
                    "seed": int(seed),
                    "seeds": [int(seed)],
                    "noise_type": noise_type,
                    "strength": normalize_strength(noise_type, strength),
                    "noise_seed": int(noise_seed),
                    "test_metrics": metrics,
                    # Same convention as real_run: "metrics" is the TEST split.
                    "metrics": metrics,
                    "wall_time_s": float(wall_time),
                    "parameter_count": int(count_parameters(adapter)),
                    "checkpoint": checkpoint_path(
                        args.checkpoint_dir, adapter_name, seed
                    ),
                    "base_checksum_before": base_checksum,
                    "base_checksum_after": _sha256_module(base),
                    "base_unchanged": True,
                }
            )
            record["base_unchanged"] = (
                record["base_checksum_before"] == record["base_checksum_after"]
            )
            _write_record(
                args.out_dir,
                adapter_name,
                seed,
                noise_type,
                strength,
                record,
            )

        base_checksum_after = _sha256_module(base)
        if base_checksum_after != BASE_CHECKPOINT_SHA256:
            raise RuntimeError(
                f"base checkpoint changed during the run: {base_checksum} -> "
                f"{base_checksum_after}"
            )
        print(
            f"noise-eval harness finished in {time.perf_counter() - started_all:.1f}s; "
            f"base unchanged = {base_checksum == base_checksum_after}"
        )
        return 0
    except MissingCheckpointError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
