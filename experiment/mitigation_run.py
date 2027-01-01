"""CLI driver for one Addendum 2 mitigation ``(arm, seed)``.

Runs exactly one arm for exactly one seed with the Addendum 2 settings:

* trains the arm (an equal-budget sweep over the pre-registered LR grid
  ``{1e-4, 3e-4, 1e-3, 3e-3}`` selected on TARGET validation shock-region
  relative L2; noise is injected in the training forward pass for A1a/A1b at
  ``p_train`` via ``experiment.noise_mitigation.StochasticPauliSimulator``),
* evaluates at ``p_eval`` in ``{0, 1e-3, 3e-3, 1e-2, 5e-2}`` with
  ``R = 5`` noise draws whose seeds are fixed from ``(seed, p_eval, draw)``,
* persists the trained adapter weights,
* writes one JSON record per ``(arm, seed)`` containing git SHA, config,
  torch/CUDA/Python versions, hardware and wall time,
* resumes by skipping existing records and never overwriting,
* verifies the frozen base checkpoint checksum before and after every run.

Output goes under ``results/mitigation/`` by default.  This is an engineering
driver: it never touches ``results/exp/`` and makes no claims about results.

Nothing in ``experiment/models.py`` (or any other existing file) is modified;
noise is applied by wrapping the simulator from the outside.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from datetime import datetime, timezone

import numpy as np
import torch
import torch.nn.functional as F

from experiment import REPO_ROOT, RESULTS_DIR
from experiment.data import DEFAULT_SPLIT_SIZES, load_all
from experiment.metrics import all_errors
from experiment.models import (
    DEFAULT_BUDGET,
    DEFAULT_LAYERS,
    DEFAULT_QUBITS,
    DEFAULT_WIDTH,
    BaseOperator,
    build_feature_map_adapter,
    count_parameters,
    forward_with_adapter,
    trainable_parameter_count,
)
from experiment.noise_mitigation import (
    ARMS,
    LR_GRID,
    P_EVAL,
    R_DRAWS,
    DEFAULT_BUDGET,
    DEFAULT_STEPS,
    BASE_CHECKPOINT_SHA256,
    DEFAULT_OUT_DIR,
    _reshape_feature_map,
    _tensors,
    a2_config,
    a3_rescaling_factors,
    base_checkpoint_path,
    build_arm_adapter,
    derive_noise_seed,
    evaluate_mean_r,
    evaluate_shock_l2,
    git_sha,
    gpu_name,
    hardware_info,
    load_frozen_base,
    load_target_data,
    p_tag,
    record_path,
    save_checkpoint,
    verify_base_checksum,
)
from experiment.train import _load_checkpoint, _sample_order, _sha256_module, resolve_device

LEARNING_LRS = tuple(LR_GRID)
DEFAULT_CHECKPOINT_SUBDIR = "checkpoints"


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------


def cuda_version() -> str | None:
    if torch.cuda.is_available():
        return getattr(torch.version, "cuda", None)
    return None


def _eval_metrics(base, adapter, split, device, eval_batch: int, dx: float) -> dict:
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
# Training with optional in-forward noise
# ---------------------------------------------------------------------------


def _train_one_lr(
    adapter, base, train_u0, train_uT, order, device, lr, steps, batch_size,
    p_train: float, seed: int,
) -> None:
    """Train ``adapter`` for ``steps`` with noise at ``p_train`` in the forward.

    Noise is wrapped around ``adapter.sim`` only for the forward/backward of
    each step; the original simulator is restored afterwards.  Each step uses a
    fixed noise seed derived from ``(seed, p_train, step)`` so training is
    deterministic for a fixed seed.
    """
    adapter.train()
    params = [p for p in adapter.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(params, lr=lr, weight_decay=0.0)
    for step in range(steps):
        idx = order[step].to(device)
        original_sim = adapter.sim
        sim = original_sim
        generator = None
        if float(p_train) > 0.0:
            generator = torch.Generator(device=device)
            generator.manual_seed(
                derive_noise_seed(seed, p_train, step) % (2 ** 31 - 1)
            )
            from experiment.noise_mitigation import StochasticPauliSimulator

            sim = StochasticPauliSimulator(original_sim, float(p_train), generator)
        adapter.sim = sim
        try:
            pred = forward_with_adapter(base, adapter, train_u0[idx])[:, 0, :]
            loss = F.mse_loss(pred, train_uT[idx])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        finally:
            adapter.sim = original_sim


def _sweep_lr_arm(
    arm, seed, config, base, device, data, dx, p_train: float,
):
    """Equal-budget LR sweep; returns (best_adapter, best_lr, best_val, rows)."""
    train_u0, train_uT = _tensors(data["train"], device)
    order = _sample_order(
        train_u0.shape[0], int(config["batch_size"]), int(config["steps"]), int(seed)
    )
    rows = []
    for lr in LEARNING_LRS:
        torch.manual_seed(int(seed))
        adapter = build_arm_adapter(arm, base, budget=float(config["budget"]))
        adapter.to(device)
        _train_one_lr(
            adapter, base, train_u0, train_uT, order, device,
            float(lr), int(config["steps"]), int(config["batch_size"]),
            float(p_train), int(seed),
        )
        val_score = evaluate_mean_r(
            base, adapter, data["val"], device, int(config["eval_batch"]), dx,
            p_eval=float(p_train), seed=int(seed),
        )
        rows.append(
            {"lr": float(lr), "val_score": float(val_score), "adapter": adapter}
        )
    best = min(rows, key=lambda row: row["val_score"])
    return best["adapter"], best["lr"], best["val_score"], rows


def _evaluate_test_profile(base, adapter, data, device, dx, config, seed: int,
                           z_scale=None):
    """Mean-over-R shock L2 on TARGET test at every ``p_eval``."""
    profile = {}
    for p_eval in P_EVAL:
        profile[p_tag(p_eval)] = evaluate_mean_r(
            base, adapter, data["test"], device, int(config["eval_batch"]), dx,
            p_eval=float(p_eval), seed=int(seed), z_scale=z_scale,
        )
    return profile


# ---------------------------------------------------------------------------
# Per-(arm, seed) driver
# ---------------------------------------------------------------------------


def run_arm_seed(arm: str, seed: int, config: dict, out_dir: str, device) -> dict:
    """Run one ``(arm, seed)`` and return (and write) its record."""
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}; expected one of {list(ARMS)}")

    path = record_path(out_dir, arm, seed)
    if os.path.exists(path):
        print(f"[skip] {path} already exists; not recomputing")
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)

    started_all = time.perf_counter()
    device = resolve_device(config.get("device", "auto"))
    if torch.device(device).type == "cpu" and torch.cuda.is_available():
        raise SystemExit(
            "CUDA is available but the device resolved to cpu; the training "
            "loop would still use CUDA. Use --device auto or cuda, or hide the "
            "GPU with CUDA_VISIBLE_DEVICES=''."
        )

    base = load_frozen_base(config, device)
    base_checksum_before = verify_base_checksum(base, f"before run {arm} seed {seed}")
    data = load_target_data(config, device)
    dx = 2.0 * math.pi / float(config["n"])

    full_config = dict(config)
    full_config.update(
        {
            "arm": arm,
            "seed": int(seed),
            "steps": int(config["steps"]),
            "budget": float(config["budget"]),
            "lr_grid": list(LEARNING_LRS),
            "p_eval": [float(p) for p in P_EVAL],
            "r_draws": int(R_DRAWS),
            "device": str(device),
            "out_dir": out_dir,
        }
    )

    p_train = {"A0": 0.0, "A1a": 1e-3, "A1b": 1e-2, "A2": 0.0}.get(arm, 0.0)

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
        "arm": arm,
        "seed": int(seed),
    }

    if arm == "A3":
        # A3 reuses the trained A0 weights for the same seed; it never trains
        # and never writes an A0 checkpoint.  Both the A0 record (for best_lr)
        # and the A0 checkpoint must already exist: A0 must be run first on the
        # same machine.
        a0_record_path = record_path(out_dir, "A0", seed)
        if not os.path.exists(a0_record_path):
            raise FileNotFoundError(
                f"A3 needs the A0 record for seed {seed} at {a0_record_path}; "
                "run A0 first on the same machine."
            )
        with open(a0_record_path, "r", encoding="utf-8") as handle:
            a0_record = json.load(handle)
        a0_best_lr = a0_record.get("best_lr")
        if a0_best_lr is None:
            raise ValueError(
                f"A0 record {a0_record_path} is missing best_lr; "
                "re-run A0 on the same machine."
            )

        a0_ckpt = checkpoint_path_for(out_dir, "A0", seed)
        if not os.path.exists(a0_ckpt):
            raise FileNotFoundError(
                f"A3 needs the A0 checkpoint for seed {seed} at {a0_ckpt}; "
                "run A0 first on the same machine."
            )
        from experiment.noise_mitigation import load_checkpoint_into_adapter

        a0_adapter = load_checkpoint_into_adapter(
            a0_ckpt, "quantum_fm", base, device, float(config["budget"])
        )

        factors = a3_rescaling_factors(
            base, a0_adapter, data["val"], device, int(config["eval_batch"]), dx,
            seed=int(seed),
        )
        adapter = a0_adapter
        full_config["n_qubits"] = int(a0_adapter.n_qubits)
        full_config["layers"] = int(a0_adapter.layers)
        params = count_parameters(adapter)
        profile = {}
        for p_eval in P_EVAL:
            z_scale = factors["factors"][p_tag(p_eval)]
            profile[p_tag(p_eval)] = evaluate_mean_r(
                base, adapter, data["test"], device, int(config["eval_batch"]), dx,
                p_eval=float(p_eval), seed=int(seed), z_scale=z_scale,
            )
        base_checksum_after = _sha256_module(base)
        base_unchanged = base_checksum_before == base_checksum_after
        if base_checksum_after != BASE_CHECKPOINT_SHA256:
            raise RuntimeError(
                f"base checkpoint changed during the run: {base_checksum_before} -> "
                f"{base_checksum_after}"
            )
        wall_time = time.perf_counter() - started_all
        record = dict(record_template)
        record.update(
            {
                "p_train": 0.0,
                "a0_seed": int(seed),
                "a0_best_lr": float(a0_best_lr),
                "params_trainable": int(params),
                "actual_n_qubits": int(a0_adapter.n_qubits),
                "actual_layers": int(a0_adapter.layers),
                "wall_time_s": float(wall_time),
                "step_time_s": float(wall_time / max(1, config["steps"])),
                "base_checksum_before": base_checksum_before,
                "base_checksum_after": base_checksum_after,
                "base_unchanged": bool(base_unchanged),
                "checkpoint": checkpoint_path_for(out_dir, "A0", seed),
                "rescaling_factors": factors["factors"],
                "e": profile,
            }
        )
        _write_record(out_dir, arm, seed, record)
        print(
            f"arm={arm} seed={seed} finished in {wall_time:.1f}s; "
            f"base unchanged = {base_unchanged}"
        )
        return record

    # A0 / A1a / A1b / A2: train with an LR sweep, then evaluate.
    best_adapter, best_lr, best_val, rows = _sweep_lr_arm(
        arm, seed, config, base, device, data, dx, float(p_train)
    )
    full_config["n_qubits"] = int(best_adapter.n_qubits)
    full_config["layers"] = int(best_adapter.layers)
    save_checkpoint(best_adapter, out_dir, arm, seed)
    params = trainable_parameter_count(best_adapter)
    profile = _evaluate_test_profile(
        base, best_adapter, data, device, dx, config, int(seed)
    )
    base_checksum_after = _sha256_module(base)
    base_unchanged = base_checksum_before == base_checksum_after
    if base_checksum_after != BASE_CHECKPOINT_SHA256:
        raise RuntimeError(
            f"base checkpoint changed during the run: {base_checksum_before} -> "
            f"{base_checksum_after}"
        )
    wall_time = time.perf_counter() - started_all
    record = dict(record_template)
    record.update(
        {
            "p_train": float(p_train),
            "best_lr": float(best_lr),
            "best_val_score": float(best_val),
            "params_trainable": int(params),
            "actual_n_qubits": int(best_adapter.n_qubits),
            "actual_layers": int(best_adapter.layers),
            "wall_time_s": float(wall_time),
            "step_time_s": float(wall_time / max(1, config["steps"])),
            "base_checksum_before": base_checksum_before,
            "base_checksum_after": base_checksum_after,
            "base_unchanged": bool(base_unchanged),
            "checkpoint": checkpoint_path_for(out_dir, arm, seed),
            "e": profile,
        }
    )
    _write_record(out_dir, arm, seed, record)
    print(
        f"arm={arm} seed={seed} finished in {wall_time:.1f}s; "
        f"best_lr={best_lr} best_val={best_val:.6f} base unchanged = {base_unchanged}"
    )
    return record


def checkpoint_path_for(out_dir: str, arm: str, seed: int) -> str:
    from experiment.noise_mitigation import checkpoint_path

    return checkpoint_path(out_dir, arm, seed)


def _write_record(out_dir: str, arm: str, seed: int, record: dict) -> str:
    os.makedirs(out_dir, exist_ok=True)
    path = record_path(out_dir, arm, seed)
    if os.path.exists(path):
        print(f"[skip] {path} already exists; not overwriting")
        return path
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2)
    os.replace(tmp, path)
    print(f"[write] {path}")
    return path


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_config(args) -> dict:
    return {
        "n": int(args.n),
        "t_end": float(args.t_end),
        "dt": float(args.dt),
        "sizes": dict(DEFAULT_SPLIT_SIZES),
        "steps": int(args.steps),
        "batch_size": 16,
        "lr": 1e-3,
        "weight_decay": 0.0,
        "budget": float(args.budget),
        "n_qubits": DEFAULT_QUBITS,
        "layers": DEFAULT_LAYERS,
        "safety_fraction": 0.25,
        "device": args.device if args.device else "auto",
        "eval_batch": 64,
        "width": DEFAULT_WIDTH,
        "modes": 12,
        "blocks": 3,
        "base_steps": 1200,
        "base_batch": 16,
        "base_lr": 1e-3,
        "base_seed": 0,
        "cache_dir": args.cache_dir,
        "results_dir": None,
        "subdir": "",
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--arm", choices=ARMS, required=True, help="mitigation arm to run",
    )
    parser.add_argument(
        "--seed", type=int, required=True, help="seed to run",
    )
    parser.add_argument(
        "--steps", type=int, default=DEFAULT_STEPS,
        help=f"adapter training steps (default {DEFAULT_STEPS})",
    )
    parser.add_argument(
        "--budget", type=float, default=DEFAULT_BUDGET,
        help=f"adapter trainable parameter budget (default {DEFAULT_BUDGET})",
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
        "--device", default=None, help="cpu, cuda, or auto (default auto)",
    )
    parser.add_argument(
        "--out-dir", default=DEFAULT_OUT_DIR,
        help=f"output directory for JSON records (default {DEFAULT_OUT_DIR})",
    )
    parser.add_argument(
        "--cache-dir", dest="cache_dir", default=None,
    )
    args = parser.parse_args(argv)

    config = _build_config(args)
    config["steps"] = int(args.steps)
    config["budget"] = float(args.budget)
    record = run_arm_seed(args.arm, int(args.seed), config, args.out_dir, args.device)
    return 0


if __name__ == "__main__":
    sys.exit(main())
