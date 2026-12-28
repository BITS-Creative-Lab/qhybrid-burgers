"""Diagnostic helpers for the headroom / learning-check phase (exp-headroom-1).

Extends ``experiment.train.run`` semantics with the instrumentation required by
the headroom diagnostic plan:

* per-step loss curve (already in ``run``, re-exposed here)
* gradient-norm means at steps 1 / 50 / 500
* adapter residual-output L2 norm on TARGET test data at init and at end
* zero-output / zero-gradient lock detection at init
* wall-clock and per-step timing

Nothing under ``experiment/PREREGISTRATION.md`` or ``tests/`` is modified.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import time
from dataclasses import asdict

import numpy as np
import torch
import torch.nn.functional as F

from . import CACHE_DIR, RESULTS_DIR
from .data import DEFAULT_SPLIT_SIZES, load_all
from .metrics import all_errors
from .models import (
    ALL_ADAPTERS,
    DEFAULT_BUDGET,
    DEFAULT_LAYERS,
    DEFAULT_MODES,
    DEFAULT_QUBITS,
    DEFAULT_WIDTH,
    BaseOperator,
    build_adapter,
    count_parameters,
    forward_with_adapter,
    trainable_parameter_count,
)

MATCHED_ADAPTERS = ("quantum", "quantum_ablated", "lora", "fourier", "mlp")
LEARNING_LRS = (1e-4, 3e-4, 1e-3, 3e-3)
FINETUNE_LRS = (1e-4, 3e-4, 1e-3)
FINETUNE_STEPS = 2000
GRAD_NORM_STEPS = (1, 50, 500)
LOCK_STEPS = (1, 50, 500)


def cache_dir(config):
    return config.cache_dir or CACHE_DIR


def results_dir(config):
    return config.results_dir or RESULTS_DIR


def output_dir(config, subdir=""):
    return os.path.join(results_dir(config), subdir)


def _tensors(split, device):
    u0 = torch.from_numpy(np.ascontiguousarray(split["u0"])).float().unsqueeze(1)
    uT = torch.from_numpy(np.ascontiguousarray(split["uT"])).float()
    return u0.to(device), uT.to(device)


def _eval_metrics(base, adapter, split, device, eval_batch=64, dx=None):
    u0, _ = _tensors(split, device)
    preds = []
    was_training = base.training
    base.eval()
    if adapter is not None and hasattr(adapter, "eval"):
        adapter.eval()
    with torch.no_grad():
        for start in range(0, u0.shape[0], eval_batch):
            batch = u0[start : start + eval_batch]
            preds.append(forward_with_adapter(base, adapter, batch).cpu())
    base.train(was_training)
    pred = torch.cat(preds, dim=0)[:, 0, :].numpy()
    return all_errors(pred, split["uT"], dx=dx)


def _load_data(regime, config):
    return load_all(
        regime,
        sizes=config.sizes,
        n=config.n,
        t_end=config.t_end,
        dt=config.dt,
        cache_dir=cache_dir(config),
    )


def _residual_output_l2(base, adapter, u0_test, device):
    """L2 norm of the adapter's residual output on TARGET test data.

    Computes ``|| forward_with_adapter(base, adapter, u0) - base(u0) ||_2``
    over the whole test batch, plus the value relative to ``|| base(u0) ||_2``.
    Works uniformly for conv-placement (LoRA) and feature-placement adapters.
    For ``full_finetune`` there is no separate adapter; returns ``None``.
    """
    if adapter is None:
        return None
    base.eval()
    if hasattr(adapter, "eval"):
        adapter.eval()
    with torch.no_grad():
        pred_without = base(u0_test)[:, 0, :]
        pred_with = forward_with_adapter(base, adapter, u0_test)[:, 0, :]
    residual = pred_with - pred_without
    abs_norm = float(torch.norm(residual).item())
    ref_norm = float(torch.norm(pred_without).item())
    rel_norm = abs_norm / ref_norm if ref_norm > 0.0 else float("nan")
    return {"abs": abs_norm, "relative": rel_norm}


def _total_grad_norm(params):
    """Total L2 gradient norm across all trainable parameters."""
    total = 0.0
    for p in params:
        if p.grad is not None:
            total += p.grad.data.norm(2).item() ** 2
    return math.sqrt(total)


def _detect_lock(base, adapter, model, adapter_name, train_u0_batch, train_uT_batch, device):
    """Check whether the adapter is locked at zero output with zero gradient.

    Returns a dict with:
      * zero_output_at_init: adapter residual output is (numerically) exactly zero
      * zero_gradient_at_init: all trainable grads are exactly zero after one step
      * locked_at_init: both of the above (a true lock)
      * cause: human-readable explanation when locked
    """
    result = {
        "zero_output_at_init": None,
        "zero_gradient_at_init": None,
        "locked_at_init": None,
        "cause": None,
    }

    if adapter_name == "full_finetune":
        result["cause"] = "full_finetune has no separate adapter; lock check not applicable"
        result["zero_output_at_init"] = False
        result["zero_gradient_at_init"] = False
        result["locked_at_init"] = False
        return result

    if adapter_name == "no_adapter":
        result["zero_output_at_init"] = True
        result["zero_gradient_at_init"] = True
        result["locked_at_init"] = True
        result["cause"] = "NoAdapter has zero parameters and returns zeros by construction"
        return result

    # Zero-output check: residual output on a batch of TARGET train data.
    adapter.eval()
    base.eval()
    with torch.no_grad():
        h_in = train_u0_batch.to(device)
        if hasattr(base, "features"):
            h_feat = base.features(h_in)  # [B, W, N]
        else:
            h_feat = h_in
        try:
            residual = adapter(h_feat)
        except RuntimeError:
            # Conv-placement adapter (LoRA): compare model output with/without.
            pred_without = base(h_in)[:, 0, :]
            pred_with = forward_with_adapter(base, adapter, h_in)[:, 0, :]
            residual = pred_with - pred_without
        res_norm = float(torch.norm(residual).item())
    result["zero_output_at_init"] = res_norm == 0.0

    # Zero-gradient check: one forward+backward on a train batch, inspect grads.
    model.train()
    adapter.train() if adapter is not None else None
    params = [p for p in model.parameters() if p.requires_grad]
    for p in params:
        p.grad = None
    pred = forward_with_adapter(base, adapter, train_u0_batch.to(device))[:, 0, :]
    loss = F.mse_loss(pred, train_uT_batch.to(device))
    loss.backward()
    grad_norm = _total_grad_norm(params)
    result["zero_gradient_at_init"] = grad_norm == 0.0

    result["locked_at_init"] = bool(
        result["zero_output_at_init"] and result["zero_gradient_at_init"]
    )
    if result["locked_at_init"]:
        if adapter_name == "lora":
            result["cause"] = (
                "LoRAAdapter initializes B=zeros so the initial residual delta "
                "is exactly zero; a nonzero first-step gradient means it is NOT "
                "locked (gradient flows through A into B)."
            )
        else:
            result["cause"] = (
                "Adapter produces exactly zero output and zero gradient at init; "
                "investigate initialization before training."
            )
    return result


class TrainConfig:
    """Minimal config container for headroom diagnostic runs."""

    def __init__(self, **kwargs):
        self.n = 128
        self.t_end = 1.0
        self.dt = 1e-3
        self.sizes = dict(DEFAULT_SPLIT_SIZES)
        self.cache_dir = None
        self.results_dir = None
        self.subdir = ""
        self.width = DEFAULT_WIDTH
        self.modes = DEFAULT_MODES
        self.blocks = 3
        self.base_steps = 1200
        self.base_batch = 16
        self.base_lr = 1e-3
        self.base_seed = 0
        self.steps = 500
        self.batch_size = 16
        self.lr = 1e-3
        self.weight_decay = 0.0
        self.budget = DEFAULT_BUDGET
        self.n_qubits = DEFAULT_QUBITS
        self.layers = DEFAULT_LAYERS
        self.safety_fraction = 0.25
        self.device = "auto"
        self.eval_batch = 64
        for k, v in kwargs.items():
            setattr(self, k, v)

    def resolve_device(self):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _build_trainable(adapter_name, base, config):
    if adapter_name == "full_finetune":
        model = copy.deepcopy(base)
        model.requires_grad_(True)
        return None, model
    base.requires_grad_(False)
    adapter = build_adapter(
        adapter_name,
        base,
        budget=config.budget,
        n_qubits=config.n_qubits,
        layers=config.layers,
        safety_fraction=config.safety_fraction,
    )
    return adapter, adapter


def run_instrumented(
    adapter_name: str,
    seed: int,
    config: TrainConfig,
    base: BaseOperator | None = None,
    save: bool = True,
    subdir: str = "",
) -> dict:
    """Train one adapter with full instrumentation for headroom diagnostics.

    Mirrors ``experiment.train.run`` but additionally records:
      * gradient norms at steps 1 / 50 / 500
      * adapter residual-output L2 norm at init and at end on TARGET test data
      * zero-output / zero-gradient lock status at init
    """
    device = config.resolve_device()
    base = load_base_instrumented(config, device) if base is None else base

    data = _load_data("target", config)
    train_u0, train_uT = _tensors(data["train"], device)
    test_u0, test_uT = _tensors(data["test"], device)

    torch.manual_seed(int(seed))
    adapter, model = _build_trainable(adapter_name, base, config)
    if adapter is not None:
        adapter.to(device)

    runner = model if adapter_name == "full_finetune" else base

    params = [p for p in model.parameters() if p.requires_grad]
    params_trainable = trainable_parameter_count(model)
    params_total = count_parameters(model)
    checksum_before = _sha256_module(base)
    model_checksum_before = (
        _sha256_module(model) if runner is not base else None
    )

    dx = 2 * math.pi / config.n
    order = _sample_order(train_u0.shape[0], config.batch_size, config.steps, seed)
    optimizer = (
        torch.optim.Adam(params, lr=config.lr, weight_decay=config.weight_decay)
        if params
        else None
    )

    # ---- init-time diagnostics ----
    lock_info = _detect_lock(
        base, adapter, model, adapter_name, train_u0, train_uT, device
    )
    residual_init = _residual_output_l2(
        base if adapter_name != "full_finetune" else model,
        None if adapter_name == "full_finetune" else adapter,
        test_u0,
        device,
    )

    # ---- training loop with gradient-norm sampling ----
    started = time.perf_counter()
    losses = []
    grad_norms = {}  # step -> total grad norm
    model.train()
    for step in range(config.steps):
        step_1based = step + 1
        idx = order[step].to(device)
        pred = forward_with_adapter(runner, adapter, train_u0[idx])[:, 0, :]
        loss = F.mse_loss(pred, train_uT[idx])
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if step_1based in GRAD_NORM_STEPS:
                grad_norms[str(step_1based)] = _total_grad_norm(params)
            optimizer.step()
        losses.append(float(loss.detach()))
    wall_time = time.perf_counter() - started

    # ---- end-time diagnostics ----
    checksum_after = _sha256_module(base)
    model_checksum_after = _sha256_module(model) if runner is not base else None

    model.eval()
    if adapter is not None and hasattr(adapter, "eval"):
        adapter.eval()
    residual_final = _residual_output_l2(
        base if adapter_name != "full_finetune" else model,
        None if adapter_name == "full_finetune" else adapter,
        test_u0,
        device,
    )
    metrics = _eval_metrics(runner, adapter, data["test"], device, config.eval_batch, dx)
    val_metrics = _eval_metrics(runner, adapter, data["val"], device, config.eval_batch, dx)

    head = losses[: min(5, len(losses))] if losses else [float("nan")]
    tail = losses[-min(5, len(losses)) :] if losses else [float("nan")]
    record = {
        "adapter": adapter_name,
        "seed": int(seed),
        "steps": int(config.steps),
        "batch_size": int(config.batch_size),
        "lr": float(config.lr),
        "weight_decay": float(config.weight_decay),
        "device": str(device),
        "torch_version": torch.__version__,
        "budget": float(config.budget),
        "n_qubits": int(config.n_qubits),
        "layers": int(config.layers),
        "base_params": count_parameters(base),
        "params_total": int(params_total),
        "params_trainable": int(params_trainable),
        "base_frozen": adapter_name != "full_finetune",
        "base_checksum_before": checksum_before,
        "base_checksum_after": checksum_after,
        "base_unchanged": checksum_before == checksum_after,
        "model_checksum_before": model_checksum_before,
        "model_checksum_after": model_checksum_after,
        "model_changed": (
            None
            if model_checksum_before is None
            else model_checksum_before != model_checksum_after
        ),
        "wall_time_s": wall_time,
        "step_time_s": wall_time / max(1, config.steps),
        "train_loss_first": float(np.mean(head)),
        "train_loss_last": float(np.mean(tail)),
        "train_loss_curve": losses,
        "grad_norms": dict(sorted(grad_norms.items(), key=lambda kv: int(kv[0]))),
        "grad_norm_steps": GRAD_NORM_STEPS,
        "residual_l2_init": residual_init,
        "residual_l2_final": residual_final,
        "lock_check": lock_info,
        "metrics": metrics,
        "val_metrics": val_metrics,
        "data": {
            "n": int(config.n),
            "t_end": float(config.t_end),
            "dt": float(config.dt),
            "sizes": dict(config.sizes),
        },
        "config": vars(config),
    }

    if save:
        directory = output_dir(config, subdir)
        os.makedirs(directory, exist_ok=True)
        path = os.path.join(
            directory,
            f"{adapter_name}_seed{seed}_steps{config.steps}_lr{config.lr}.json",
        )
        record_to_save = {k: v for k, v in record.items() if k != "_adapter"}
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(record_to_save, handle, indent=2)
        record["path"] = path
    record["_adapter"] = adapter
    return record


def load_base_instrumented(config: TrainConfig, device: torch.device):
    """Load the frozen base operator from its checkpoint."""
    path = base_checkpoint_path(config)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"base checkpoint not found at {path}; run pretrain_base() first"
        )
    from .train import _load_checkpoint

    checkpoint = _load_checkpoint(path, device)
    saved = checkpoint.get("config", {})
    base = BaseOperator(
        width=int(saved.get("width", config.width)),
        modes=int(saved.get("modes", config.modes)),
        blocks=int(saved.get("blocks", config.blocks)),
    ).to(device)
    base.load_state_dict(checkpoint["state_dict"])
    base.eval()
    base.requires_grad_(False)
    return base


def base_checkpoint_path(config: TrainConfig) -> str:
    name = (
        f"base_w{config.width}_m{config.modes}_b{config.blocks}"
        f"_s{config.base_steps}_seed{config.base_seed}.pt"
    )
    return os.path.join(results_dir(config), "checkpoints", name)


def _sha256_module(module: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    state = module.state_dict()
    for name in sorted(state):
        tensor = state[name].detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tuple(tensor.shape)).encode("utf-8"))
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def _sample_order(n: int, batch_size: int, steps: int, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(int(seed))
    return torch.randint(0, int(n), (int(steps), int(batch_size)), generator=generator)


def sweep_lr_instrumented(
    adapter_name: str,
    seed: int,
    config: TrainConfig,
    lrs=LEARNING_LRS,
    base: BaseOperator | None = None,
    save: bool = False,
    subdir: str = "",
) -> dict:
    """Equal-budget learning-rate sweep with instrumentation."""
    device = config.resolve_device()
    base = load_base_instrumented(config, device) if base is None else base

    rows = []
    for lr in lrs:
        candidate = TrainConfig(**vars(config))
        candidate.lr = float(lr)
        candidate.subdir = subdir
        record = run_instrumented(adapter_name, seed, candidate, base=base, save=save, subdir=subdir)
        value = record["val_metrics"]["shock_relative_l2"]
        score = float("inf") if math.isnan(value) else float(value)
        rows.append({"lr": float(lr), "score": score, "run": record})

    best = min(rows, key=lambda row: row["score"])
    best_adapter = best["run"].pop("_adapter", None)
    return {
        "best_lr": best["lr"],
        "best_score": best["score"],
        "best_adapter": best_adapter,
        "rows": rows,
    }


def run_full_finetune_sweep(
    seed: int = 0,
    config: TrainConfig | None = None,
    lrs=FINETUNE_LRS,
    steps: int = FINETUNE_STEPS,
    subdir: str = "headroom",
) -> dict:
    """Run full_finetune on TARGET for multiple LRs; return best by val shock error."""
    config = TrainConfig() if config is None else config
    config.steps = steps
    config.subdir = subdir
    return sweep_lr_instrumented("full_finetune", seed, config, lrs=lrs, save=True, subdir=subdir)


def run_learning_checks(
    seed: int = 0,
    config: TrainConfig | None = None,
    lrs=LEARNING_LRS,
    steps: int = 500,
    subdir: str = "headroom",
) -> dict:
    """Run single-seed learning checks for all matched adapters at all LRs."""
    config = TrainConfig() if config is None else config
    config.steps = steps
    config.subdir = subdir
    results = {}
    for adapter_name in MATCHED_ADAPTERS:
        sw = sweep_lr_instrumented(
            adapter_name, seed, config, lrs=lrs, save=True, subdir=subdir
        )
        results[adapter_name] = sw
    return results
