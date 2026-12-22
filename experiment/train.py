"""Training and evaluation entry points for the adapter experiment.

Two stages:

* ``pretrain_base`` trains the FNO base operator on the SOURCE regime
  (``nu = 0.1``) and stores a checkpoint.  The base is frozen afterwards for
  every adapter run (except the ``full_finetune`` reference).
* ``run`` trains a single adapter on TARGET train data with a fixed, seeded
  data order, then evaluates the three metrics on TARGET validation and test
  data and writes a JSON record into ``results/exp/``.

Every run records the parameter counts, wall time, and a SHA-256 checksum of
the base weights before and after training so that accidental updates of the
frozen base are visible in the artifacts.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import time
from dataclasses import asdict, dataclass, field, replace

import numpy as np
import torch
import torch.nn.functional as F

from . import CACHE_DIR, RESULTS_DIR
from .data import DEFAULT_SPLIT_SIZES, load_all
from .metrics import all_errors
from .models import (
    ALL_ADAPTERS,
    DEFAULT_BLOCKS,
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

RUN_ADAPTERS = ALL_ADAPTERS + ("full_finetune",)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class Config:
    """Everything a run needs, with the pre-registered defaults."""

    # data
    n: int = 128
    t_end: float = 1.0
    dt: float = 1e-3
    sizes: dict = field(default_factory=lambda: dict(DEFAULT_SPLIT_SIZES))
    cache_dir: str | None = None

    # output
    results_dir: str | None = None
    subdir: str = ""

    # base operator
    width: int = DEFAULT_WIDTH
    modes: int = DEFAULT_MODES
    blocks: int = DEFAULT_BLOCKS
    base_steps: int = 400
    base_batch: int = 16
    base_lr: float = 1e-3
    base_seed: int = 0

    # adapter training
    steps: int = 500
    batch_size: int = 16
    lr: float = 1e-3
    weight_decay: float = 0.0

    # adapter sizing / simulator
    budget: float = DEFAULT_BUDGET
    n_qubits: int = DEFAULT_QUBITS
    layers: int = DEFAULT_LAYERS
    safety_fraction: float = 0.25

    device: str = "auto"
    eval_batch: int = 64


def cache_dir(config: Config) -> str:
    return config.cache_dir or CACHE_DIR


def results_dir(config: Config) -> str:
    return config.results_dir or RESULTS_DIR


def output_dir(config: Config) -> str:
    return os.path.join(results_dir(config), config.subdir)


def resolve_device(name: str = "auto") -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------


def _sha256_module(module: torch.nn.Module) -> str:
    """Stable SHA-256 over every tensor in ``module.state_dict()``."""
    digest = hashlib.sha256()
    state = module.state_dict()
    for name in sorted(state):
        tensor = state[name].detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tuple(tensor.shape)).encode("utf-8"))
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def _sample_order(n: int, batch_size: int, steps: int, seed: int) -> torch.Tensor:
    """Index matrix ``[steps, batch_size]`` shared by every adapter for a seed."""
    generator = torch.Generator().manual_seed(int(seed))
    return torch.randint(0, int(n), (int(steps), int(batch_size)), generator=generator)


def _tensors(split: dict, device: torch.device):
    u0 = torch.from_numpy(np.ascontiguousarray(split["u0"])).float().unsqueeze(1)
    uT = torch.from_numpy(np.ascontiguousarray(split["uT"])).float()
    return u0.to(device), uT.to(device)


def _load_checkpoint(path: str, device: torch.device):
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except TypeError:  # older torch without ``weights_only``
        return torch.load(path, map_location=device)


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


def _load_data(regime: str, config: Config):
    return load_all(
        regime,
        sizes=config.sizes,
        n=config.n,
        t_end=config.t_end,
        dt=config.dt,
        cache_dir=cache_dir(config),
    )


# ---------------------------------------------------------------------------
# Stage 1: base operator pretraining
# ---------------------------------------------------------------------------


def base_checkpoint_path(config: Config) -> str:
    name = (
        f"base_w{config.width}_m{config.modes}_b{config.blocks}"
        f"_s{config.base_steps}_seed{config.base_seed}.pt"
    )
    return os.path.join(results_dir(config), "checkpoints", name)


def pretrain_base(
    config: Config | None = None,
    device: torch.device | None = None,
    force: bool = False,
) -> str:
    """Train the base on SOURCE train data and save a checkpoint; return its path."""
    config = Config() if config is None else config
    device = resolve_device(config.device) if device is None else device
    path = base_checkpoint_path(config)
    if os.path.exists(path) and not force:
        return path

    data = _load_data("source", config)
    train_u0, train_uT = _tensors(data["train"], device)
    val_u0, val_uT = _tensors(data["val"], device)

    torch.manual_seed(config.base_seed)
    base = BaseOperator(
        width=config.width, modes=config.modes, blocks=config.blocks
    ).to(device)
    optimizer = torch.optim.Adam(base.parameters(), lr=config.base_lr)
    order = _sample_order(train_u0.shape[0], config.base_batch, config.base_steps, config.base_seed)

    base.train()
    losses = []
    for step in range(config.base_steps):
        idx = order[step].to(device)
        pred = base(train_u0[idx])[:, 0, :]
        loss = F.mse_loss(pred, train_uT[idx])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))

    base.eval()
    with torch.no_grad():
        val_pred = torch.cat(
            [
                base(val_u0[i : i + config.eval_batch])
                for i in range(0, val_u0.shape[0], config.eval_batch)
            ]
        )
        val_loss = float(F.mse_loss(val_pred[:, 0, :], val_uT))
        val_metrics = all_errors(
            val_pred[:, 0, :].cpu().numpy(), data["val"]["uT"], dx=2 * math.pi / config.n
        )

    checkpoint = {
        "state_dict": base.state_dict(),
        "config": {
            "width": config.width,
            "modes": config.modes,
            "blocks": config.blocks,
            "base_steps": config.base_steps,
            "base_batch": config.base_batch,
            "base_lr": config.base_lr,
            "base_seed": config.base_seed,
            "n": config.n,
            "t_end": config.t_end,
            "dt": config.dt,
            "sizes": dict(config.sizes),
        },
        "params": count_parameters(base),
        "val_loss": val_loss,
        "val_metrics": val_metrics,
        "train_loss_first": float(np.mean(losses[: min(5, len(losses))])),
        "train_loss_last": float(np.mean(losses[-min(5, len(losses)) :])),
    }
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(checkpoint, path)
    return path


def load_base(
    config: Config | None = None,
    device: torch.device | None = None,
    path: str | None = None,
) -> BaseOperator:
    """Load the frozen base operator from its checkpoint."""
    config = Config() if config is None else config
    device = resolve_device(config.device) if device is None else device
    path = base_checkpoint_path(config) if path is None else path
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"base checkpoint not found at {path}; run pretrain_base() first"
        )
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


# ---------------------------------------------------------------------------
# Stage 2: adapter training and evaluation
# ---------------------------------------------------------------------------


def _build_trainable(adapter_name: str, base: BaseOperator, config: Config):
    """Return ``(adapter, model_with_parameters)`` for the requested adapter."""
    if adapter_name == "full_finetune":
        model = copy.deepcopy(base)
        model.requires_grad_(True)
        return None, model
    if adapter_name not in ALL_ADAPTERS:
        raise ValueError(
            f"unknown adapter {adapter_name!r}; expected one of {sorted(RUN_ADAPTERS)}"
        )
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


def run(
    adapter_name: str,
    seed: int,
    config: Config | None = None,
    base: BaseOperator | None = None,
    save: bool = True,
) -> dict:
    """Train one adapter for one seed and return (and optionally save) its record."""
    config = Config() if config is None else config
    device = resolve_device(config.device)
    base = load_base(config, device) if base is None else base

    data = _load_data("target", config)
    train_u0, train_uT = _tensors(data["train"], device)

    torch.manual_seed(int(seed))
    adapter, model = _build_trainable(adapter_name, base, config)
    if adapter is not None:
        adapter.to(device)

    # ``full_finetune`` trains a deep copy of the base, so every forward and
    # evaluation below must go through that copy; for adapters the frozen base
    # stays the runner and only the adapter receives gradients.
    runner = model if adapter_name == "full_finetune" else base

    params = [p for p in model.parameters() if p.requires_grad]
    params_trainable = trainable_parameter_count(model)
    params_total = count_parameters(model)
    checksum_before = _sha256_module(base)
    model_checksum_before = _sha256_module(model) if runner is not base else None

    order = _sample_order(train_u0.shape[0], config.batch_size, config.steps, seed)
    optimizer = (
        torch.optim.Adam(params, lr=config.lr, weight_decay=config.weight_decay)
        if params
        else None
    )

    started = time.perf_counter()
    losses = []
    for step in range(config.steps):
        idx = order[step].to(device)
        pred = forward_with_adapter(runner, adapter, train_u0[idx])[:, 0, :]
        loss = F.mse_loss(pred, train_uT[idx])
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        losses.append(float(loss.detach()))
    wall_time = time.perf_counter() - started

    checksum_after = _sha256_module(base)
    model_checksum_after = _sha256_module(model) if runner is not base else None
    dx = 2 * math.pi / config.n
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
        "metrics": metrics,
        "val_metrics": val_metrics,
        "data": {
            "n": int(config.n),
            "t_end": float(config.t_end),
            "dt": float(config.dt),
            "sizes": dict(config.sizes),
        },
        "config": asdict(config),
    }

    if save:
        directory = output_dir(config)
        os.makedirs(directory, exist_ok=True)
        path = os.path.join(directory, f"{adapter_name}_seed{seed}_steps{config.steps}.json")
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(record, handle, indent=2)
        record["path"] = path
    return record


def sweep_lr(
    adapter_name: str,
    seed: int,
    config: Config | None = None,
    lrs=(1e-4, 3e-4, 1e-3, 3e-3),
    base: BaseOperator | None = None,
    save: bool = False,
) -> dict:
    """Pre-registered equal-budget learning-rate sweep, selected on validation.

    Returns ``{"best_lr": ..., "rows": [...]}`` where rows contain the full run
    record for each candidate.  Selection uses validation shock-region
    relative L2 only, as fixed in ``PREREGISTRATION.md``.
    """
    config = Config() if config is None else config
    device = resolve_device(config.device)
    base = load_base(config, device) if base is None else base

    rows = []
    for lr in lrs:
        candidate = replace(config, lr=float(lr))
        record = run(adapter_name, seed, candidate, base=base, save=save)
        value = record["val_metrics"]["shock_relative_l2"]
        score = float("inf") if math.isnan(value) else float(value)
        rows.append({"lr": float(lr), "score": score, "run": record})

    best = min(rows, key=lambda row: row["score"])
    return {"best_lr": best["lr"], "best_score": best["score"], "rows": rows}


# ---------------------------------------------------------------------------
# Smoke runner
# ---------------------------------------------------------------------------


def smoke(
    config: Config | None = None,
    seeds=(0, 1),
    steps: int = 20,
    adapters=RUN_ADAPTERS,
    subdir: str = "smoke",
) -> list:
    """Short end-to-end run across adapters and seeds (engineering check only)."""
    config = Config() if config is None else config
    device = resolve_device(config.device)
    pretrain_base(config, device=device)
    base = load_base(config, device)

    records = []
    for adapter_name in adapters:
        for seed in seeds:
            cfg = replace(config, steps=steps, subdir=subdir)
            records.append(run(adapter_name, seed, cfg, base=base, save=True))
    return records


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _config_from_args(args) -> Config:
    config = Config()
    for name in (
        "n",
        "t_end",
        "dt",
        "results_dir",
        "subdir",
        "width",
        "modes",
        "blocks",
        "base_steps",
        "base_batch",
        "base_lr",
        "base_seed",
        "steps",
        "batch_size",
        "lr",
        "weight_decay",
        "budget",
        "n_qubits",
        "layers",
        "safety_fraction",
        "device",
        "eval_batch",
    ):
        value = getattr(args, name, None)
        if value is not None:
            setattr(config, name, value)
    if getattr(args, "cache_dir", None) is not None:
        config.cache_dir = args.cache_dir
    return config


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default=None, help="auto, cpu, or cuda")
    parser.add_argument("--results-dir", dest="results_dir", default=None)
    parser.add_argument("--cache-dir", dest="cache_dir", default=None)
    parser.add_argument("--subdir", default=None)
    subparsers = parser.add_subparsers(dest="command", required=True)

    def add_common(sub):
        sub.add_argument("--steps", type=int, default=None)
        sub.add_argument("--batch-size", dest="batch_size", type=int, default=None)
        sub.add_argument("--lr", type=float, default=None)
        sub.add_argument("--budget", type=float, default=None)
        sub.add_argument("--n-qubits", dest="n_qubits", type=int, default=None)
        sub.add_argument("--layers", type=int, default=None)
        sub.add_argument("--base-steps", dest="base_steps", type=int, default=None)

    pretrain = subparsers.add_parser("pretrain", help="train and save the base operator")
    add_common(pretrain)
    pretrain.add_argument("--force", action="store_true")

    single = subparsers.add_parser("run", help="train and evaluate one adapter")
    add_common(single)
    single.add_argument("--adapter", choices=RUN_ADAPTERS, required=True)
    single.add_argument("--seed", type=int, default=0)

    sweep = subparsers.add_parser("sweep", help="equal-budget learning-rate sweep")
    add_common(sweep)
    sweep.add_argument("--adapter", choices=RUN_ADAPTERS, required=True)
    sweep.add_argument("--seed", type=int, default=0)

    smoke_parser = subparsers.add_parser("smoke", help="short run across all adapters")
    add_common(smoke_parser)
    smoke_parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    smoke_parser.add_argument("--smoke-steps", dest="smoke_steps", type=int, default=20)
    smoke_parser.add_argument("--subdir", default="smoke")

    args = parser.parse_args(argv)
    config = _config_from_args(args)

    if args.command == "pretrain":
        path = pretrain_base(config, force=args.force)
        print(path)
    elif args.command == "run":
        record = run(args.adapter, args.seed, config)
        print(json.dumps({k: record[k] for k in ("adapter", "seed", "params_trainable", "wall_time_s", "metrics")}, indent=2))
    elif args.command == "sweep":
        result = sweep_lr(args.adapter, args.seed, config)
        print(json.dumps({"best_lr": result["best_lr"], "best_score": result["best_score"]}, indent=2))
    elif args.command == "smoke":
        records = smoke(
            config,
            seeds=tuple(args.seeds),
            steps=args.smoke_steps,
            subdir=args.subdir,
        )
        for record in records:
            print(
                f"{record['adapter']:>15s} seed={record['seed']} "
                f"params={record['params_trainable']:>7d} "
                f"step={record['step_time_s'] * 1e3:8.2f} ms "
                f"test_shock={record['metrics']['shock_relative_l2']:.4f}"
            )


if __name__ == "__main__":
    main()
