"""Real-run driver for the pre-registered adapter experiment (part 1 of 2).

Produces one JSON record per ``(seed, adapter)`` under ``--out-dir``.  A
separate task (``experiment/analyze.py``) computes the paired bootstrap and
the decision rule; this driver only builds records and never claims a
hypothesis result.

For every seed and adapter it reuses the existing instrumented learning-rate
sweep (``experiment.headroom.sweep_lr_instrumented``) over the pre-registered
grid ``{1e-4, 3e-4, 1e-3, 3e-3}``, selects the LR on TARGET validation
shock-region relative L2 only, and reports TARGET test metrics once.  The
frozen base checkpoint ``results/exp/checkpoints/base_w44_m12_b3_s1200_seed0.pt``
is verified against its pinned sha256 before and after every adapter run.  The
``no_adapter`` reference is recorded once per seed (no training, no LR).

Output files are named ``real_<adapter>_seed<seed>.json`` and are never
overwritten: an existing file is skipped and reported, so an interrupted run
can be resumed.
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

import numpy as np
import torch
import torch.nn.functional as F

from experiment import REPO_ROOT, RESULTS_DIR
from experiment.data import DEFAULT_SPLIT_SIZES, load_all
from experiment.headroom import (
    TrainConfig,
    load_base_instrumented,
    sweep_lr_instrumented,
)
from experiment.metrics import all_errors
from experiment.models import (
    DEFAULT_BUDGET,
    DEFAULT_LAYERS,
    DEFAULT_QUBITS,
    FM_ADAPTERS,
    BaseOperator,
    build_adapter,
    count_parameters,
    forward_with_adapter,
)
from experiment.train import _sha256_module, resolve_device

LEARNING_LRS = (1e-4, 3e-4, 1e-3, 3e-3)
BASE_CHECKPOINT_SHA256 = (
    "e18705c8227f272a8c595486ae6515f5eb28cf340c7ddc912f72bd01190109a4"
)
NO_ADAPTER = "no_adapter"
DEFAULT_OUT_DIR = os.path.join(RESULTS_DIR, "real")

# Checkpoint persistence for trained adapter weights (see docs/NOISE_TEST_PLAN.md §2).
# Checkpoint files live under results/exp/real/checkpoints/ and are git-ignored (*.pt).
WORKER = "prady-laptop"
MAX_CHECKPOINT_BYTES = 5 * 1024 * 1024
CHECKPOINT_DIR = os.path.join(RESULTS_DIR, "real", "checkpoints")
MANIFEST_PATH = os.path.join(RESULTS_DIR, "real", f"checkpoints_manifest_{WORKER}.json")
_manifest_entries: list = []
_pending_checkpoint = {"adapter": None, "adapter_name": None, "seed": None}


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------


def git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True
        ).strip()
    except Exception:  # pragma: no cover - git may not be available
        return "unknown"


def gpu_name() -> str | None:
    if torch.cuda.is_available():
        return torch.cuda.get_device_name(0)
    return None


def cuda_version() -> str | None:
    if torch.cuda.is_available():
        return getattr(torch.version, "cuda", None)
    return None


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
    u0, _ = _tensors(split, device)
    preds = []
    was_training = base.training
    base.eval()
    if adapter is not None and hasattr(adapter, "eval"):
        adapter.eval()
    with torch.no_grad():
        for start in range(0, u0.shape[0], eval_batch):
            preds.append(
                forward_with_adapter(base, adapter, u0[start : start + eval_batch])
            )
    base.train(was_training)
    pred = torch.cat(preds, dim=0)[:, 0, :].cpu().numpy()
    return all_errors(pred, split["uT"], dx=dx)


# ---------------------------------------------------------------------------
# Per-run driver
# ---------------------------------------------------------------------------


def _adapter_record(
    adapter_name: str,
    seed: int,
    config: TrainConfig,
    base: BaseOperator,
    device: torch.device,
    data: dict,
    wall_time: float,
    chosen_lr: float | None,
    metrics: dict,
    val_metrics: dict,
    param_count: int,
) -> dict:
    base_checksum_before = _sha256_module(base)
    base_checksum_after = base_checksum_before
    base_unchanged = True
    if adapter_name != NO_ADAPTER:
        base_checksum_after = _sha256_module(base)
        base_unchanged = base_checksum_before == base_checksum_after
    return {
        "adapter": adapter_name,
        "seed": int(seed),
        "chosen_lr": chosen_lr,
        "val_metrics": val_metrics,
        "test_metrics": metrics,
        # Same convention as experiment.headroom records: "metrics" is the TEST split.
        # experiment/analyze.py reads metrics.shock_relative_l2.
        "metrics": metrics,
        "wall_time_s": float(wall_time),
        "parameter_count": int(param_count),
        "base_checksum_before": base_checksum_before,
        "base_checksum_after": base_checksum_after,
        "base_unchanged": bool(base_unchanged),
    }


def _record_path(out_dir: str, adapter_name: str, seed: int) -> str:
    return os.path.join(out_dir, f"real_{adapter_name}_seed{seed}.json")


def _write_record(out_dir: str, adapter_name: str, seed: int, record: dict) -> str:
    os.makedirs(out_dir, exist_ok=True)
    path = _record_path(out_dir, adapter_name, seed)
    if os.path.exists(path):
        print(f"[skip] {path} already exists; not overwriting")
        return path
    # Write to a temporary file and rename, so an interrupted run never leaves a truncated record
    # that a later resume would mistake for a finished one.
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2)
    os.replace(tmp, path)
    print(f"[write] {path}")
    return path


def _sample_order(n: int, batch_size: int, steps: int, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(int(seed))
    return torch.randint(0, int(n), (int(steps), int(batch_size)), generator=generator)


def _sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 16), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _train_adapter_at_lr(adapter_name: str, seed: int, config: TrainConfig, base: BaseOperator,
                         device: torch.device, data: dict, lr: float):
    """Train one adapter at ``lr`` and return the trained adapter.

    Mirrors ``experiment.headroom.run_instrumented`` exactly (same seed, data order,
    optimizer and loop) so the weights match the sweep's best-LR run.  This is how we
    obtain the trained adapter object to checkpoint, since ``sweep_lr_instrumented``
    returns records only.
    """
    base.requires_grad_(False)
    adapter = build_adapter(
        adapter_name, base,
        budget=config.budget,
        n_qubits=config.n_qubits,
        layers=config.layers,
        safety_fraction=config.safety_fraction,
    ).to(device)
    train_u0, train_uT = _tensors(data["train"], device)
    params = [p for p in adapter.parameters() if p.requires_grad]
    order = _sample_order(train_u0.shape[0], config.batch_size, config.steps, seed)
    optimizer = torch.optim.Adam(params, lr=float(lr), weight_decay=config.weight_decay)
    adapter.train()
    for step in range(config.steps):
        idx = order[step].to(device)
        pred = forward_with_adapter(base, adapter, train_u0[idx])[:, 0, :]
        loss = F.mse_loss(pred, train_uT[idx])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    adapter.eval()
    return adapter


def _save_checkpoint(adapter, adapter_name: str, seed: int):
    """Save ``adapter.state_dict()`` to the checkpoints dir, never overwriting.

    Returns the written path, or None if the file already existed.  Checkpoints whose
    size exceeds ``MAX_CHECKPOINT_BYTES`` are recorded in the worker manifest (they must
    not be committed; *.pt is already git-ignored).
    """
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    path = os.path.join(CHECKPOINT_DIR, f"real_{adapter_name}_seed{seed}.pt")
    if os.path.exists(path):
        return None
    state = {k: v.detach().cpu().contiguous() for k, v in adapter.state_dict().items()}
    torch.save(state, path)
    size = os.path.getsize(path)
    entry = {
        "file": os.path.basename(path),
        "size": int(size),
        "sha256": _sha256_file(path),
    }
    if size > MAX_CHECKPOINT_BYTES:
        _manifest_entries.append(entry)
    print(f"[write] {path} ({size} bytes)")
    return path


def run_no_adapter(seed, config, base, device, data) -> dict:
    started = time.perf_counter()
    dx = 2.0 * math.pi / config.n
    metrics = _eval_metrics(base, None, data["test"], device, config.eval_batch, dx)
    val_metrics = _eval_metrics(base, None, data["val"], device, config.eval_batch, dx)
    wall_time = time.perf_counter() - started
    record = _adapter_record(
        NO_ADAPTER,
        seed,
        config,
        base,
        device,
        data,
        wall_time,
        None,
        metrics,
        val_metrics,
        0,
    )
    return record


def run_adapter(adapter_name, seed, config, base, device, data) -> dict:
    sw = sweep_lr_instrumented(
        adapter_name, seed, config, lrs=LEARNING_LRS, base=base, save=False, subdir=""
    )
    chosen_lr = sw["best_lr"]
    best_run = None
    for row in sw["rows"]:
        if abs(row["lr"] - chosen_lr) < 1e-12:
            best_run = row["run"]
            break
    if best_run is None:  # pragma: no cover - best row always exists
        raise RuntimeError(f"no run record for best lr {chosen_lr} ({adapter_name})")
    wall_time = best_run["wall_time_s"]
    metrics = best_run["metrics"]
    val_metrics = best_run["val_metrics"]
    param_count = best_run["params_trainable"]
    # Retrain at the chosen LR so the trained adapter object is available to checkpoint.
    # Same seed/config/LR as the sweep's best run, so the weights match best_run exactly.
    adapter = _train_adapter_at_lr(adapter_name, seed, config, base, device, data, chosen_lr)
    _pending_checkpoint["adapter"] = adapter
    _pending_checkpoint["adapter_name"] = adapter_name
    _pending_checkpoint["seed"] = seed
    return _adapter_record(
        adapter_name,
        seed,
        config,
        base,
        device,
        data,
        wall_time,
        chosen_lr,
        metrics,
        val_metrics,
        param_count,
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_config(args) -> TrainConfig:
    return TrainConfig(
        n=128,
        t_end=1.0,
        dt=1e-3,
        sizes=dict(DEFAULT_SPLIT_SIZES),
        steps=int(args.steps),
        batch_size=16,
        lr=1e-3,
        weight_decay=0.0,
        budget=float(args.budget),
        n_qubits=DEFAULT_QUBITS,
        layers=DEFAULT_LAYERS,
        safety_fraction=0.25,
        device=args.device if args.device else "auto",
        eval_batch=64,
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--seeds", type=int, nargs="*", default=list(range(10)),
        help="seeds to run (default 0..9)",
    )
    parser.add_argument(
        "--adapters", nargs="*", default=list(FM_ADAPTERS),
        help="adapters to run (default: feature-map adapters)",
    )
    parser.add_argument(
        "--budget", type=float, default=300.0,
        help="adapter trainable parameter budget (default 300)",
    )
    parser.add_argument(
        "--steps", type=int, default=500, help="adapter training steps (default 500)",
    )
    parser.add_argument(
        "--device", default=None, help="cpu, cuda, or auto (default auto)",
    )
    parser.add_argument(
        "--out-dir", default=DEFAULT_OUT_DIR,
        help=f"output directory (default {DEFAULT_OUT_DIR})",
    )
    args = parser.parse_args(argv)

    config = _build_config(args)
    device = resolve_device(config.device)
    if torch.device(device).type == "cpu" and torch.cuda.is_available():
        # experiment.headroom's sweep picks CUDA whenever it exists and ignores config.device,
        # so a CPU-loaded base would meet CUDA inputs mid-run. Refuse instead of failing late.
        raise SystemExit(
            "CUDA is available but the device resolved to cpu; the LR sweep would still use CUDA. "
            "Use --device auto or cuda, or hide the GPU with CUDA_VISIBLE_DEVICES=''."
        )

    # Load the frozen base once and pin its checksum before any run.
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

    full_config = dict(vars(config))
    full_config["seeds"] = list(args.seeds)
    full_config["adapters"] = list(args.adapters)
    full_config["budget"] = float(args.budget)
    full_config["steps"] = int(args.steps)
    full_config["device"] = str(device)
    full_config["out_dir"] = args.out_dir

    record_template = {
        "git_sha": git_sha(),
        "config": full_config,
        "torch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_version": cuda_version(),
        "python_version": sys.version,
        "gpu_name": gpu_name(),
        "device": str(device),
    }

    started_all = time.perf_counter()
    _manifest_entries.clear()
    for seed in args.seeds:
        # no_adapter reference (recorded for every seed).
        if os.path.exists(_record_path(args.out_dir, NO_ADAPTER, seed)):
            print(f"[skip] {_record_path(args.out_dir, NO_ADAPTER, seed)} already exists; not recomputing")
        else:
            record = dict(record_template)
            record["seed"] = int(seed)
            record.update(run_no_adapter(seed, config, base, device, data))
            _write_record(args.out_dir, NO_ADAPTER, seed, record)

        for adapter_name in args.adapters:
            # Resume: decide before the expensive 4-LR sweep, not after it.
            path = _record_path(args.out_dir, adapter_name, seed)
            if os.path.exists(path):
                print(f"[skip] {path} already exists; not recomputing")
                continue
            record = dict(record_template)
            record["seed"] = int(seed)
            record.update(run_adapter(adapter_name, seed, config, base, device, data))
            _write_record(args.out_dir, adapter_name, seed, record)
            # Persist the trained adapter weights for the noise tests.
            if _pending_checkpoint["adapter"] is not None:
                _save_checkpoint(
                    _pending_checkpoint["adapter"],
                    _pending_checkpoint["adapter_name"],
                    _pending_checkpoint["seed"],
                )
                _pending_checkpoint["adapter"] = None
                _pending_checkpoint["adapter_name"] = None
                _pending_checkpoint["seed"] = None

    # Verify the frozen base is still intact after all runs.
    base_checksum_after = _sha256_module(base)
    if base_checksum_after != BASE_CHECKPOINT_SHA256:
        raise RuntimeError(
            f"base checkpoint changed during the run: {base_checksum} -> "
            f"{base_checksum_after}"
        )
    # Write the manifest of oversized checkpoints (never overwrites an existing one).
    if _manifest_entries and not os.path.exists(MANIFEST_PATH):
        os.makedirs(os.path.dirname(MANIFEST_PATH), exist_ok=True)
        with open(MANIFEST_PATH, "w", encoding="utf-8") as handle:
            json.dump({"worker": WORKER, "checkpoints": _manifest_entries}, handle, indent=2)
        print(f"[write] {MANIFEST_PATH}")
    print(
        f"real-run driver finished in {time.perf_counter() - started_all:.1f}s; "
        f"base unchanged = {base_checksum == base_checksum_after}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
