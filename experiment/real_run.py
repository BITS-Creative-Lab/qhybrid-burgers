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
import io
import json
import math
import os
import platform
import subprocess
import sys
import time

import numpy as np
import torch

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
CHECKPOINT_SUBDIR = "checkpoints"
CHECKPOINT_IGNORED_SUBDIR = "ignored"
CHECKPOINT_MAX_BYTES = 5 * 1024 * 1024
WORKER = "prady-laptop"
MANIFEST_PATH = os.path.join(DEFAULT_OUT_DIR, f"checkpoints_manifest_{WORKER}.json")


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


def _checkpoint_path(out_dir: str, adapter_name: str, seed: int) -> str:
    return os.path.join(
        out_dir, CHECKPOINT_SUBDIR, f"real_{adapter_name}_seed{seed}.pt"
    )


def _ignored_checkpoint_path(out_dir: str, adapter_name: str, seed: int) -> str:
    return os.path.join(
        out_dir, CHECKPOINT_SUBDIR, CHECKPOINT_IGNORED_SUBDIR,
        f"real_{adapter_name}_seed{seed}.pt",
    )


def _sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_manifest(path: str) -> dict:
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def _write_manifest(path: str, manifest: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
    os.replace(tmp, path)


def _save_checkpoint(adapter, adapter_name: str, seed: int, out_dir: str) -> str | None:
    """Persist the trained adapter state_dict, never overwriting an existing file.

    Returns the path the weights were written to (or the existing path), or
    ``None`` when there is nothing to save. Checkpoints larger than
    ``CHECKPOINT_MAX_BYTES`` are written to the ignored subdirectory and
    recorded (file name, size, SHA-256) in the checkpoints manifest so they
    are never committed.
    """
    if adapter is None:
        return None
    state = adapter.state_dict()
    buffer = io.BytesIO()
    torch.save(state, buffer)
    size = buffer.tell()
    payload = buffer.getvalue()

    path = _checkpoint_path(out_dir, adapter_name, seed)
    if os.path.exists(path):
        print(f"[skip] {path} already exists; not overwriting")
        return path

    if size > CHECKPOINT_MAX_BYTES:
        target = _ignored_checkpoint_path(out_dir, adapter_name, seed)
        os.makedirs(os.path.dirname(target), exist_ok=True)
        with open(target, "wb") as handle:
            handle.write(payload)
        manifest = _load_manifest(MANIFEST_PATH)
        manifest[f"{adapter_name}_seed{seed}"] = {
            "file": os.path.relpath(target, REPO_ROOT),
            "size": int(size),
            "sha256": _sha256_file(target),
        }
        _write_manifest(MANIFEST_PATH, manifest)
        print(f"[write] {target} ({size} bytes > 5 MB; recorded in manifest)")
        return target

    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as handle:
        handle.write(payload)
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


def run_adapter(adapter_name, seed, config, base, device, data, out_dir=None) -> dict:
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

    # Persist the trained adapter weights for the noise tests, never
    # overwriting an existing checkpoint.  ``out_dir=None`` (e.g. unit tests
    # that do not pass an output directory) skips checkpointing.
    adapter = sw.get("best_adapter")
    if adapter is not None and out_dir is not None:
        _save_checkpoint(adapter, adapter_name, seed, out_dir)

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
            record.update(
                run_adapter(
                    adapter_name, seed, config, base, device, data, out_dir=args.out_dir
                )
            )
            _write_record(args.out_dir, adapter_name, seed, record)

    # Verify the frozen base is still intact after all runs.
    base_checksum_after = _sha256_module(base)
    if base_checksum_after != BASE_CHECKPOINT_SHA256:
        raise RuntimeError(
            f"base checkpoint changed during the run: {base_checksum} -> "
            f"{base_checksum_after}"
        )
    print(
        f"real-run driver finished in {time.perf_counter() - started_all:.1f}s; "
        f"base unchanged = {base_checksum == base_checksum_after}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
