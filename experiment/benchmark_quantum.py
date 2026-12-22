"""Measure GPU memory and per-step time for the quantum adapter.

Each qubit count runs in a fresh subprocess so CUDA allocations from previous
measurements cannot leak into the peak numbers.  Usage (from the repo root):

    .venv\\Scripts\\python.exe -m experiment.benchmark_quantum
    .venv\\Scripts\\python.exe -m experiment.benchmark_quantum --n-qubits 10

With no ``--n-qubits`` the module measures 10, 12, and 14 qubits with the
pre-registered default config (real data, width 44, batch 16, 2 layers) and
writes ``results/exp/quantum_resource_sweep.json``.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import replace

import torch
import torch.nn.functional as F

from . import RESULTS_DIR
from .models import forward_with_adapter
from .train import (
    Config,
    _build_trainable,
    _load_data,
    _sample_order,
    _tensors,
    load_base,
)

DEFAULT_QUBITS = (10, 12, 14)
WARMUP_STEPS = 3
TIMED_STEPS = 15


def measure(
    n_qubits: int,
    warmup: int = WARMUP_STEPS,
    timed: int = TIMED_STEPS,
    config: Config | None = None,
) -> dict:
    """Run ``warmup + timed`` training steps of ``quantum`` and return stats."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the resource measurement")
    config = replace(Config(), n_qubits=int(n_qubits)) if config is None else replace(
        config, n_qubits=int(n_qubits)
    )
    config = replace(config, device="cuda")
    device = torch.device("cuda")
    torch.cuda.set_device(0)
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    free_before, total = torch.cuda.mem_get_info(device)

    base = load_base(config, device)
    data = _load_data("target", config)
    train_u0, train_uT = _tensors(data["train"], device)

    torch.manual_seed(0)
    adapter, model = _build_trainable("quantum", base, config)
    adapter.to(device)
    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad], lr=config.lr
    )
    order = _sample_order(
        train_u0.shape[0], config.batch_size, warmup + timed, 0
    )

    def step(i: int) -> float:
        idx = order[i].to(device)
        pred = forward_with_adapter(base, adapter, train_u0[idx])[:, 0, :]
        loss = F.mse_loss(pred, train_uT[idx])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        return float(loss.detach())

    torch.cuda.synchronize()
    free_at_run = torch.cuda.mem_get_info(device)[0]
    torch.cuda.reset_peak_memory_stats(device)
    baseline_allocated = torch.cuda.memory_allocated(device)

    for i in range(warmup):
        step(i)

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(device)
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(timed)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(timed)]
    wall_start = time.perf_counter()
    losses = []
    for j in range(timed):
        starts[j].record()
        losses.append(step(warmup + j))
        ends[j].record()
    torch.cuda.synchronize()
    wall = time.perf_counter() - wall_start
    times_ms = sorted(s.elapsed_time(e) for s, e in zip(starts, ends))

    state_bytes = config.batch_size * (1 << config.n_qubits) * 8
    result = {
        "n_qubits": int(config.n_qubits),
        "layers": int(config.layers),
        "batch_size": int(config.batch_size),
        "width": int(config.width),
        "params_total": int(sum(p.numel() for p in model.parameters())),
        "budget": float(config.budget),
        "simulator_state_bytes": state_bytes,
        "simulator_peak_estimate_bytes": int(
            state_bytes * adapter.sim.peak_factor
        ),
        "safety_fraction": float(config.safety_fraction),
        "safety_budget_bytes": int(free_at_run * config.safety_fraction),
        "free_vram_before_load_mib": free_before / 2**20,
        "free_vram_at_first_run_mib": free_at_run / 2**20,
        "total_vram_mib": total / 2**20,
        "baseline_allocated_mib": baseline_allocated / 2**20,
        "peak_allocated_mib": torch.cuda.max_memory_allocated(device) / 2**20,
        "peak_allocated_delta_mib": (
            torch.cuda.max_memory_allocated(device) - baseline_allocated
        )
        / 2**20,
        "peak_reserved_mib": torch.cuda.max_memory_reserved(device) / 2**20,
        "step_time_median_ms": times_ms[len(times_ms) // 2],
        "step_time_mean_ms": sum(times_ms) / len(times_ms),
        "step_time_min_ms": times_ms[0],
        "step_time_max_ms": times_ms[-1],
        "wall_time_per_step_ms": wall * 1000.0 / timed,
        "timed_steps": int(timed),
        "warmup_steps": int(warmup),
        "loss_first": losses[0],
        "loss_last": losses[-1],
    }
    return result


def _run_all(qubits, out_path: str) -> dict:
    env = dict(os.environ)
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env["PYTHONPATH"] = repo_root + os.pathsep + env.get("PYTHONPATH", "")
    rows = []
    for n in qubits:
        completed = subprocess.run(
            [sys.executable, "-m", "experiment.benchmark_quantum", "--n-qubits", str(n)],
            cwd=repo_root,
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        rows.append(json.loads(completed.stdout.strip().splitlines()[-1]))
    device = torch.cuda.get_device_properties(0)
    payload = {
        "gpu": device.name,
        "total_vram_mib": device.total_memory / 2**20,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "method": (
            "Each qubit count runs in a fresh subprocess on the pre-registered "
            "default config (target train split, batch 16, width 44, 2 layers, "
            "budget 5000). Peak allocated/reserved come from "
            "torch.cuda.max_memory_allocated/max_memory_reserved after resetting "
            "stats post-warmup with base and data already resident; "
            "safety_budget_bytes is 25% of free VRAM at the first simulator call. "
            "Step time includes forward, MSE loss, backward, and Adam step."
        ),
        "rows": rows,
    }
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    return payload


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-qubits", type=int, default=None)
    parser.add_argument(
        "--out",
        default=os.path.join(RESULTS_DIR, "quantum_resource_sweep.json"),
    )
    args = parser.parse_args(argv)
    if args.n_qubits is not None:
        print(json.dumps(measure(args.n_qubits)))
        return 0
    payload = _run_all(DEFAULT_QUBITS, args.out)
    for row in payload["rows"]:
        print(
            f"n_qubits={row['n_qubits']:2d} params={row['params_total']} "
            f"peak_alloc={row['peak_allocated_mib']:.1f} MiB "
            f"peak_reserved={row['peak_reserved_mib']:.1f} MiB "
            f"median_step={row['step_time_median_ms']:.1f} ms"
        )
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
