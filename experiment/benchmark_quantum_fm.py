"""Measure GPU memory and per-step time for the quantum feature-map adapters.

Each adapter runs in a fresh subprocess so CUDA allocations from previous
measurements cannot leak into the peak numbers.  Usage (from the repo root):

    .venv\\Scripts\\python.exe -m experiment.benchmark_quantum_fm
    .venv\\Scripts\\python.exe -m experiment.benchmark_quantum_fm --adapter quantum_fm
    .venv\\Scripts\\python.exe -m experiment.benchmark_quantum_fm --adapters quantum_fm quantum_ablated_fm --out results/exp/quantum_fm_resource_vaibhav-laptop.json

With no ``--adapter`` the module measures both feature-map adapters fixed by
PREREGISTRATION_ADDENDUM_1.md (budget 300, batch size 16, width 44, target
train split, n_qubits/layers from ``_quantum_fm_dims`` which caps n_qubits at 6)
and writes a single JSON payload with one row per adapter.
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

from . import RESULTS_DIR
from .models import (
    DEFAULT_WIDTH,
    _quantum_fm_dims,
    build_adapter,
    forward_with_adapter,
)

# PREREGISTRATION_ADDENDUM_1.md section 2: adapter budget is 300 trainable
# parameters.  n_qubits/layers come from _quantum_fm_dims, which caps n_qubits
# at 6 and raises layers to hit the budget.
ADDENDUM_BUDGET = 300.0
from .train import Config, _load_data, _sample_order, _tensors, load_base

DEFAULT_ADAPTERS = ("quantum_fm", "quantum_ablated_fm")
WARMUP_STEPS = 3
TIMED_STEPS = 15


def measure(
    adapter_name: str,
    warmup: int = WARMUP_STEPS,
    timed: int = TIMED_STEPS,
    config: Config | None = None,
) -> dict:
    """Run ``warmup + timed`` training steps of ``adapter_name`` and return stats."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the resource measurement")
    config = config or Config()
    budget = float(config.budget)
    width = int(config.width)
    _, n_qubits, layers = _quantum_fm_dims(budget, width)
    config = replace(
        config,
        budget=budget,
        width=width,
        n_qubits=int(n_qubits),
        layers=int(layers),
        batch_size=int(config.batch_size),
        device="cuda",
    )
    device = torch.device("cuda")
    torch.cuda.set_device(0)
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    free_before, total = torch.cuda.mem_get_info(device)

    base = load_base(config, device)
    data = _load_data("target", config)
    train_u0, train_uT = _tensors(data["train"], device)

    torch.manual_seed(0)
    adapter = build_adapter(
        adapter_name,
        base,
        budget=config.budget,
        n_qubits=config.n_qubits,
        layers=config.layers,
        safety_fraction=config.safety_fraction,
    )
    adapter.to(device)
    optimizer = torch.optim.Adam(
        [p for p in adapter.parameters() if p.requires_grad], lr=config.lr
    )
    order = _sample_order(
        train_u0.shape[0], config.batch_size, warmup + timed, 0
    )

    def step(i: int) -> float:
        idx = order[i].to(device)
        pred = forward_with_adapter(base, adapter, train_u0[idx])[:, 0, :]
        loss = torch.nn.functional.mse_loss(pred, train_uT[idx])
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
        "adapter": adapter_name,
        "n_qubits": int(config.n_qubits),
        "layers": int(config.layers),
        "batch_size": int(config.batch_size),
        "width": int(config.width),
        "params_total": int(sum(p.numel() for p in adapter.parameters())),
        "params_trainable": int(
            sum(p.numel() for p in adapter.parameters() if p.requires_grad)
        ),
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


def _run_one(adapter_name: str, warmup: int, timed: int, config: Config) -> dict:
    """Measure one adapter in a fresh subprocess and return its row."""
    _, n_qubits, layers = _quantum_fm_dims(float(config.budget), int(config.width))
    env = dict(os.environ)
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env["PYTHONPATH"] = repo_root + os.pathsep + env.get("PYTHONPATH", "")
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "experiment.benchmark_quantum_fm",
            "--adapter",
            adapter_name,
            "--warmup",
            str(warmup),
            "--timed",
            str(timed),
            "--budget",
            str(config.budget),
            "--batch-size",
            str(config.batch_size),
            "--width",
            str(config.width),
            "--n-qubits",
            str(n_qubits),
            "--layers",
            str(layers),
        ],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(completed.stdout.strip().splitlines()[-1])


def _run_all(adapters, warmup, timed, config, out_path: str) -> dict:
    device = torch.cuda.get_device_properties(0)
    rows = [_run_one(a, warmup, timed, config) for a in adapters]
    payload = {
        "gpu": device.name,
        "total_vram_mib": device.total_memory / 2**20,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "adapters": list(adapters),
        "method": (
            "Each adapter is measured in a fresh subprocess on the addendum "
            "config (target train split, batch 16, width 44, budget 300, "
            "n_qubits/layers from _quantum_fm_dims which caps n_qubits at 6 "
            "(2 qubits, 13 layers for budget 300 at width 44). Peak allocated/"
            "come from torch.cuda.max_memory_allocated/max_memory_reserved after "
            "resetting stats post-warmup with base and data already resident; "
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
    parser.add_argument(
        "--adapter",
        help="measure a single adapter and print its row as JSON to stdout",
    )
    parser.add_argument(
        "--adapters",
        nargs="*",
        default=None,
        help="adapters to measure (default: quantum_fm quantum_ablated_fm)",
    )
    parser.add_argument(
        "--out",
        default=os.path.join(RESULTS_DIR, "quantum_fm_resource.json"),
        help="output JSON payload (used when measuring multiple adapters)",
    )
    parser.add_argument("--warmup", type=int, default=WARMUP_STEPS)
    parser.add_argument("--timed", type=int, default=TIMED_STEPS)
    parser.add_argument(
        "--budget", type=float, default=ADDENDUM_BUDGET,
        help="adapter budget (addendum fixes 300)",
    )
    parser.add_argument("--batch-size", dest="batch_size", type=int, default=16)
    parser.add_argument("--width", type=int, default=DEFAULT_WIDTH)
    parser.add_argument("--n-qubits", dest="n_qubits", type=int, default=None)
    parser.add_argument("--layers", type=int, default=None)
    args = parser.parse_args(argv)

    config = Config()
    config = replace(
        config,
        budget=float(args.budget),
        width=int(args.width),
        batch_size=int(args.batch_size),
    )
    if args.n_qubits is not None:
        config = replace(config, n_qubits=int(args.n_qubits))
    if args.layers is not None:
        config = replace(config, layers=int(args.layers))

    if args.adapter is not None:
        print(json.dumps(measure(args.adapter, args.warmup, args.timed, config)))
        return 0

    adapters = tuple(args.adapters) if args.adapters else DEFAULT_ADAPTERS
    payload = _run_all(adapters, args.warmup, args.timed, config, args.out)
    for row in payload["rows"]:
        print(
            f"{row['adapter']:>22s} nq={row['n_qubits']} L={row['layers']} "
            f"params={row['params_total']} peak_alloc={row['peak_allocated_mib']:.1f} MiB "
            f"peak_reserved={row['peak_reserved_mib']:.1f} MiB "
            f"median_step={row['step_time_median_ms']:.2f} ms"
        )
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
