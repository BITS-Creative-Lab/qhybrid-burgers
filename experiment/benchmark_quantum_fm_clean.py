"""Clean-conditions rerun of the quantum_fm timing (follow-up to #81 / task #85).

Wraps :func:`experiment.benchmark_quantum_fm.measure` without editing that file:
each adapter is measured 3 times in a fresh subprocess, in the order

    quantum_fm, quantum_ablated_fm, quantum_ablated_fm, quantum_fm,
    quantum_fm, quantum_ablated_fm

Before *every* run the script queries ``nvidia-smi`` for other GPU processes
and for GPU memory used and refuses to run if another process uses the GPU or
used memory is above 300 MiB.  GPU clock, temperature and utilization are
logged from ``nvidia-smi`` before and after each run.

Per run this script reports median, 10th and 90th percentile, mean and standard
deviation of the step time.  Across the 3 repeats of an adapter it reports the
median-of-medians and the spread (max - min of the run medians as a percentage
of the median-of-medians).

Note: :func:`experiment.benchmark_quantum_fm.measure` itself only exposes the
median/mean/min/max of the timed steps, so this script captures the raw CUDA
event timings in each subprocess (using the identical step logic:
``forward_with_adapter`` + MSE + backward + Adam) in order to compute the
percentiles and standard deviation the task requires.

Usage (from the repo root):

    python -m experiment.benchmark_quantum_fm_clean --out results/exp/quantum_fm_clean_<worker>.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import subprocess
import sys
import time
from dataclasses import replace

import torch

from experiment import RESULTS_DIR
import experiment.benchmark_quantum_fm as bm  # wrapped module (not edited)
from experiment.models import (
    DEFAULT_BLOCKS,
    DEFAULT_MODES,
    DEFAULT_WIDTH,
    _quantum_fm_dims,
    build_adapter,
    forward_with_adapter,
)
from experiment.train import (
    Config,
    _load_data,
    _sample_order,
    _tensors,
    load_base,
)

ADAPTER_ORDER = (
    "quantum_fm",
    "quantum_ablated_fm",
    "quantum_ablated_fm",
    "quantum_fm",
    "quantum_fm",
    "quantum_ablated_fm",
)
WARMUP_STEPS = 20
TIMED_STEPS = 200
MEMORY_REFUSE_MIB = 300.0
ADDENDUM_CHECKPOINT = "base_w44_m12_b3_s1200_seed0.pt"
DEFAULT_CHECKPOINT = "base_w44_m12_b3_s400_seed0.pt"


# ---------------------------------------------------------------------------
# nvidia-smi helpers
# ---------------------------------------------------------------------------

def _nvidia_smi(query: str) -> str:
    completed = subprocess.run(
        ["nvidia-smi", "--query-gpu=" + query, "--format=csv,noheader,nounits"],
        capture_output=True, text=True,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            "nvidia-smi failed (%d): %s" % (completed.returncode, completed.stderr.strip())
        )
    return completed.stdout.strip()


def gpu_memory_used_mib() -> float:
    return float(_nvidia_smi("memory.used").splitlines()[0])


def gpu_clock_temp_util() -> dict:
    line = _nvidia_smi("clocks.current.sm,clocks.current.graphics,temperature.gpu,utilization.gpu").splitlines()[0]
    sm_clk, gr_clk, temp, util = (float(v) for v in line.split(","))
    return {
        "clock_sm_mhz": sm_clk,
        "clock_graphics_mhz": gr_clk,
        "temperature_c": temp,
        "utilization_percent": util,
    }


def gpu_processes() -> list:
    """List (pid, process_name) of processes nvidia-smi sees on the GPU."""
    completed = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,process_name",
         "--format=csv,noheader,nounits"],
        capture_output=True, text=True,
    )
    procs = []
    for line in completed.stdout.strip().splitlines():
        line = line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 2:
            try:
                procs.append((int(parts[0]), parts[1]))
            except ValueError:
                continue
    return procs


# ---------------------------------------------------------------------------
# Pre-run quiet-machine guard (requirement (a))
# ---------------------------------------------------------------------------

def check_machine_quiet() -> tuple:
    """Return (ok, info).  Refuse if another GPU process is present or GPU
    memory used is above MEMORY_REFUSE_MIB MiB."""
    mem_used = gpu_memory_used_mib()
    procs = gpu_processes()
    my_pid = os.getpid()
    other = [(pid, name) for (pid, name) in procs if pid != my_pid]
    ok = (len(other) == 0) and (mem_used <= MEMORY_REFUSE_MIB)
    info = {
        "memory_used_mib": mem_used,
        "other_gpu_processes": other,
        "clock_temp_util": gpu_clock_temp_util(),
    }
    return ok, info


# ---------------------------------------------------------------------------
# Per-run measurement (mirrors bm.measure's methodology but retains raw timings)
# ---------------------------------------------------------------------------

def _build_config() -> Config:
    """Addendum config: width 44 / modes 12 / blocks 3, budget 300, batch 16,
    base checkpoint base_w44_m12_b3_s1200_seed0.pt (base_steps 1200)."""
    cfg = Config()
    cfg = replace(
        cfg,
        width=DEFAULT_WIDTH,
        modes=DEFAULT_MODES,
        blocks=DEFAULT_BLOCKS,
        base_steps=1200,
        base_seed=0,
        budget=300.0,
        batch_size=16,
        lr=1e-3,
        device="cuda",
    )
    _, n_qubits, layers = _quantum_fm_dims(cfg.budget, cfg.width)
    cfg = replace(cfg, n_qubits=int(n_qubits), layers=int(layers))
    return cfg


def _measure_raw(adapter_name: str, warmup: int, timed: int, cfg: Config) -> dict:
    """Run warmup + timed steps of ``adapter_name`` in this process and return
    raw step times plus peak memory stats.  Identical step logic to
    bm.measure."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the measurement")
    device = torch.device("cuda")
    torch.cuda.set_device(0)
    torch.cuda.empty_cache()
    torch.cuda.synchronize()

    base = load_base(cfg, device)
    data = _load_data("target", cfg)
    train_u0, train_uT = _tensors(data["train"], device)

    torch.manual_seed(0)
    adapter = build_adapter(
        adapter_name, base,
        budget=cfg.budget, n_qubits=cfg.n_qubits, layers=cfg.layers,
        safety_fraction=cfg.safety_fraction,
    )
    adapter.to(device)
    optimizer = torch.optim.Adam(
        [p for p in adapter.parameters() if p.requires_grad], lr=cfg.lr
    )
    order = _sample_order(train_u0.shape[0], cfg.batch_size, warmup + timed, 0)

    def step(i: int) -> float:
        idx = order[i].to(device)
        pred = forward_with_adapter(base, adapter, train_u0[idx])[:, 0, :]
        loss = torch.nn.functional.mse_loss(pred, train_uT[idx])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        return float(loss.detach())

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(device)
    for i in range(warmup):
        step(i)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(device)

    starts = [torch.cuda.Event(enable_timing=True) for _ in range(timed)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(timed)]
    for j in range(timed):
        starts[j].record()
        step(warmup + j)
        ends[j].record()
    torch.cuda.synchronize()

    times_ms = sorted(float(s.elapsed_time(e)) for s, e in zip(starts, ends))
    n = len(times_ms)
    median = times_ms[n // 2]
    p10 = times_ms[min(n - 1, max(0, math.ceil(0.10 * n) - 1))]
    p90 = times_ms[min(n - 1, max(0, math.ceil(0.90 * n) - 1))]
    mean = sum(times_ms) / n
    std = statistics.stdev(times_ms) if n > 1 else 0.0

    return {
        "adapter": adapter_name,
        "n_qubits": int(cfg.n_qubits),
        "layers": int(cfg.layers),
        "batch_size": int(cfg.batch_size),
        "width": int(cfg.width),
        "params_trainable": int(sum(p.numel() for p in adapter.parameters() if p.requires_grad)),
        "budget": float(cfg.budget),
        "peak_allocated_mib": torch.cuda.max_memory_allocated(device) / 2**20,
        "peak_reserved_mib": torch.cuda.max_memory_reserved(device) / 2**20,
        "times_ms": times_ms,
        "step_time_median_ms": median,
        "step_time_p10_ms": p10,
        "step_time_p90_ms": p90,
        "step_time_mean_ms": mean,
        "step_time_std_ms": std,
        "timed_steps": int(timed),
        "warmup_steps": int(warmup),
    }


def _run_single(adapter_name: str, warmup: int, timed: int) -> dict:
    """One fresh-process run: guard, measure, log nvidia-smi before/after."""
    before = gpu_clock_temp_util()
    ok, info = check_machine_quiet()
    if not ok:
        return {
            "adapter": adapter_name,
            "refused": True,
            "refuse_reason": (
                "machine not quiet: %d other GPU process(es) and/or "
                "%.0f MiB GPU memory used (limit %.0f MiB)"
                % (len(info["other_gpu_processes"]), info["memory_used_mib"],
                   MEMORY_REFUSE_MIB)
            ),
            "nvidia_smi_before": before,
            "nvidia_smi_after": gpu_clock_temp_util(),
        }
    cfg = _build_config()
    result = _measure_raw(adapter_name, warmup, timed, cfg)
    result["refused"] = False
    result["nvidia_smi_before"] = before
    result["nvidia_smi_after"] = gpu_clock_temp_util()
    return result


# ---------------------------------------------------------------------------
# Subprocess entry point: one run, prints a single JSON line to stdout
# ---------------------------------------------------------------------------

def _single(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="experiment.benchmark_quantum_fm_clean _single")
    parser.add_argument("adapter")
    parser.add_argument("--warmup", type=int, default=WARMUP_STEPS)
    parser.add_argument("--timed", type=int, default=TIMED_STEPS)
    args = parser.parse_args(argv)
    result = _run_single(args.adapter, args.warmup, args.timed)
    # Drop the bulky raw times from the printed line; keep summary stats.
    result.pop("times_ms", None)
    print(json.dumps(result))
    return 0


# ---------------------------------------------------------------------------
# Orchestrator: 6 runs in fresh processes, then aggregate
# ---------------------------------------------------------------------------

def _run_one_in_subprocess(adapter_name: str, warmup: int, timed: int) -> dict:
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = dict(os.environ)
    env["PYTHONPATH"] = repo_root + os.pathsep + env.get("PYTHONPATH", "")
    completed = subprocess.run(
        [sys.executable, "-m", "experiment.benchmark_quantum_fm_clean", "_single",
         adapter_name, "--warmup", str(warmup), "--timed", str(timed)],
        cwd=repo_root, env=env, capture_output=True, text=True,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            "subprocess for %s failed (%d): %s"
            % (adapter_name, completed.returncode, completed.stderr.strip())
        )
    return json.loads(completed.stdout.strip().splitlines()[-1])


def _percentile_nearest_rank(sorted_vals, p):
    n = len(sorted_vals)
    return sorted_vals[min(n - 1, max(0, math.ceil(p / 100.0 * n) - 1))]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, help="output JSON path")
    parser.add_argument("--warmup", type=int, default=WARMUP_STEPS)
    parser.add_argument("--timed", type=int, default=TIMED_STEPS)
    args = parser.parse_args(argv)

    try:
        git_sha = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=os.path.dirname(os.path.dirname(
                os.path.abspath(__file__))), capture_output=True, text=True,
        ).stdout.strip()
    except Exception:
        git_sha = None
    t0 = time.perf_counter()

    device = torch.cuda.get_device_properties(0) if torch.cuda.is_available() else None
    payload = {
        "worker": "vaibhav-laptop",
        "git_sha": git_sha,
        "seed": 0,
        "adapter_order": list(ADAPTER_ORDER),
        "warmup_steps": int(args.warmup),
        "timed_steps": int(args.timed),
        "memory_refuse_mib": MEMORY_REFUSE_MIB,
        "checkpoint": ADDENDUM_CHECKPOINT,
        "gpu": {
            "name": device.name if device else None,
            "total_vram_mib": device.total_memory / 2**20 if device else None,
            "driver": "591.91 (nvidia-smi)",
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "python_version": sys.version,
        },
        "runs": [],
    }

    for adapter_name in ADAPTER_ORDER:
        run = _run_one_in_subprocess(adapter_name, args.warmup, args.timed)
        payload["runs"].append(run)

    # Aggregate across the 3 repeats of each adapter.
    summary = {}
    for adapter_name in ("quantum_fm", "quantum_ablated_fm"):
        medians = [
            r["step_time_median_ms"] for r in payload["runs"]
            if (not r.get("refused")) and r["adapter"] == adapter_name
        ]
        if medians:
            mm = statistics.median(medians)
            spread = (max(medians) - min(medians)) / mm * 100.0 if mm else 0.0
            summary[adapter_name] = {
                "n_repeats": len(medians),
                "median_of_medians_ms": mm,
                "spread_percent": spread,
                "spread_under_5_percent": spread < 5.0,
            }
        else:
            summary[adapter_name] = {
                "n_repeats": 0,
                "median_of_medians_ms": None,
                "spread_percent": None,
                "spread_under_5_percent": None,
            }
    payload["summary"] = summary
    payload["wall_time_s"] = time.perf_counter() - t0

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    print(json.dumps({
        "adapters": {a: s["median_of_medians_ms"] for a, s in summary.items()},
        "spread_percent": {a: s["spread_percent"] for a, s in summary.items()},
        "refused_runs": sum(1 for r in payload["runs"] if r.get("refused")),
    }))
    print("wrote %s" % args.out)
    return 0


if __name__ == "__main__":
    if sys.argv[1:] and sys.argv[1] == "_single":
        raise SystemExit(_single(sys.argv[2:]))
    raise SystemExit(main())
