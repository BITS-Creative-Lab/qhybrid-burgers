"""Clean-conditions rerun of the quantum_fm timing with a Windows-tolerant guard.

Wraps :func:`experiment.benchmark_quantum_fm.measure` via
:mod:`experiment.benchmark_quantum_fm_clean` without editing either file:
each adapter is measured 3 times in a fresh subprocess, in the order

    quantum_fm, quantum_ablated_fm, quantum_ablated_fm, quantum_fm,
    quantum_fm, quantum_ablated_fm

The guard (the only part that differs from benchmark_quantum_fm_clean) tolerates
Windows display processes: it refuses only on real load --- GPU utilization above
5% in any of 5 nvidia-smi readings taken 1 second apart, used GPU memory above
1024 MiB, or a compute process (type C or C+G) other than this run's own Python
process. Display-only (type G) processes such as explorer.exe are allowed and
are recorded in the result JSON.

Usage (from the repo root):

    python -m experiment.benchmark_quantum_fm_clean2 --out results/exp/quantum_fm_clean2_<worker>.json
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

import torch

from experiment import RESULTS_DIR
import experiment.benchmark_quantum_fm_clean as clean  # same run order / measurement, not edited

ADAPTER_ORDER = clean.ADAPTER_ORDER
WARMUP_STEPS = clean.WARMUP_STEPS
TIMED_STEPS = clean.TIMED_STEPS
ADDENDUM_CHECKPOINT = clean.ADDENDUM_CHECKPOINT
DEFAULT_CHECKPOINT = clean.DEFAULT_CHECKPOINT

MEMORY_REFUSE_MIB = 1024.0
UTILIZATION_REFUSE_PERCENT = 5.0
UTILIZATION_READINGS = 5
UTILIZATION_READING_GAP_S = 1
COMPUTE_TYPES = {"C", "C+G"}
DEFAULT_WORKER = "vaibhav-laptop"


# ---------------------------------------------------------------------------
# nvidia-smi helpers
# ---------------------------------------------------------------------------

def _nvidia_smi_table() -> str:
    """Raw output of plain ``nvidia-smi`` (the only output that reports process type)."""
    completed = subprocess.run(
        ["nvidia-smi"], capture_output=True, text=True,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            "nvidia-smi failed (%d): %s" % (completed.returncode, completed.stderr.strip())
        )
    return completed.stdout


def gpu_memory_used_mib() -> float:
    return clean.gpu_memory_used_mib()


def gpu_clock_temp_util() -> dict:
    return clean.gpu_clock_temp_util()


def gpu_driver_version() -> str:
    completed = subprocess.run(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader,nounits"],
        capture_output=True, text=True,
    )
    if completed.returncode != 0:
        return None
    return completed.stdout.strip().splitlines()[0]


def gpu_processes_with_type() -> list:
    """List dicts {pid, name, type, memory} from the nvidia-smi process table.

    ``--query-compute-apps`` does not expose the process type (C / G / C+G), so
    the plain ``nvidia-smi`` table is parsed instead.
    """
    text = _nvidia_smi_table()
    procs = []
    in_section = False
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped.startswith("|"):
            in_section = False
            continue
        if "Processes:" in stripped:
            in_section = True
            continue
        if not in_section:
            continue
        cells = [c.strip() for c in stripped.strip("|").split("|")]
        if len(cells) < 2:
            continue
        tokens = cells[1].split()
        try:
            pid = int(tokens[3])
        except (IndexError, ValueError):
            continue  # header row or separator line
        procs.append({
            "pid": pid,
            "name": " ".join(tokens[5:-1]) if len(tokens) > 6 else "",
            "type": tokens[4] if len(tokens) > 4 else "",
            "memory": tokens[-1] if len(tokens) > 5 else "",
        })
    return procs


# ---------------------------------------------------------------------------
# Pre-run quiet-machine guard (Windows-tolerant)
# ---------------------------------------------------------------------------

def check_guard() -> tuple:
    """Return (ok, info).  Refuse on real load, tolerate Windows display processes.

    Refuse if:
      * GPU utilization is above UTILIZATION_REFUSE_PERCENT in any of
        UTILIZATION_READINGS nvidia-smi readings taken
        UTILIZATION_READING_GAP_S seconds apart;
      * used GPU memory is above MEMORY_REFUSE_MIB MiB;
      * any listed process has type C or C+G and is not this process's own PID.
    Type G (display-only) processes are allowed and recorded in info.
    """
    my_pid = os.getpid()
    readings = []
    for _ in range(UTILIZATION_READINGS):
        readings.append(float(gpu_clock_temp_util()["utilization_percent"]))
        time.sleep(UTILIZATION_READING_GAP_S)
    util_max = max(readings) if readings else 0.0

    mem_used = float(gpu_memory_used_mib())
    procs = gpu_processes_with_type()
    own = [p for p in procs if p["pid"] == my_pid]
    others = [p for p in procs if p["pid"] != my_pid]
    compute_others = [p for p in others if p["type"] in COMPUTE_TYPES]
    allowed = [p for p in others if p["type"] not in COMPUTE_TYPES]

    reasons = []
    if util_max > UTILIZATION_REFUSE_PERCENT:
        reasons.append(
            "gpu utilization %.0f%% above limit %.0f%%" % (util_max, UTILIZATION_REFUSE_PERCENT)
        )
    if mem_used > MEMORY_REFUSE_MIB:
        reasons.append(
            "used GPU memory %.0f MiB above limit %.0f MiB" % (mem_used, MEMORY_REFUSE_MIB)
        )
    if compute_others:
        reasons.append(
            "%d compute process(es) other than this run: %s"
            % (len(compute_others), compute_others)
        )

    info = {
        "guard_thresholds": {
            "utilization_refuse_percent": UTILIZATION_REFUSE_PERCENT,
            "utilization_readings": UTILIZATION_READINGS,
            "utilization_reading_gap_s": UTILIZATION_READING_GAP_S,
            "memory_refuse_mib": MEMORY_REFUSE_MIB,
        },
        "utilization_readings_percent": readings,
        "utilization_max_percent": util_max,
        "memory_used_mib": mem_used,
        "my_pid": my_pid,
        "gpu_processes": procs,
        "allowed_processes": allowed,
        "refused_processes": compute_others,
        "own_process": own,
        "clock_temp_util": gpu_clock_temp_util(),
        "refuse_reasons": reasons,
    }
    return (not reasons), info


# ---------------------------------------------------------------------------
# Per-run measurement (mirrors clean.py's run, with the new guard)
# ---------------------------------------------------------------------------

def _run_single(adapter_name: str, warmup: int, timed: int) -> dict:
    """One fresh-process run: guard, measure, log nvidia-smi before/after."""
    before = gpu_clock_temp_util()
    ok, info = check_guard()
    if not ok:
        return {
            "adapter": adapter_name,
            "refused": True,
            "refuse_reason": "; ".join(info["refuse_reasons"]) or "guard refused",
            "guard": info,
            "nvidia_smi_before": before,
            "nvidia_smi_after": gpu_clock_temp_util(),
        }
    cfg = clean._build_config()
    result = clean._measure_raw(adapter_name, warmup, timed, cfg)
    result["refused"] = False
    result["guard"] = info
    result["nvidia_smi_before"] = before
    result["nvidia_smi_after"] = gpu_clock_temp_util()
    return result


# ---------------------------------------------------------------------------
# Subprocess entry point: one run, prints a single JSON line to stdout
# ---------------------------------------------------------------------------

def _single(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="experiment.benchmark_quantum_fm_clean2 _single")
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
        [sys.executable, "-m", "experiment.benchmark_quantum_fm_clean2", "_single",
         adapter_name, "--warmup", str(warmup), "--timed", str(timed)],
        cwd=repo_root, env=env, capture_output=True, text=True,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            "subprocess for %s failed (%d): %s" % (adapter_name, completed.returncode, completed.stderr.strip())
        )
    return json.loads(completed.stdout.strip().splitlines()[-1])


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, help="output JSON path")
    parser.add_argument("--worker", default=DEFAULT_WORKER, help="worker name for the record")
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
        "worker": args.worker,
        "git_sha": git_sha,
        "seed": 0,
        "adapter_order": list(ADAPTER_ORDER),
        "warmup_steps": int(args.warmup),
        "timed_steps": int(args.timed),
        "memory_refuse_mib": MEMORY_REFUSE_MIB,
        "utilization_refuse_percent": UTILIZATION_REFUSE_PERCENT,
        "utilization_readings": UTILIZATION_READINGS,
        "checkpoint": ADDENDUM_CHECKPOINT,
        "gpu": {
            "name": device.name if device else None,
            "total_vram_mib": device.total_memory / 2**20 if device else None,
            "driver": gpu_driver_version(),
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
