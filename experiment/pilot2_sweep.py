r"""Extended pilot sweep for `exp-pilot-2` with an idle gate.

Runs:
  Part A - LR grid extension at budget 300, seeds 100-102, all six adapters
    (mlp_fm, fourier_fm, lora_fm, in-layer lora, quantum_fm, quantum_ablated_fm),
    extended grid {1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2}, 500 steps,
    LR selected on TARGET validation shock only, identical seeded data order.
  Part B - in-layer lora and mlp_fm at budget 1000, seeds 100-102, extended grid.
  Part C - quantum_fm variant with ~354 trainable params (budget=354, nq=2,
    layers=22, dev 0.0%, within 5%) via width/layer counts only (architecture
    type unchanged), seeds 100-102, extended grid.
  Part D - steps check: in-layer lora and quantum_fm at budget 300, seed 100
    only, 1000 steps at best LR, report whether ranking changes.

Each training runs in a subprocess at BELOW_NORMAL priority inside a Windows
Job Object (KILL_ON_JOB_CLOSE), gated by ``experiment/idle_gate.py``: it starts
only when the Windows machine is idle (user idle >= 10 min, no game process,
GPU util < 20%, free VRAM >= threshold, AC power) and is aborted if the user
becomes active mid-run.  GPU checks apply *before* a start only; a started job
is allowed to finish.  Runs whose result JSON already exists *and loads with all
required fields* are skipped (resume).

Saves every run to results/exp/pilot2/ with budget+steps in filename.  JSON
writes are atomic (temp file + rename).

Usage:
    set PYTHONPATH=<repo>
    .venv\Scripts\python.exe -m experiment.pilot2_sweep [--part A|B|C|D|all]
        [--night-window 01:00-07:00] [--no-gate]
        [--min-free-vram-mib 3000] [--free-allowlist name1,name2]
        [--dry-run]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Optional, Tuple

from experiment.headroom import TrainConfig
from experiment.train import load_base, resolve_device
from experiment.idle_gate import Gate, IDLE_THRESHOLD_SECONDS
from experiment.models import (
    build_adapter,
    count_parameters,
    BaseOperator,
)

EXTENDED_LRS = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2)
SEEDS = (100, 101, 102)
STEPS = 500
STEPS_LONG = 1000
SUBDIR = "pilot2"

SIX_ADAPTERS = (
    "mlp_fm",
    "fourier_fm",
    "lora_fm",
    "lora",
    "quantum_fm",
    "quantum_ablated_fm",
)

# Fields that must be present for a cached result JSON to count as complete.
REQUIRED_FIELDS = (
    "adapter",
    "seed",
    "steps",
    "lr",
    "metrics",
    "val_metrics",
    "params_total",
    "wall_time_s",
    "path",
)


# ---------------------------------------------------------------------------
# Path helpers
# ---------------------------------------------------------------------------


def _lr_str(lr: float) -> str:
    return "%g" % lr


def run_path(adapter_name: str, seed: int, budget: float, steps: int, lr: float,
             subdir: str = SUBDIR) -> str:
    return os.path.join(
        "results", "exp", subdir,
        "%s_seed%d_budget%d_steps%d_lr%s.json"
        % (adapter_name, seed, budget, steps, _lr_str(lr)),
    )


def run_tag(adapter_name: str, seed: int, budget: float, steps: int, lr: float,
            subdir: str = SUBDIR) -> str:
    return "%s_seed%d_budget%d_steps%d_lr%s" % (
        adapter_name, seed, budget, steps, _lr_str(lr),
    )


def _load_valid_record(out_path: str):
    """Return parsed record if the file exists and loads with required fields."""
    if not os.path.exists(out_path):
        return None
    try:
        with open(out_path, "r", encoding="utf-8") as fh:
            record = json.load(fh)
    except (json.JSONDecodeError, OSError):
        return None
    if not isinstance(record, dict) or not all(k in record for k in REQUIRED_FIELDS):
        return None
    return record


# ---------------------------------------------------------------------------
# Gated single run
# ---------------------------------------------------------------------------


def run_one_gated(
    gate: Gate,
    adapter_name: str,
    seed: int,
    budget: float,
    steps: int,
    lr: float,
    subdir: str = SUBDIR,
):
    """Run one training under the gate; return its record or None.

    Skips (resumes) if the result JSON already exists and loads with all
    required fields.  Launches the training in a below-normal-priority
    subprocess monitored by the gate.  Returns the parsed record on success
    (whether loaded from cache or freshly run), ``None`` if aborted/failed.
    """
    out_path = run_path(adapter_name, seed, budget, steps, lr, subdir)
    tag = run_tag(adapter_name, seed, budget, steps, lr, subdir)

    existing = _load_valid_record(out_path)
    if existing is not None:
        gate.log("gate: skip (complete) %s" % tag)
        return existing
    if os.path.exists(out_path):
        # File exists but is corrupt/incomplete: remove and re-run.
        try:
            os.remove(out_path)
        except OSError:
            pass
        gate.log("gate: rerun (incomplete) %s" % tag)

    cmd = [
        sys.executable, "experiment/_single_run.py",
        adapter_name, str(seed), str(budget), str(steps), str(lr),
        subdir, out_path,
    ]
    result = gate.run_gated(cmd, tag, delete_paths=[out_path])
    if result != "done":
        return None

    with open(out_path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def sweep_adapter_budget(
    gate: Gate,
    adapter_name: str,
    seed: int,
    budget: float,
    lrs,
    base,
    steps: int = STEPS,
    subdir: str = SUBDIR,
):
    """Run LR grid for one adapter at one budget under the gate.

    Returns ``(best, rows)`` where ``best`` is the best row (by validation
    shock) or ``None`` if no run completed.
    """
    rows = []
    for lr in lrs:
        record = run_one_gated(
            gate, adapter_name, seed, budget, steps, lr, subdir=subdir
        )
        if record is None:
            continue
        val_shock = record["val_metrics"]["shock_relative_l2"]
        rows.append({"lr": lr, "val_shock": val_shock, "record": record})
    if not rows:
        return None, []
    best = min(rows, key=lambda x: x["val_shock"])
    return best, rows


# ---------------------------------------------------------------------------
# Dry-run
# ---------------------------------------------------------------------------


def _planned_runs(parts):
    """Yield (adapter_name, seed, budget, steps, lr) for every run in parts."""
    planned = []
    if "A" in parts:
        for adapter_name in SIX_ADAPTERS:
            for seed in SEEDS:
                for lr in EXTENDED_LRS:
                    planned.append((adapter_name, seed, 300, STEPS, lr))
    if "B" in parts:
        for adapter_name in ("lora", "mlp_fm"):
            for seed in SEEDS:
                for lr in EXTENDED_LRS:
                    planned.append((adapter_name, seed, 1000, STEPS, lr))
    if "C" in parts:
        for seed in SEEDS:
            for lr in EXTENDED_LRS:
                planned.append(("quantum_fm", seed, 354, STEPS, lr))
    if "D" in parts:
        planned.append(("lora", 100, 300, STEPS_LONG, 0.003))
        planned.append(("quantum_fm", 100, 300, STEPS_LONG, 0.001))
    return planned


def dry_run(parts: str, subdir: str = SUBDIR):
    """Print remaining runs and current gate status without running anything."""
    from experiment.train import resolve_device
    dev = resolve_device("cuda")
    cfg = TrainConfig(device="cuda", steps=STEPS, subdir=subdir)
    import torch
    base = load_base(cfg, dev)
    print("base loaded on", dev, torch.cuda.get_device_name(0))

    gate = Gate(
        log_path=os.path.join("results", "exp", subdir, "gate.log"),
        no_gate=True,  # dry-run: just report status, don't block
    )
    ok, reason = gate.is_idle_full()
    print("\n===== DRY-RUN (no runs executed) =====")
    print("gate status: %s (%s)" % ("OK" if ok else "BLOCKED", reason))

    planned = _planned_runs(parts)
    print("planned runs: %d" % len(planned))
    remaining = 0
    for adapter_name, seed, budget, steps, lr in planned:
        out_path = run_path(adapter_name, seed, budget, steps, lr, subdir)
        rec = _load_valid_record(out_path)
        status = "skip (complete)" if rec is not None else "would run"
        if rec is None:
            remaining += 1
        print("  %-18s seed=%-3d budget=%-6d steps=%-5d lr=%-7g %s"
              % (adapter_name, seed, budget, steps, lr, status))
    print("remaining to run: %d" % remaining)
    return remaining


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_night_window(s: Optional[str]) -> Optional[Tuple[int, int]]:
    if not s:
        return None
    try:
        start_s, end_s = s.split("-")
        start_hour = int(start_s.split(":")[0])
        end_hour = int(end_s.split(":")[0])
        return start_hour, end_hour
    except Exception:
        raise argparse.ArgumentTypeError(
            "night-window must be HH:00-HH:00, got %r" % s
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--part",
        choices=["A", "B", "C", "D", "all"],
        default="all",
    )
    ap.add_argument(
        "--night-window",
        dest="night_window",
        type=_parse_night_window,
        default=None,
        help="only run during this local-hour window, e.g. 01:00-07:00",
    )
    ap.add_argument(
        "--no-gate",
        action="store_true",
        help="skip the idle gate (run immediately, for testing)",
    )
    ap.add_argument(
        "--min-free-vram-mib",
        dest="min_free_vram_mib",
        type=int,
        default=3000,
        help="minimum free GPU memory in MiB before starting a run (default 3000)",
    )
    ap.add_argument(
        "--free-allowlist",
        dest="free_allowlist",
        default="",
        help="comma-separated GPU process names exempt from the free-VRAM check "
        "(only honored inside the night window)",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="print remaining runs and gate status without running anything",
    )
    args = ap.parse_args()

    parts = set(args.part) if args.part == "all" else {args.part}

    if args.dry_run:
        dry_run(parts, subdir=SUBDIR)
        return

    from experiment.train import resolve_device

    dev = resolve_device("cuda")
    cfg = TrainConfig(device="cuda", steps=STEPS, subdir=SUBDIR)
    import torch

    base = load_base(cfg, dev)
    print("base loaded on", dev, torch.cuda.get_device_name(0))

    free_allowlist = [x.strip() for x in args.free_allowlist.split(",") if x.strip()]

    gate = Gate(
        log_path=os.path.join("results", "exp", SUBDIR, "gate.log"),
        night_window=args.night_window,
        no_gate=args.no_gate,
        min_free_vram_mib=args.min_free_vram_mib,
        free_allowlist=free_allowlist,
    )

    results = {}

    def store(part, adapter_name, budget, seed, best, rows):
        results.setdefault(part, {}).setdefault(adapter_name, {}).setdefault(
            budget, {}
        )[seed] = {"best": best, "rows": rows}

    # ---------------- Part A ----------------
    if "A" in parts:
        print("\n===== PART A: LR grid extension, budget 300, seeds 100-102, six adapters =====")
        results["A"] = {}
        for adapter_name in SIX_ADAPTERS:
            results["A"][adapter_name] = {}
            print("\n-- %s --" % adapter_name)
            for seed in SEEDS:
                best, rows = sweep_adapter_budget(
                    gate, adapter_name, seed, 300, EXTENDED_LRS, base
                )
                store("A", adapter_name, 300, seed, best, rows)
                if best is not None:
                    r = best["record"]
                    print(
                        "  seed=%d best_lr=%g test_shock=%.6f val_shock=%.6f"
                        % (seed, best["lr"], r["metrics"]["shock_relative_l2"],
                           best["val_shock"])
                    )
                else:
                    print("  seed=%d no completed run" % seed)

    # ---------------- Part B ----------------
    if "B" in parts:
        print("\n===== PART B: in-layer lora & mlp_fm, budget 1000, seeds 100-102, extended grid =====")
        results["B"] = {}
        for adapter_name in ("lora", "mlp_fm"):
            results["B"][adapter_name] = {}
            print("\n-- %s budget=1000 --" % adapter_name)
            for seed in SEEDS:
                best, rows = sweep_adapter_budget(
                    gate, adapter_name, seed, 1000, EXTENDED_LRS, base
                )
                store("B", adapter_name, 1000, seed, best, rows)
                if best is not None:
                    r = best["record"]
                    print(
                        "  seed=%d best_lr=%g test_shock=%.6f val_shock=%.6f"
                        % (seed, best["lr"], r["metrics"]["shock_relative_l2"],
                           best["val_shock"])
                    )
                else:
                    print("  seed=%d no completed run" % seed)

    # ---------------- Part C ----------------
    if "C" in parts:
        print("\n===== PART C: quantum_fm ~354 params (budget=354), seeds 100-102, extended grid =====")
        results["C"] = {}
        ad_probe = build_adapter("quantum_fm", base, budget=354)
        params354 = count_parameters(ad_probe)
        dev_pct = abs(params354 - 354) / 354 * 100
        print(
            "quantum_fm budget=354 -> params=%d dev=%.1f%% within5=%s"
            % (params354, dev_pct, dev_pct <= 5.0)
        )
        results["C"]["params354"] = params354
        results["C"]["dev354"] = dev_pct
        for seed in SEEDS:
            best, rows = sweep_adapter_budget(
                gate, "quantum_fm", seed, 354, EXTENDED_LRS, base
            )
            store("C", "quantum_fm", 354, seed, best, rows)
            if best is not None:
                r = best["record"]
                print(
                    "  seed=%d best_lr=%g test_shock=%.6f val_shock=%.6f"
                    % (seed, best["lr"], r["metrics"]["shock_relative_l2"],
                       best["val_shock"])
                )
            else:
                print("  seed=%d no completed run" % seed)

    # ---------------- Part D ----------------
    if "D" in parts:
        print("\n===== PART D: steps check, budget 300, seed 100, 1000 steps =====")
        results["D"] = {}
        best_lr_lora = 0.003
        best_lr_q = 0.001
        for adapter_name, best_lr in (("lora", best_lr_lora),
                                      ("quantum_fm", best_lr_q)):
            record = run_one_gated(
                gate, adapter_name, 100, 300, STEPS_LONG, best_lr, subdir=SUBDIR
            )
            results["D"][adapter_name] = {
                "budget": 300,
                "seed": 100,
                "steps": STEPS_LONG,
                "lr": best_lr,
                "record": record,
            }
            if record is not None:
                print(
                    "  %s seed=100 steps=%d lr=%g test_shock=%.6f val_shock=%.6f"
                    % (
                        adapter_name,
                        STEPS_LONG,
                        best_lr,
                        record["metrics"]["shock_relative_l2"],
                        record["val_metrics"]["shock_relative_l2"],
                    )
                )
            else:
                print("  %s seed=100 steps=%d no completed run" % (adapter_name, STEPS_LONG))

    # Write machine-readable summary.
    out_dir = os.path.join("results", "exp", SUBDIR)
    os.makedirs(out_dir, exist_ok=True)
    summary_path = os.path.join(out_dir, "pilot2_sweep_summary.json")
    serializable = {}
    for part, part_data in results.items():
        serializable[part] = {}
        for ad, ad_data in part_data.items():
            serializable[part][ad] = {}
            for bud, bud_data in ad_data.items():
                serializable[part][ad][str(bud)] = {}
                for seed, seed_data in bud_data.items():
                    best = seed_data["best"]
                    if best is None:
                        serializable[part][ad][str(bud)][str(seed)] = None
                        continue
                    r = best["record"]
                    serializable[part][ad][str(bud)][str(seed)] = {
                        "best_lr": best["lr"],
                        "best_val_shock": best["val_shock"],
                        "test_shock": r["metrics"]["shock_relative_l2"],
                        "test_all": r["metrics"]["relative_l2"],
                        "test_nonshock": r["metrics"]["nonshock_relative_l2"],
                        "params": r["params_total"],
                        "steps": r["steps"],
                        "wall_time_s": r["wall_time_s"],
                        "path": r["path"],
                    }
    # Part C params and Part D scalars are stored separately.
    with open(summary_path, "w", encoding="utf-8") as fh:
        json.dump(serializable, fh, indent=2)
    print("\nsummary written to %s" % summary_path)
    return results


if __name__ == "__main__":
    main()
