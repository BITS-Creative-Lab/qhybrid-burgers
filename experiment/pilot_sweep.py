"""Pilot sweep for `exp-pilot-1`.

Runs:
  Part A - redesign completion (seed 0):
    classical fm adapters at budgets 300, 1000 (files were overwritten to 5000
    in the redesign run because the filename omitted budget)
    in-layer LoRA at budgets 300, 1000, 5000
  Part B - pilot (seeds 100, 101, 102):
    quantum_fm, quantum_ablated_fm (budget 300 only - budget 1000 is ~692s/run,
    ~4.6h for the full grid, so it is noted as not-run)
    mlp_fm, fourier_fm, lora_fm, in-layer LoRA (budgets 300, 1000)

500 steps, pre-registered 4-value LR grid, identical seeded data order,
LR selected by TARGET validation shock-region relative L2 only.

Saves every run to results/exp/pilot/ with budget in the filename so results
from different budgets never overwrite each other.

Usage:
    set PYTHONPATH=<repo>
    .venv\Scripts\python.exe -m experiment.pilot_sweep [--part A|B|all]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import defaultdict

from experiment.headroom import (
    TrainConfig,
    run_instrumented,
    sweep_lr_instrumented,
)
from experiment.models import (
    FM_ADAPTERS,
    build_adapter,
    count_parameters,
    BaseOperator,
    MATCHED_ADAPTERS,
)

LEARNING_LRS = (1e-4, 3e-4, 1e-3, 3e-3)
STEPS = 500
SUBDIR = "pilot"

QUANTUM_PILOT_BUDGETS = (300,)  # budget 1000 is ~692s/run; noted as not-run
CLASSICAL_PILOT_BUDGETS = (300, 1000)
REDESIGN_COMPLETE_BUDGETS = (300, 1000)
INLAYER_BUDGETS = (300, 1000, 5000)
PILOT_SEEDS = (100, 101, 102)
REDESIGN_SEED = 0


def _save_record(record, subdir, tag):
    directory = os.path.join("results", "exp", subdir)
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, tag + ".json")
    record2 = dict(record)
    record2["path"] = path
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(record2, fh, indent=2)
    return path


def run_one(adapter_name, seed, budget, lr, base, subdir=SUBDIR, tag=None):
    cfg = TrainConfig(steps=STEPS, subdir=subdir, budget=float(budget), lr=float(lr))
    record = run_instrumented(adapter_name, seed, cfg, base=base, save=False)
    if tag is None:
        tag = f"{adapter_name}_seed{seed}_budget{budget}_steps{STEPS}_lr{lr}"
    path = _save_record(record, subdir, tag)
    return record, path


def sweep_adapter_budget(adapter_name, seed, budget, base, subdir=SUBDIR):
    """Run the 4-value LR grid for one adapter at one budget; return best row."""
    rows = []
    for lr in LEARNING_LRS:
        record, path = run_one(adapter_name, seed, budget, lr, base, subdir=subdir)
        val_shock = record["val_metrics"]["shock_relative_l2"]
        rows.append({"lr": lr, "val_shock": val_shock, "record": record, "path": path})
    best = min(rows, key=lambda x: x["val_shock"])
    return best, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["A", "B", "all"], default="all")
    args = ap.parse_args()

    from experiment.train import load_base, resolve_device
    dev = resolve_device("cuda")
    cfg = TrainConfig(device="cuda", steps=STEPS, subdir=SUBDIR)
    base = load_base(cfg, dev)
    import torch

    def torch_cuda_name():
        return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"

    print("base loaded on", dev, torch_cuda_name())

    results = {"A": {}, "B": {}}

    # ---------------- Part A: redesign completion (seed 0) ----------------
    if args.part in ("A", "all"):
        print("\n===== PART A: redesign completion (seed 0) =====")
        # classical fm at budgets 300, 1000
        for adapter_name in ("mlp_fm", "fourier_fm", "lora_fm"):
            results["A"][adapter_name] = {}
            for budget in REDESIGN_COMPLETE_BUDGETS:
                best, rows = sweep_adapter_budget(adapter_name, REDESIGN_SEED, budget, base)
                r = best["record"]
                print(
                    f"  {adapter_name} budget={budget} params={r['params_total']} "
                    f"best_lr={best['lr']} test_shock={best['record']['metrics']['shock_relative_l2']:.6f}"
                )
                results["A"][adapter_name][budget] = {"best": best, "rows": rows}
        # in-layer LoRA at budgets 300, 1000, 5000
        results["A"]["lora"] = {}
        for budget in INLAYER_BUDGETS:
            best, rows = sweep_adapter_budget("lora", REDESIGN_SEED, budget, base)
            r = best["record"]
            params = count_parameters(build_adapter("lora", base, budget=budget))
            dev = abs(params - budget) / budget * 100
            print(
                f"  lora (in-layer) budget={budget} params={params} dev={dev:.1f}% "
                f"best_lr={best['lr']} test_shock={best['record']['metrics']['shock_relative_l2']:.6f}"
            )
            results["A"]["lora"][budget] = {
                "best": best,
                "rows": rows,
                "params": params,
                "dev": dev,
            }

    # ---------------- Part B: pilot (seeds 100, 101, 102) ----------------
    if args.part in ("B", "all"):
        print("\n===== PART B: pilot (seeds 100, 101, 102) =====")
        # adapters and their pilot budgets
        pilot_plan = {
            "mlp_fm": CLASSICAL_PILOT_BUDGETS,
            "fourier_fm": CLASSICAL_PILOT_BUDGETS,
            "lora_fm": CLASSICAL_PILOT_BUDGETS,
            "lora": CLASSICAL_PILOT_BUDGETS,
            "quantum_fm": QUANTUM_PILOT_BUDGETS,
            "quantum_ablated_fm": QUANTUM_PILOT_BUDGETS,
        }
        results["B"] = {}
        for adapter_name, budgets in pilot_plan.items():
            results["B"][adapter_name] = {}
            for budget in budgets:
                per_seed = []
                for seed in PILOT_SEEDS:
                    best, rows = sweep_adapter_budget(adapter_name, seed, budget, base)
                    r = best["record"]
                    per_seed.append(
                        {
                            "seed": seed,
                            "lr": best["lr"],
                            "val_shock": best["val_shock"],
                            "test_shock": r["metrics"]["shock_relative_l2"],
                            "test_all": r["metrics"]["relative_l2"],
                            "test_nonshock": r["metrics"]["nonshock_relative_l2"],
                            "step_time_s": r["step_time_s"],
                            "wall_time_s": r["wall_time_s"],
                        }
                    )
                results["B"][adapter_name][budget] = per_seed
                shocks = [p["test_shock"] for p in per_seed]
                mean = sum(shocks) / len(shocks)
                spread = max(shocks) - min(shocks)
                print(
                    f"  {adapter_name} budget={budget}: test_shock seeds={shocks} "
                    f"mean={mean:.6f} spread={spread:.6f}"
                )

    # Write machine-readable summary.
    out_dir = os.path.join("results", "exp", SUBDIR)
    os.makedirs(out_dir, exist_ok=True)
    summary_path = os.path.join(out_dir, "pilot_sweep_summary.json")
    with open(summary_path, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    print(f"\nsummary written to {summary_path}")
    return results


if __name__ == "__main__":
    main()
