"""Budget sweep for the feature-map adapters (`exp-adapter-redesign-1`).

Runs each feature-map adapter at budgets {300, 1000, 5000}, single seed 0,
500 steps, the pre-registered 4-value LR grid, identical seeded data order.
LR is selected by TARGET validation shock-region relative L2 only; test shock /
all-points / non-shock errors are reported once.

Usage (from repo root, project venv):
    set PYTHONPATH=<repo root>
    .venv\Scripts\python.exe -m experiment.redesign_sweep [--adapters <names>] [--budgets ...]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

from experiment.headroom import (
    TrainConfig,
    run_instrumented,
    sweep_lr_instrumented,
)
from experiment.models import FM_ADAPTERS, build_adapter, count_parameters, BaseOperator

LEARNING_LRS = (1e-4, 3e-4, 1e-3, 3e-3)
SEED = 0
STEPS = 500
SUBDIR = "redesign"

# Quantum feature-map adapters batch every grid point (B * N = 16384 states per
# forward), so they are expensive.  Budgets 1000/5000 need larger circuits and
# are gated behind --include-quantum-slow.
QUANTUM_FAST_BUDGETS = (300,)
QUANTUM_SLOW_BUDGETS = (1000, 5000)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapters", nargs="*", default=list(FM_ADAPTERS))
    ap.add_argument("--budgets", nargs="*", type=int, default=(300, 1000, 5000))
    ap.add_argument("--include-quantum-slow", action="store_true",
                    help="also sweep quantum fm at budgets 1000 and 5000 (slow)")
    args = ap.parse_args()

    device = "cuda"
    cfg = TrainConfig(device=device, steps=STEPS, subdir=SUBDIR)
    from experiment.train import load_base, resolve_device
    dev = resolve_device(device)
    base = load_base(cfg, dev)  # uses the 1200-step checkpoint by filename

    results = {}
    for adapter_name in args.adapters:
        if adapter_name.startswith("quantum") and not args.include_quantum_slow:
            budgets = [b for b in args.budgets if b in QUANTUM_FAST_BUDGETS]
        else:
            budgets = list(args.budgets)
        if not budgets:
            print(f"\n=== {adapter_name}: skipping slow quantum budgets "
                  f"(pass --include-quantum-slow to include 1000/5000) ===")
            continue
        print(f"\n=== {adapter_name} ===")
        rows = []
        for budget in budgets:
            cfg_b = TrainConfig(**vars(cfg))
            cfg_b.budget = float(budget)
            sw = sweep_lr_instrumented(
                adapter_name, SEED, cfg_b, lrs=LEARNING_LRS,
                base=base, save=True, subdir=SUBDIR,
            )
            best = sw["best_lr"]
            best_run = None
            for row in sw["rows"]:
                if abs(row["lr"] - best) < 1e-12:
                    best_run = row["run"]
            params = count_parameters(build_adapter(adapter_name, base, budget=budget))
            dev = abs(params - budget) / budget * 100
            row_out = {
                "budget": budget,
                "params": params,
                "pct_dev": dev,
                "within5": dev <= 5.0,
                "best_lr": best,
                "best_val_shock": sw["best_score"],
                "test_shock": best_run["metrics"]["shock_relative_l2"],
                "test_all": best_run["metrics"]["relative_l2"],
                "test_nonshock": best_run["metrics"]["nonshock_relative_l2"],
                "val_shock": best_run["val_metrics"]["shock_relative_l2"],
                "wall_time_s": best_run["wall_time_s"],
                "step_time_s": best_run["step_time_s"],
                "lock": best_run["lock_check"],
                "residual_init": best_run["residual_l2_init"],
                "residual_final": best_run["residual_l2_final"],
                "grad_norms": best_run["grad_norms"],
            }
            rows.append(row_out)
            print(
                f"  budget={budget} params={params} dev={dev:.1f}% "
                f"best_lr={best} test_shock={row_out['test_shock']:.6f} "
                f"test_all={row_out['test_all']:.6f} wall={row_out['wall_time_s']:.1f}s"
            )
        results[adapter_name] = rows

    # Write a machine-readable summary.
    out_dir = os.path.join("results", "exp", SUBDIR)
    os.makedirs(out_dir, exist_ok=True)
    summary_path = os.path.join(out_dir, "budget_sweep_summary.json")
    with open(summary_path, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    print(f"\nsummary written to {summary_path}")
    return results


if __name__ == "__main__":
    main()
