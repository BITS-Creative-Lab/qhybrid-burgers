r"""Equivalence check (do not run yet).

Re-runs a single adapter configuration through the new
``experiment/_single_run.py`` subprocess path and compares its result JSON
against an existing reference JSON, to verify the refactored training path
produces identical results.

Example usage (raw string to avoid escape warnings)::

    r'''.venv\Scripts\python.exe experiment/equivalence_check.py \
        --adapter quantum_fm --seed 100 --budget 354 --steps 500 --lr 0.0001 \
        --reference results/exp/pilot2/quantum_fm_seed100_budget354_steps500_lr0.0001.json \
        --out results/exp/pilot2/equivalence_check.json'''

The comparison is exact for integers/strings and approximate (relative
tolerance 1e-6) for floats, since GPU quantum simulation may incur tiny
floating-point differences across runs.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from typing import Any, Dict, List, Optional

FIELDS_TO_COMPARE = [
    "adapter",
    "seed",
    "steps",
    "lr",
    "params_total",
    "params_trainable",
    "base_params",
    "base_unchanged",
    "wall_time_s",
    "step_time_s",
    "train_loss_first",
    "train_loss_last",
    "metrics",
    "val_metrics",
    "grad_norms",
    "residual_l2_init",
    "residual_l2_final",
    "lock_check",
]


def _compare(a: Any, b: Any, path: str, tol: float, diffs: List[str]) -> None:
    if isinstance(a, float) or isinstance(b, float):
        if not (math.isfinite(a) and math.isfinite(b)) and a != b:
            diffs.append(f"{path}: {a!r} != {b!r}")
        elif abs(a - b) > tol * max(1.0, abs(a), abs(b)):
            diffs.append(f"{path}: {a!r} != {b!r} (diff {abs(a-b):.3e})")
    elif isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            diffs.append(f"{path}: keys differ {set(a)} vs {set(b)}")
        for k in a:
            _compare(a[k], b[k], f"{path}.{k}", tol, diffs)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            diffs.append(f"{path}: list length {len(a)} != {len(b)}")
        else:
            for i, (x, y) in enumerate(zip(a, b)):
                _compare(x, y, f"{path}[{i}]", tol, diffs)
    else:
        if a != b:
            diffs.append(f"{path}: {a!r} != {b!r}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Equivalence check for _single_run.py path.")
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--seed", required=True, type=int)
    ap.add_argument("--budget", required=True, type=float)
    ap.add_argument("--steps", required=True, type=int)
    ap.add_argument("--lr", required=True, type=float)
    ap.add_argument("--reference", required=True, help="path to reference JSON")
    ap.add_argument("--out", required=True, help="path to write re-run JSON")
    ap.add_argument("--tol", type=float, default=1e-6, help="float relative tolerance")
    args = ap.parse_args()

    cmd = [
        sys.executable, "experiment/_single_run.py",
        args.adapter, str(args.seed), str(args.budget), str(args.steps),
        str(args.lr), "pilot2", args.out,
    ]
    print("Running:", " ".join(cmd))
    rc = subprocess.run(cmd).returncode
    if rc != 0:
        print(f"_single_run.py exited with code {rc}")
        return rc

    with open(args.out, "r", encoding="utf-8") as fh:
        new_record = json.load(fh)
    with open(args.reference, "r", encoding="utf-8") as fh:
        ref_record = json.load(fh)

    diffs: List[str] = []
    for field in FIELDS_TO_COMPARE:
        if field not in new_record or field not in ref_record:
            diffs.append(f"{field}: missing in one record")
            continue
        _compare(new_record[field], ref_record[field], field, args.tol, diffs)

    if diffs:
        print("EQUIVALENCE CHECK: DIFFERS")
        for d in diffs[:50]:
            print("  ", d)
        if len(diffs) > 50:
            print(f"  ... and {len(diffs) - 50} more")
        return 1
    print("EQUIVALENCE CHECK: MATCH (results are equivalent within tolerance)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
