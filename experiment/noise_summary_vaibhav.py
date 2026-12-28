"""Summarise noise-evaluation JSON records for vaibhav-laptop.

Reads one JSON record per ``(adapter, seed, noise type, strength)`` under
``results/noise/vaibhav-laptop`` and prints, for each adapter, noise type and
strength, the number of seeds, the mean and the sample standard deviation of
``shock_relative_l2`` across seeds, next to the baseline mean.

Descriptive numbers only: no confidence intervals, no p-values, no decision
rule. Noise results are exploratory and outside the preregistered decision rule.
"""
from __future__ import annotations

import json
import math
import os
import statistics
import sys
from collections import defaultdict

RESULTS_DIR = os.path.join("results", "noise", "vaibhav-laptop")


def load_records(results_dir: str) -> list[dict]:
    records = []
    if not os.path.isdir(results_dir):
        print(f"no results directory: {results_dir}", file=sys.stderr)
        return records
    for name in os.listdir(results_dir):
        if not name.endswith(".json"):
            continue
        path = os.path.join(results_dir, name)
        with open(path, encoding="utf-8") as handle:
            records.append(json.load(handle))
    return records


def shock_l2(record: dict) -> float:
    metrics = record.get("test_metrics") or record.get("metrics") or {}
    return float(metrics.get("shock_relative_l2", float("nan")))


def main() -> int:
    records = load_records(RESULTS_DIR)
    if not records:
        print("no records found", file=sys.stderr)
        return 1

    # Group shock_relative_l2 by (adapter, noise_type, strength).
    groups: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    baselines: dict[str, list[float]] = defaultdict(list)
    for record in records:
        adapter = record.get("adapter")
        noise_type = record.get("noise_type")
        strength = record.get("strength")
        if adapter is None or noise_type is None or strength is None:
            continue
        value = shock_l2(record)
        key = (adapter, noise_type, _tag(strength))
        groups[key].append(value)
        if noise_type == "baseline":
            baselines[adapter].append(value)

    # Baseline mean per adapter.
    baseline_mean = {
        adapter: statistics.mean(vals) for adapter, vals in baselines.items() if vals
    }

    header = (
        f"{'adapter':<24} {'noise_type':<14} {'strength':<10} "
        f"{'n':>4} {'mean':>12} {'sample_std':>12} {'baseline_mean':>14}"
    )
    print(header)
    print("-" * len(header))

    def sort_key(item):
        (adapter, noise_type, strength_tag), _values = item
        order = {"baseline": 0, "depolarizing": 1, "readout": 2, "shots": 3}
        return (
            adapter,
            order.get(noise_type, 99),
            _strength_sort_key(noise_type, strength_tag),
        )

    for (adapter, noise_type, strength_tag), values in sorted(
        groups.items(), key=sort_key
    ):
        if noise_type == "baseline":
            continue
        n = len(values)
        mean = statistics.mean(values)
        sample_std = statistics.stdev(values) if n > 1 else float("nan")
        bm = baseline_mean.get(adapter, float("nan"))
        print(
            f"{adapter:<24} {noise_type:<14} {strength_tag:<10} "
            f"{n:>4} {mean:>12.6f} {sample_std:>12.6f} {bm:>14.6f}"
        )
    return 0


def _tag(strength) -> str:
    if isinstance(strength, bool):
        return str(strength)
    if isinstance(strength, float) and strength.is_integer():
        return str(int(strength))
    return f"{strength:g}"


def _strength_sort_key(noise_type: str, tag: str):
    try:
        return float(tag)
    except ValueError:
        return float("inf")


if __name__ == "__main__":
    raise SystemExit(main())
