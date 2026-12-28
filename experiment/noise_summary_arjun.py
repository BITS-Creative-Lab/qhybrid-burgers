"""Descriptive summary of noise-evaluation JSON records (arjun-laptop).

Reads the JSON records written by ``experiment.noise_eval`` under a results
directory and prints a table with, for every (adapter, noise type, strength),
the number of seeds, the mean and the sample standard deviation of
``shock_relative_l2`` across seeds, next to the mean noiseless baseline for
that adapter.

These are descriptive numbers only: no confidence intervals, no p-values and
no decision rule.  Noise results are exploratory and outside the preregistered
decision rule.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from collections import defaultdict

DEFAULT_DIR = os.path.join("results", "noise", "arjun-laptop")
BASELINE_TYPE = "baseline"


def _format_strength(noise_type: str, strength) -> str:
    if noise_type == BASELINE_TYPE:
        return "0"
    if noise_type == "shots":
        return str(int(strength))
    return format(float(strength), ".12g")


def _load_records(directory: str) -> list[dict]:
    records = []
    if not os.path.isdir(directory):
        raise SystemExit(f"no such results directory: {directory}")
    for name in sorted(os.listdir(directory)):
        if not name.endswith(".json"):
            continue
        path = os.path.join(directory, name)
        if not os.path.isfile(path):
            continue
        with open(path, encoding="utf-8") as handle:
            record = json.load(handle)
        if "adapter" not in record or "seed" not in record:
            continue
        if "noise_type" not in record or "strength" not in record:
            continue
        metrics = record.get("metrics") or record.get("test_metrics") or {}
        if "shock_relative_l2" not in metrics:
            continue
        records.append(
            {
                "adapter": record["adapter"],
                "seed": int(record["seed"]),
                "noise_type": record["noise_type"],
                "strength": record["strength"],
                "value": float(metrics["shock_relative_l2"]),
            }
        )
    return records


def summarize(records: list[dict]) -> list[dict]:
    values = defaultdict(dict)
    for rec in records:
        key = (rec["adapter"], rec["noise_type"], rec["strength"])
        values[key][rec["seed"]] = rec["value"]

    baseline = {}
    baselines = defaultdict(list)
    for (adapter, noise_type, _strength), by_seed in values.items():
        if noise_type == BASELINE_TYPE:
            baselines[adapter].extend(by_seed.values())
    for adapter, vals in baselines.items():
        baseline[adapter] = sum(vals) / len(vals)

    rows = []
    for (adapter, noise_type, strength), by_seed in values.items():
        if noise_type == BASELINE_TYPE:
            continue
        vals = list(by_seed.values())
        n = len(vals)
        mean = sum(vals) / n
        if n > 1:
            var = sum((v - mean) ** 2 for v in vals) / (n - 1)
            std = math.sqrt(var)
        else:
            std = float("nan")
        rows.append(
            {
                "adapter": adapter,
                "noise_type": noise_type,
                "strength": strength,
                "n_seeds": n,
                "mean": mean,
                "sample_std": std,
                "baseline_mean": baseline.get(adapter),
            }
        )
    rows.sort(
        key=lambda r: (
            r["adapter"],
            r["noise_type"],
            r["strength"] if r["noise_type"] == "shots" else float(r["strength"]),
        )
    )
    return rows


def format_table(rows: list[dict]) -> str:
    headers = [
        "adapter",
        "noise_type",
        "strength",
        "n_seeds",
        "mean_shock_rel_l2",
        "sample_std",
        "baseline_mean",
    ]
    table_rows = []
    for row in rows:
        baseline = row["baseline_mean"]
        table_rows.append(
            [
                str(row["adapter"]),
                str(row["noise_type"]),
                _format_strength(row["noise_type"], row["strength"]),
                str(row["n_seeds"]),
                f"{row['mean']:.6f}",
                f"{row['sample_std']:.6f}",
                "NA" if baseline is None else f"{baseline:.6f}",
            ]
        )
    widths = [len(h) for h in headers]
    for values in table_rows:
        for i, value in enumerate(values):
            widths[i] = max(widths[i], len(value))
    lines = []
    header_line = "  ".join(h.ljust(widths[i]) for i, h in enumerate(headers))
    lines.append(header_line)
    lines.append("  ".join("-" * w for w in widths))
    for values in table_rows:
        lines.append("  ".join(v.ljust(widths[i]) for i, v in enumerate(values)))
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dir",
        default=DEFAULT_DIR,
        help=f"directory of noise JSON records (default {DEFAULT_DIR})",
    )
    args = parser.parse_args(argv)
    records = _load_records(args.dir)
    rows = summarize(records)
    print(
        "Descriptive summary only (exploratory; outside the preregistered "
        "decision rule). Sample standard deviation uses ddof=1."
    )
    print(format_table(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
