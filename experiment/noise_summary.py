"""Summarise noise-evaluation JSON records as a descriptive table.

Reads the ``noise_<adapter>_seed<seed>_<type>_s<strength>.json`` records written
by ``experiment.noise_eval`` under ``results/noise/<out-dir>`` and prints, for
each ``(adapter, noise type, strength)`` condition, the number of seeds, the
mean and the sample standard deviation of ``shock_relative_l2`` across seeds,
next to the per-adapter noiseless baseline mean.

Descriptive numbers only: no confidence intervals, no p-values, no decision
rule. Noise results are exploratory and outside the preregistered decision rule.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import statistics
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = REPO_ROOT / "results" / "noise" / "prady-laptop"
BASELINE_TYPE = "baseline"


def _load_records(out_dir: str) -> list[dict]:
    records = []
    for path in sorted(glob.glob(os.path.join(out_dir, "noise_*.json"))):
        with open(path, encoding="utf-8") as handle:
            records.append(json.load(handle))
    return records


def _group_key(record: dict):
    return (record["adapter"], record["noise_type"], record["strength"])


def _shock(record: dict) -> float:
    return float(record["metrics"]["shock_relative_l2"])


def _fmt_strength(strength) -> str:
    if isinstance(strength, bool):
        return str(strength)
    if isinstance(strength, int):
        return str(strength)
    return f"{float(strength):g}"


def summarize(out_dir: str) -> str:
    records = _load_records(out_dir)
    if not records:
        return f"no noise records found under {out_dir}"

    groups: dict[tuple, list[float]] = {}
    for record in records:
        groups.setdefault(_group_key(record), []).append(_shock(record))

    # Per-adapter noiseless baseline mean (across seeds).
    baseline_mean: dict[str, float] = {}
    for (adapter, noise_type, strength), values in groups.items():
        if noise_type == BASELINE_TYPE:
            baseline_mean[adapter] = statistics.mean(values)

    rows = []
    for (adapter, noise_type, strength), values in groups.items():
        n = len(values)
        mean = statistics.mean(values)
        sample_std = statistics.stdev(values) if n >= 2 else float("nan")
        rows.append(
            (adapter, noise_type, strength, n, mean, sample_std,
             baseline_mean.get(adapter, float("nan")))
        )

    rows.sort(key=lambda r: (r[0], r[1],
                             float(r[2]) if not isinstance(r[2], bool) else 0.0))

    lines = []
    lines.append("Noise-evaluation summary (descriptive only, exploratory, outside the decision rule)")
    lines.append(f"records dir: {out_dir}")
    lines.append("")
    header = f"{'adapter':<24} {'noise_type':<14} {'strength':<10} {'n':>3} {'mean':>14} {'sample_std':>14} {'baseline_mean':>15}"
    lines.append(header)
    lines.append("-" * len(header))
    for adapter, noise_type, strength, n, mean, sample_std, bmean in rows:
        lines.append(
            f"{adapter:<24} {noise_type:<14} {_fmt_strength(strength):<10} "
            f"{n:>3} {mean:>14.10f} {sample_std:>14.10f} {bmean:>15.10f}"
        )
    lines.append("")
    lines.append("sample_std is the sample standard deviation (n-1) across seeds.")
    lines.append("baseline_mean is the per-adapter noiseless (strength 0) mean across seeds.")
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir", default=str(DEFAULT_OUT_DIR),
        help=f"directory containing noise JSON records (default {DEFAULT_OUT_DIR})",
    )
    args = parser.parse_args(argv)
    print(summarize(args.out_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
