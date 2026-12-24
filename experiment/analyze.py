"""Paired-bootstrap analysis of real-run adapter metrics (task #40, part 2 of 2).

Reads ``real_<adapter>_seed<seed>.json`` files produced by ``experiment.real_run``
(one file per adapter/seed) and applies the decision rule frozen in
``experiment/PREREGISTRATION.md`` and ``experiment/PREREGISTRATION_ADDENDUM_1.md``:

* ``D_classical(seed) = quantum_fm - min(lora_fm, fourier_fm, mlp_fm)``
* ``D_ablated(seed)   = quantum_fm - quantum_ablated_fm``
* ``D_classical_sensitivity(seed) = quantum_fm - min(fourier_fm, mlp_fm)``

Success (positive result) iff the 95% paired-bootstrap percentile CI for
``D_classical`` *and* the CI for ``D_ablated`` both lie strictly below zero;
otherwise a negative result.  The sensitivity CI is reported but never changes
the decision.

The shock-region relative L2 is read from ``metrics.shock_relative_l2``, the
field written by ``experiment.headroom`` (``experiment.metrics.all_errors``).

CPU-only: imports only numpy and the standard library.  Never trains, never
touches the GPU.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone

import numpy as np

ADAPTERS = ("quantum_fm", "quantum_ablated_fm", "lora_fm", "fourier_fm", "mlp_fm")
CLASSICAL_ADAPTERS = ("lora_fm", "fourier_fm", "mlp_fm")

N_RESAMPLES = 10_000
RNG_SEED = 2026
CI_LEVEL = 0.95
MIN_SEEDS = 10

# Top-level hardware fields carried through from each real-run record, when present.
HARDWARE_KEYS = (
    "device",
    "torch_version",
    "python_version",
    "cuda_available",
    "cuda_version",
    "gpu_name",
    "gpu_count",
    "cpu",
    "cpu_count",
    "wall_time_s",
    "platform",
)


def repo_root() -> str:
    """Repository root: the parent directory of the ``experiment`` package."""
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def git_sha() -> str:
    """Short git SHA of the current commit, or ``unknown`` if unavailable."""
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root(),
            capture_output=True,
            text=True,
            check=False,
        )
        if completed.returncode == 0 and completed.stdout.strip():
            return completed.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return "unknown"


def result_filename(adapter: str, seed: int) -> str:
    return f"real_{adapter}_seed{seed}.json"


def load_record(in_dir: str, adapter: str, seed: int):
    """Load one real-run record; raise ``FileNotFoundError`` if the file is missing."""
    path = os.path.join(in_dir, result_filename(adapter, seed))
    if not os.path.exists(path):
        raise FileNotFoundError(
            "missing required result file: "
            f"{path} (adapter={adapter!r}, seed={seed}); "
            f"expected files named real_<adapter>_seed<seed>.json"
        )
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle), path


def shock_relative_l2(record: dict, adapter: str, seed: int, path: str) -> float:
    """Read the test shock-region relative L2 from a real-run record.

    The field is ``metrics.shock_relative_l2``, matching how
    ``experiment.headroom`` writes metrics (``experiment.metrics.all_errors``
    keys ``relative_l2``, ``shock_relative_l2``, ``nonshock_relative_l2``).
    A top-level ``shock_relative_l2`` is accepted as a fallback.
    """
    value = None
    metrics = record.get("metrics") if isinstance(record, dict) else None
    if isinstance(metrics, dict):
        value = metrics.get("shock_relative_l2")
    if value is None:
        value = record.get("shock_relative_l2")
    if value is None:
        raise ValueError(
            f"{path}: no shock-region relative L2 found; expected "
            "'metrics.shock_relative_l2' as written by experiment.headroom "
            f"(adapter={adapter!r}, seed={seed})"
        )
    try:
        value = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{path}: shock_relative_l2 is not a number ({value!r}) "
            f"(adapter={adapter!r}, seed={seed})"
        ) from exc
    if not np.isfinite(value):
        raise ValueError(
            f"{path}: shock_relative_l2 is not finite ({value!r}) "
            f"(adapter={adapter!r}, seed={seed})"
        )
    return value


def hardware_fields(record: dict) -> dict:
    """Copy hardware-related fields from a real-run record, when present."""
    return {key: record[key] for key in HARDWARE_KEYS if key in record}


def bootstrap_ci(diffs, n_resamples=N_RESAMPLES, rng_seed=RNG_SEED):
    """Paired bootstrap percentile CI for the mean of ``diffs`` (over seeds).

    Resamples seed indices with replacement; the same resampled indices are used
    for every difference so the bootstrap stays paired across quantities.
    """
    diffs = np.asarray(diffs, dtype=np.float64)
    n = int(diffs.shape[0])
    rng = np.random.default_rng(rng_seed)
    indices = rng.integers(0, n, size=(int(n_resamples), n))
    means = diffs[indices].mean(axis=1)
    lo = float(np.percentile(means, (1.0 - CI_LEVEL) / 2.0 * 100.0))
    hi = float(np.percentile(means, (1.0 + CI_LEVEL) / 2.0 * 100.0))
    return lo, hi


def analyze(in_dir: str, seeds, out: str, allow_partial: bool) -> dict:
    """Run the analysis; return the result dict and write it to ``out``."""
    seeds = [int(s) for s in seeds]

    if len(seeds) < MIN_SEEDS and not allow_partial:
        raise ValueError(
            f"refusing to run with {len(seeds)} seeds (fewer than {MIN_SEEDS}); "
            f"pass --allow-partial to label the run EXPLORATORY"
        )
    exploratory = len(seeds) < MIN_SEEDS

    # Fail fast with a clear message if any required file is missing.
    missing = []
    for seed in seeds:
        for adapter in ADAPTERS:
            path = os.path.join(in_dir, result_filename(adapter, seed))
            if not os.path.exists(path):
                missing.append(path)
    if missing:
        raise FileNotFoundError(
            "missing required result file(s):\n  "
            + "\n  ".join(sorted(missing))
            + f"\n  needed adapters: {', '.join(ADAPTERS)} for seeds {seeds}"
        )

    per_seed = []
    diffs = {
        "D_classical": [],
        "D_ablated": [],
        "D_classical_sensitivity": [],
    }
    for seed in seeds:
        metrics = {}
        hardware = {}
        for adapter in ADAPTERS:
            record, path = load_record(in_dir, adapter, seed)
            metrics[adapter] = shock_relative_l2(record, adapter, seed, path)
            hardware = hardware_fields(record)
        quantum = metrics["quantum_fm"]
        best_classical = min(metrics[a] for a in CLASSICAL_ADAPTERS)
        entry = {
            "seed": seed,
            "quantum_fm": quantum,
            "quantum_ablated_fm": metrics["quantum_ablated_fm"],
            "lora_fm": metrics["lora_fm"],
            "fourier_fm": metrics["fourier_fm"],
            "mlp_fm": metrics["mlp_fm"],
            "best_classical": best_classical,
            "D_classical": quantum - best_classical,
            "D_ablated": quantum - metrics["quantum_ablated_fm"],
            "D_classical_sensitivity": quantum - min(
                metrics["fourier_fm"], metrics["mlp_fm"]
            ),
            "hardware": hardware,
        }
        per_seed.append(entry)
        diffs["D_classical"].append(entry["D_classical"])
        diffs["D_ablated"].append(entry["D_ablated"])
        diffs["D_classical_sensitivity"].append(entry["D_classical_sensitivity"])

    summary = {}
    for name, values in diffs.items():
        lo, hi = bootstrap_ci(values)
        summary[name] = {
            "mean": float(np.mean(values)),
            "ci": [lo, hi],
            "ci_below_zero": hi < 0.0,
        }

    ci_classical = summary["D_classical"]["ci"]
    ci_ablated = summary["D_ablated"]["ci"]
    if exploratory:
        decision = None
    else:
        decision = "success" if (ci_classical[1] < 0.0 and ci_ablated[1] < 0.0) else "negative"

    result = {
        "schema": "analyze-1",
        "git_sha": git_sha(),
        "in_dir": os.path.abspath(in_dir),
        "out": os.path.abspath(out),
        "seeds": seeds,
        "adapters": list(ADAPTERS),
        "n_seeds": len(seeds),
        "exploratory": exploratory,
        "decision": decision,
        "bootstrap": {
            "n_resamples": N_RESAMPLES,
            "rng_seed": RNG_SEED,
            "ci_level": CI_LEVEL,
        },
        "per_seed": per_seed,
        "summary": summary,
    }

    out_path = os.path.abspath(out)
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)

    return result


def _format_table(result: dict) -> str:
    lines = [
        "Paired-bootstrap analysis of real adapter runs (preregistered decision rule)",
        f"  in-dir: {result['in_dir']}",
        f"  seeds:  {result['seeds']}",
        f"  n_seeds: {result['n_seeds']} (minimum {MIN_SEEDS})",
        f"  exploratory: {result['exploratory']}",
        "",
        "  seed  quantum_fm  best_classical  D_classical   D_ablated     D_classical_sens",
    ]
    for entry in result["per_seed"]:
        lines.append(
            "  {:>3}  {:>9.4f}  {:>13.4f}  {:>11.4f}  {:>9.4f}  {:>10.4f}".format(
                entry["seed"],
                entry["quantum_fm"],
                entry["best_classical"],
                entry["D_classical"],
                entry["D_ablated"],
                entry["D_classical_sensitivity"],
            )
        )
    lines.append("")
    for name in ("D_classical", "D_ablated", "D_classical_sensitivity"):
        stats = result["summary"][name]
        lines.append(
            "  {name}: mean {mean:+.4f}, 95% CI [{lo:+.4f}, {hi:+.4f}] "
            "ci_below_zero={below}".format(
                name=name,
                mean=stats["mean"],
                lo=stats["ci"][0],
                hi=stats["ci"][1],
                below=stats["ci_below_zero"],
            )
        )
    lines.append("")
    if result["exploratory"]:
        lines.append("  EXPLORATORY: fewer than 10 seeds -- no success/negative decision printed.")
    elif result["decision"] == "success":
        lines.append(
            "  DECISION: success -- both 95% CIs (D_classical and D_ablated) lie strictly below zero."
        )
    else:
        lines.append(
            "  DECISION: negative result -- at least one 95% CI is not strictly below zero."
        )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Paired-bootstrap analysis of real adapter runs.",
    )
    parser.add_argument(
        "--in-dir",
        default="results/exp/real",
        help="directory holding real_<adapter>_seed<seed>.json files "
        "(default: results/exp/real)",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=list(range(10)),
        help="seeds to analyze (default: 0..9)",
    )
    parser.add_argument(
        "--out",
        default="results/exp/real/analysis.json",
        help="output JSON path (default: results/exp/real/analysis.json)",
    )
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="allow fewer than 10 seeds; output is labelled EXPLORATORY "
        "and no success/negative decision is printed",
    )
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        result = analyze(args.in_dir, args.seeds, args.out, args.allow_partial)
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(_format_table(result))
    print(f"wrote {result['out']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
