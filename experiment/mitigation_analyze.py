"""Paired-bootstrap analysis of Addendum 2 mitigation records.

Reads the JSON records written by ``experiment.mitigation_run`` (one file per
``(arm, seed)`` under ``results/mitigation/``) and computes, per arm:

* ``Degradation(arm, seed) = E(arm, seed, 1e-2) - E(arm, seed, 0)``
* ``Gain(arm, seed) = Degradation(arm, seed) - Degradation(A0, seed)``
* ``Margin(arm, seed) = E(arm, seed, 1e-2) - best_classical(seed)``

where ``best_classical(seed) = min(lora_fm, fourier_fm, mlp_fm)(seed)` is read
from the noiseless real-run analysis at ``results/exp/real/analysis.json``
(never recomputed by hand).

A paired bootstrap (10,000 resamples over seeds, RNG seed 2026, 95% percentile
CI) is computed for the mean of ``Gain`` and of ``Margin`` per arm, reusing the
pinned ``experiment.analyze.bootstrap_ci``.  Results are descriptive: no arm is
declared a success, no arm is dropped, and all arms are reported.

CPU-only: imports only numpy, the standard library, and ``experiment.analyze``.
Never trains, never touches the GPU.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from datetime import datetime, timezone

import numpy as np

from experiment import REPO_ROOT
from experiment.analyze import bootstrap_ci
from experiment.noise_mitigation import ARMS, P_EVAL, p_tag

N_RESAMPLES = 10_000
RNG_SEED = 2026
CI_LEVEL = 0.95
MIN_SEEDS = 10
DEFAULT_IN_DIR = os.path.join(REPO_ROOT, "results", "mitigation")
DEFAULT_ANALYSIS = os.path.join(REPO_ROOT, "results", "exp", "real", "analysis.json")
DEFAULT_OUT = os.path.join(DEFAULT_IN_DIR, "analysis.json")
RECORD_PREFIX = "mitigation_"


def git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True
        ).strip()
    except Exception:  # pragma: no cover - git may be unavailable
        return "unknown"


def result_filename(arm: str, seed: int) -> str:
    return f"{RECORD_PREFIX}{arm}_seed{int(seed)}.json"


def load_record(in_dir: str, arm: str, seed: int):
    path = os.path.join(in_dir, result_filename(arm, seed))
    if not os.path.exists(path):
        raise FileNotFoundError(
            "missing mitigation record: "
            f"{path} (arm={arm!r}, seed={seed}); expected files named "
            "mitigation_<arm>_seed<seed>.json"
        )
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle), path


def load_best_classical(analysis_path: str, seeds) -> dict:
    """Read ``best_classical(seed)`` from the real-run analysis (never by hand)."""
    with open(analysis_path, "r", encoding="utf-8") as handle:
        analysis = json.load(handle)
    best = {}
    for entry in analysis.get("per_seed", []):
        seed = int(entry["seed"])
        if seed in seeds:
            best[seed] = float(entry["best_classical"])
    missing = [s for s in seeds if s not in best]
    if missing:
        raise KeyError(
            f"analysis.json {analysis_path} has no best_classical for seeds {missing}"
        )
    return best


def _e(record: dict, p_eval: float) -> float:
    """Mean-over-R shock L2 at ``p_eval`` from a mitigation record."""
    value = record.get("e", {}).get(p_tag(p_eval))
    if value is None:
        raise ValueError(f"record has no E at p_eval={p_eval!r}")
    return float(value)


def analyze(in_dir: str, seeds, analysis_path: str, out: str, allow_partial: bool) -> dict:
    seeds = [int(s) for s in seeds]
    if len(seeds) < MIN_SEEDS and not allow_partial:
        raise ValueError(
            f"refusing to run with {len(seeds)} seeds (fewer than {MIN_SEEDS}); "
            f"pass --allow-partial to label the run EXPLORATORY"
        )
    exploratory = len(seeds) < MIN_SEEDS

    best_classical = load_best_classical(analysis_path, seeds)

    # Fail fast if any required record is missing.
    missing = []
    for seed in seeds:
        for arm in ARMS:
            path = os.path.join(in_dir, result_filename(arm, seed))
            if not os.path.exists(path):
                missing.append(path)
    if missing:
        raise FileNotFoundError(
            "missing mitigation record(s):\n  " + "\n  ".join(sorted(missing))
            + f"\n  needed arms: {', '.join(ARMS)} for seeds {seeds}"
        )

    # Per-arm, per-seed quantities.
    per_seed = {seed: {} for seed in seeds}
    degradation = {arm: [] for arm in ARMS}
    gain = {arm: [] for arm in ARMS}
    margin = {arm: [] for arm in ARMS}

    p_eval_tags = [p_tag(p) for p in P_EVAL]
    degradation = {arm: {tag: [] for tag in p_eval_tags} for arm in ARMS}
    gain = {arm: {tag: [] for tag in p_eval_tags} for arm in ARMS}
    margin = {arm: {tag: [] for tag in p_eval_tags} for arm in ARMS}

    # A0 degradation at every preregistered p is needed for every arm's Gain.
    degradation_a0 = {seed: {} for seed in seeds}
    for seed in seeds:
        record_a0, _ = load_record(in_dir, "A0", seed)
        e0_a0 = _e(record_a0, 0.0)
        for p in P_EVAL:
            degradation_a0[seed][p_tag(p)] = _e(record_a0, p) - e0_a0

    for seed in seeds:
        bc = best_classical[seed]
        entry = {"seed": seed, "best_classical": bc}
        for arm in ARMS:
            record, _ = load_record(in_dir, arm, seed)
            e0 = _e(record, 0.0)
            arm_entry = {}
            for p in P_EVAL:
                tag = p_tag(p)
                e_p = _e(record, p)
                deg_p = e_p - e0
                g_p = deg_p - degradation_a0[seed][tag]
                m_p = e_p - bc
                arm_entry[tag] = {
                    "E": e_p,
                    "Degradation": deg_p,
                    "Gain": g_p,
                    "Margin": m_p,
                }
            entry[arm] = arm_entry
            for p in P_EVAL:
                tag = p_tag(p)
                degradation[arm][tag].append(arm_entry[tag]["Degradation"])
                gain[arm][tag].append(arm_entry[tag]["Gain"])
                margin[arm][tag].append(arm_entry[tag]["Margin"])
        per_seed[seed] = entry

    summary = {}
    for arm in ARMS:
        summary[arm] = {}
        for tag in p_eval_tags:
            g_lo, g_hi = bootstrap_ci(
                np.asarray(gain[arm][tag], dtype=np.float64),
                n_resamples=N_RESAMPLES, rng_seed=RNG_SEED,
            )
            m_lo, m_hi = bootstrap_ci(
                np.asarray(margin[arm][tag], dtype=np.float64),
                n_resamples=N_RESAMPLES, rng_seed=RNG_SEED,
            )
            d_lo, d_hi = bootstrap_ci(
                np.asarray(degradation[arm][tag], dtype=np.float64),
                n_resamples=N_RESAMPLES, rng_seed=RNG_SEED,
            )
            summary[arm][tag] = {
                "Degradation": {
                    "mean": float(np.mean(degradation[arm][tag])),
                    "ci": [d_lo, d_hi],
                },
                "Gain": {
                    "mean": float(np.mean(gain[arm][tag])),
                    "ci": [g_lo, g_hi],
                },
                "Margin": {
                    "mean": float(np.mean(margin[arm][tag])),
                    "ci": [m_lo, m_hi],
                },
            }

    # Read the number of draws from the records (each record's config carries
    # r_draws); never hardcode it.
    r_draws = None
    for seed in seeds:
        record0, _ = load_record(in_dir, "A0", seed)
        value = record0.get("config", {}).get("r_draws")
        if value is not None:
            r_draws = int(value)
            break
    if r_draws is None:
        r_draws = int(R_DRAWS)

    result = {
        "schema": "mitigation_analyze-1",
        "git_sha": git_sha(),
        "in_dir": os.path.abspath(in_dir),
        "analysis": os.path.abspath(analysis_path),
        "out": os.path.abspath(out),
        "seeds": seeds,
        "arms": list(ARMS),
        "n_seeds": len(seeds),
        "exploratory": exploratory,
        "bootstrap": {
            "n_resamples": N_RESAMPLES,
            "rng_seed": RNG_SEED,
            "ci_level": CI_LEVEL,
        },
        "p_eval": [float(p) for p in P_EVAL],
        "r_draws": int(r_draws),
        "per_seed": per_seed,
        "summary": summary,
    }

    out_path = os.path.abspath(out)
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    if os.path.exists(out_path):
        print(f"[skip] {out_path} already exists; not overwriting")
        return result
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)

    return result


def _format_table(result: dict) -> str:
    lines = [
        "Addendum 2 noise-mitigation analysis (paired bootstrap over seeds)",
        f"  in-dir: {result['in_dir']}",
        f"  seeds:  {result['seeds']}",
        f"  n_seeds: {result['n_seeds']} (minimum {MIN_SEEDS})",
        f"  exploratory: {result['exploratory']}",
        f"  bootstrap: {result['bootstrap']['n_resamples']} resamples, "
        f"RNG seed {result['bootstrap']['rng_seed']}, 95% percentile CI",
        f"  p_eval: {[float(p) for p in P_EVAL]}",
        f"  r_draws: {result['r_draws']}",
        "",
        "  arm   p       Degradation mean [CI]     Gain mean [CI]         Margin mean [CI]",
    ]
    for arm in result["arms"]:
        s = result["summary"][arm]
        for tag in [p_tag(p) for p in P_EVAL]:
            d = s[tag]["Degradation"]
            g = s[tag]["Gain"]
            m = s[tag]["Margin"]
            lines.append(
                "  {:<4} {:<6} {:+.6f} [{:+.6f},{:+.6f}]  {:+.6f} [{:+.6f},{:+.6f}]  "
                "{:+.6f} [{:+.6f},{:+.6f}]".format(
                    arm, tag,
                    d["mean"], d["ci"][0], d["ci"][1],
                    g["mean"], g["ci"][0], g["ci"][1],
                    m["mean"], m["ci"][0], m["ci"][1],
                )
            )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Paired-bootstrap analysis of Addendum 2 mitigation records.",
    )
    parser.add_argument(
        "--in-dir", default=DEFAULT_IN_DIR,
        help="directory holding mitigation_<arm>_seed<seed>.json files",
    )
    parser.add_argument(
        "--analysis", default=DEFAULT_ANALYSIS,
        help="real-run analysis.json with best_classical per seed",
    )
    parser.add_argument(
        "--seeds", type=int, nargs="+", default=list(range(10)),
        help="seeds to analyze (default: 0..9)",
    )
    parser.add_argument(
        "--out", default=DEFAULT_OUT,
        help="output JSON path",
    )
    parser.add_argument(
        "--allow-partial", action="store_true",
        help="allow fewer than 10 seeds; output is labelled EXPLORATORY",
    )
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        result = analyze(args.in_dir, args.seeds, args.analysis, args.out, args.allow_partial)
    except (FileNotFoundError, ValueError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(_format_table(result))
    print(f"wrote {result['out']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
