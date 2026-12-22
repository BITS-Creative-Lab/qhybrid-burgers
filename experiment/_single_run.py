"""Run one adapter training as a subprocess (launched by the idle gate).

Writes its JSON record to ``out_path`` atomically (temp file + rename).  Runs
at below-normal priority and can be killed mid-run by the gate if the user
becomes active.
"""

from __future__ import annotations

import json
import os
import sys

from experiment.headroom import TrainConfig, run_instrumented
from experiment.train import load_base, resolve_device


def main() -> int:
    adapter_name = sys.argv[1]
    seed = int(sys.argv[2])
    budget = float(sys.argv[3])
    steps = int(sys.argv[4])
    lr = float(sys.argv[5])
    subdir = sys.argv[6]
    out_path = sys.argv[7]

    dev = resolve_device("cuda")
    cfg = TrainConfig(
        device="cuda",
        steps=steps,
        subdir=subdir,
        budget=budget,
        lr=lr,
    )
    base = load_base(cfg, dev)
    record = run_instrumented(adapter_name, seed, cfg, base=base, save=False)
    record["path"] = out_path

    directory = os.path.dirname(out_path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    tmp_path = out_path + ".tmp.%d" % os.getpid()
    with open(tmp_path, "w", encoding="utf-8") as fh:
        json.dump(record, fh, indent=2)
    os.replace(tmp_path, out_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
