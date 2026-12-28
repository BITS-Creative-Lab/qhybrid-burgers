"""Tests for checkpoint persistence in `experiment.real_run.run_adapter`.

CPU only; every test runs in well under 10 s using a tiny 2-step configuration.
No existing test, `PREREGISTRATION*.md`, `burgers/`, `agent/` or `.github/`
is modified.

Run with the project venv from the repo root:
    .venv\\Scripts\\python.exe -m unittest tests.test_real_run_checkpoints -v
"""

from __future__ import annotations

import json
import math
import os
import sys
import tempfile
import unittest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

try:
    import torch

    from experiment.data import load_all
    from experiment.headroom import TrainConfig, load_base_instrumented
    from experiment.real_run import (
        NO_ADAPTER,
        _write_record,
        git_sha,
        run_adapter,
        run_no_adapter,
    )
    from experiment.train import resolve_device

    HAVE_TORCH = True
except ImportError:  # pragma: no cover - environment dependent
    HAVE_TORCH = False

TINY = dict(
    n=32,
    t_end=0.1,
    dt=2e-3,
    sizes={"train": 8, "val": 4, "test": 4},
    steps=2,
    batch_size=4,
    lr=1e-3,
    weight_decay=0.0,
    budget=385.0,
    n_qubits=4,
    layers=1,
    safety_fraction=0.25,
    device="cpu",
    eval_batch=4,
)

REQUIRED_TOP_KEYS = {
    "git_sha",
    "config",
    "seed",
    "adapter",
    "chosen_lr",
    "val_metrics",
    "test_metrics",
    "torch_version",
    "cuda_available",
    "cuda_version",
    "python_version",
    "gpu_name",
    "wall_time_s",
    "parameter_count",
    "base_checksum_before",
    "base_checksum_after",
    "base_unchanged",
    "device",
}
METRIC_KEYS = {"relative_l2", "shock_relative_l2", "nonshock_relative_l2"}


def make_cfg(**kwargs):
    cfg = dict(TINY)
    cfg.update(kwargs)
    return TrainConfig(**cfg)


@unittest.skipUnless(HAVE_TORCH, "torch is required for experiment driver tests")
class RealRunCheckpointsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._orig_cuda_available = torch.cuda.is_available
        torch.cuda.is_available = lambda: False
        cls._device = resolve_device("cpu")
        cls._cfg = make_cfg()
        cls._base = load_base_instrumented(cls._cfg, cls._device)
        cls._data = load_all(
            "target",
            sizes=cls._cfg.sizes,
            n=cls._cfg.n,
            t_end=cls._cfg.t_end,
            dt=cls._cfg.dt,
        )

    @classmethod
    def tearDownClass(cls):
        torch.cuda.is_available = cls._orig_cuda_available

    def _template(self):
        return {
            "git_sha": git_sha(),
            "config": vars(self._cfg),
            "torch_version": torch.__version__,
            "cuda_available": False,
            "cuda_version": None,
            "python_version": sys.version,
            "gpu_name": None,
            "device": str(self._device),
        }

    def _run_one(self, out_dir, adapter_name, seed):
        rec = dict(self._template())
        rec["seed"] = int(seed)
        rec.update(run_no_adapter(seed, self._cfg, self._base, self._device, self._data))
        _write_record(out_dir, NO_ADAPTER, seed, rec)
        rec = dict(self._template())
        rec["seed"] = int(seed)
        rec.update(
            run_adapter(
                adapter_name, seed, self._cfg, self._base, self._device,
                self._data, out_dir=out_dir,
            )
        )
        _write_record(out_dir, adapter_name, seed, rec)
        return rec

    def test_checkpoint_written_and_loadable(self):
        with tempfile.TemporaryDirectory() as out_dir:
            self._run_one(out_dir, "mlp_fm", 0)
            expected = os.path.join(
                out_dir, "checkpoints", "real_mlp_fm_seed0.pt"
            )
            self.assertTrue(os.path.exists(expected), msg="checkpoint not written")
            state = torch.load(expected, weights_only=True)
            self.assertIsInstance(state, dict)
            self.assertGreater(len(state), 0)
            # The JSON record is still written and unchanged.
            with open(os.path.join(out_dir, "real_mlp_fm_seed0.json")) as handle:
                rec = json.load(handle)
            self.assertTrue(REQUIRED_TOP_KEYS.issubset(rec))
            self.assertEqual(rec["adapter"], "mlp_fm")

    def test_checkpoint_never_overwritten(self):
        with tempfile.TemporaryDirectory() as out_dir:
            self._run_one(out_dir, "quantum_fm", 0)
            path = os.path.join(out_dir, "checkpoints", "real_quantum_fm_seed0.pt")
            before_mtime = os.path.getmtime(path)
            with open(path, "rb") as handle:
                before = handle.read()

            self._run_one(out_dir, "quantum_fm", 0)
            self.assertEqual(os.path.getmtime(path), before_mtime, msg="overwritten")
            with open(path, "rb") as handle:
                self.assertEqual(handle.read(), before, msg="content changed")

    def test_no_manifest_for_small_checkpoints(self):
        with tempfile.TemporaryDirectory() as out_dir:
            self._run_one(out_dir, "mlp_fm", 0)
            manifest = os.path.join(
                out_dir, "checkpoints", "checkpoints_manifest_prady-laptop.json"
            )
            # Small adapters stay under 5 MB, so no manifest entry is created.
            self.assertFalse(os.path.exists(manifest))

    def test_checkpoint_placed_under_out_dir(self):
        with tempfile.TemporaryDirectory() as out_dir:
            self._run_one(out_dir, "mlp_fm", 1)
            self.assertTrue(
                os.path.exists(
                    os.path.join(out_dir, "checkpoints", "real_mlp_fm_seed1.pt")
                )
            )


if __name__ == "__main__":
    unittest.main()
