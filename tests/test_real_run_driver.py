"""Tests for the real-run driver (`experiment.real_run`).

CPU only; every test runs in well under 10 s using a tiny 2-step configuration.
No existing test, `PREREGISTRATION*.md`, `burgers/`, `agent/` or `.github/`
is modified.

Run with the project venv from the repo root:
    .venv\\Scripts\\python.exe -m unittest tests.test_real_run_driver -v
"""

from __future__ import annotations

import json
import math
import os
import sys
import tempfile
import time
import unittest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

try:
    import torch

    from experiment.data import load_all
    from experiment.headroom import TrainConfig, load_base_instrumented
    from experiment.real_run import (
        BASE_CHECKPOINT_SHA256,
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

# Tiny CPU-friendly configuration.  The base checkpoint itself is fixed at
# width 44 / 12 modes / 3 blocks, so config.width is not used for adapter
# sizing (adapters are sized from base.width).  We shrink the grid and split
# sizes so data generation and 2 training steps finish in seconds.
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
class RealRunDriverTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Force CPU: headroom's TrainConfig.resolve_device() returns CUDA when
        # available regardless of config.device, so patch torch CUDA away for
        # these CPU-only tests.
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

    def _write_flow(self, out_dir, adapters, seeds):
        """Reproduce main()'s per-(seed, adapter) flow into ``out_dir``."""
        paths = []
        for seed in seeds:
            rec = dict(self._template())
            rec["seed"] = int(seed)
            rec.update(run_no_adapter(seed, self._cfg, self._base, self._device, self._data))
            paths.append(_write_record(out_dir, NO_ADAPTER, seed, rec))
            for name in adapters:
                rec = dict(self._template())
                rec["seed"] = int(seed)
                rec.update(
                    run_adapter(
                        name, seed, self._cfg, self._base, self._device, self._data
                    )
                )
                paths.append(_write_record(out_dir, name, seed, rec))
        return paths

    def test_output_file_naming(self):
        with tempfile.TemporaryDirectory() as out_dir:
            self._write_flow(out_dir, adapters=["mlp_fm"], seeds=[0, 1])
            expected = {
                "real_no_adapter_seed0.json",
                "real_no_adapter_seed1.json",
                "real_mlp_fm_seed0.json",
                "real_mlp_fm_seed1.json",
            }
            actual = set(os.listdir(out_dir))
            self.assertEqual(actual, expected, msg=sorted(actual))

    def test_no_overwrite_and_resume(self):
        with tempfile.TemporaryDirectory() as out_dir:
            self._write_flow(out_dir, adapters=["mlp_fm"], seeds=[0, 1])

            before = {}
            for name in os.listdir(out_dir):
                path = os.path.join(out_dir, name)
                with open(path, "rb") as handle:
                    before[name] = (os.path.getmtime(path), handle.read())

            # Second run: every file already exists, so nothing is overwritten.
            self._write_flow(out_dir, adapters=["mlp_fm"], seeds=[0, 1])
            for name in os.listdir(out_dir):
                path = os.path.join(out_dir, name)
                mtime, content = before[name]
                self.assertEqual(os.path.getmtime(path), mtime, msg=f"{name} overwritten")
                with open(path, "rb") as handle:
                    self.assertEqual(handle.read(), content, msg=f"{name} content changed")

            # Resume: delete one file and confirm only it is rewritten.
            target = "real_no_adapter_seed1.json"
            target_path = os.path.join(out_dir, target)
            before_mtime = os.path.getmtime(target_path)
            os.remove(target_path)
            self.assertFalse(os.path.exists(target_path))
            self._write_flow(out_dir, adapters=["mlp_fm"], seeds=[0, 1])
            self.assertTrue(os.path.exists(target_path))
            self.assertGreater(os.path.getmtime(target_path), before_mtime)
            # The other files must not have been touched.
            for name in os.listdir(out_dir):
                if name == target:
                    continue
                path = os.path.join(out_dir, name)
                self.assertEqual(os.path.getmtime(path), before[name][0], msg=f"{name} touched on resume")

    def test_json_schema(self):
        with tempfile.TemporaryDirectory() as out_dir:
            self._write_flow(out_dir, adapters=["mlp_fm", "quantum_fm"], seeds=[0])
            for name in os.listdir(out_dir):
                with open(os.path.join(out_dir, name), encoding="utf-8") as handle:
                    rec = json.load(handle)
                self.assertTrue(REQUIRED_TOP_KEYS.issubset(rec), msg=f"missing keys in {name}: {REQUIRED_TOP_KEYS - set(rec)}")
                self.assertEqual(rec["adapter"], name.split("_seed")[0].replace("real_", "", 1))
                self.assertEqual(rec["seed"], 0)
                self.assertTrue(rec["base_unchanged"], msg=name)
                self.assertEqual(rec["base_checksum_before"], BASE_CHECKPOINT_SHA256)
                self.assertEqual(rec["base_checksum_after"], BASE_CHECKPOINT_SHA256)
                for key in ("val_metrics", "test_metrics"):
                    self.assertTrue(METRIC_KEYS.issubset(rec[key]), msg=f"{name}: {key}")
                    for value in rec[key].values():
                        self.assertTrue(math.isfinite(value), msg=f"{name} {key} = {value}")
                self.assertIsInstance(rec["parameter_count"], int)
                self.assertGreaterEqual(rec["parameter_count"], 0)
                self.assertIsInstance(rec["wall_time_s"], (int, float))
                self.assertGreater(rec["wall_time_s"], 0.0)
                # no_adapter has no learning rate.
                if rec["adapter"] == NO_ADAPTER:
                    self.assertIsNone(rec["chosen_lr"])
                    self.assertEqual(rec["parameter_count"], 0)
                else:
                    self.assertIsInstance(rec["chosen_lr"], float)
                    self.assertIn(rec["chosen_lr"], (1e-4, 3e-4, 1e-3, 3e-3))


if __name__ == "__main__":
    unittest.main()
