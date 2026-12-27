"""Tests for checkpoint persistence in `experiment.real_run`.

CPU only; every test runs in well under 10 s using a tiny 2-step configuration.
No existing test, `PREREGISTRATION*.md`, `burgers/`, `agent/` or `.github/`
is modified.

Run with the project python from the repo root:
    python -m unittest tests.test_real_run_checkpoints -v
"""

from __future__ import annotations

import json
import math
import os
import sys
import tempfile
import unittest
from unittest import mock

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

try:
    import torch

    from experiment.data import load_all
    from experiment.headroom import TrainConfig, load_base_instrumented
    import experiment.real_run as er
    from experiment.models import build_adapter
    from experiment.train import resolve_device

    HAVE_TORCH = True
except ImportError:  # pragma: no cover - environment dependent
    HAVE_TORCH = False

# Tiny CPU-friendly configuration.  Mirrors tests/test_real_run_driver.py so the
# base checkpoint (width 44 / 12 modes / 3 blocks) and the data split are fixed.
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

    def _patch_dirs(self, ckpt_dir, manifest_dir, max_bytes=er.MAX_CHECKPOINT_BYTES):
        manifest_path = os.path.join(manifest_dir, "checkpoints_manifest_test.json")
        return mock.patch.multiple(
            er,
            CHECKPOINT_DIR=ckpt_dir,
            MANIFEST_PATH=manifest_path,
            MAX_CHECKPOINT_BYTES=max_bytes,
        )

    def test_checkpoint_saved_and_loadable(self):
        with tempfile.TemporaryDirectory() as ckpt_dir, tempfile.TemporaryDirectory() as manifest_dir:
            with self._patch_dirs(ckpt_dir, manifest_dir):
                er._manifest_entries.clear()
                adapter = build_adapter(
                    "mlp_fm", self._base,
                    budget=self._cfg.budget,
                    n_qubits=self._cfg.n_qubits,
                    layers=self._cfg.layers,
                    safety_fraction=self._cfg.safety_fraction,
                ).to(self._device)
                returned = er._save_checkpoint(adapter, "mlp_fm", 0)
                self.assertEqual(returned, os.path.join(ckpt_dir, "real_mlp_fm_seed0.pt"))
                self.assertTrue(os.path.exists(returned))
                loaded = torch.load(returned, map_location="cpu", weights_only=True)
                self.assertEqual(set(loaded), set(adapter.state_dict()))
                for name in loaded:
                    self.assertTrue(torch.equal(loaded[name], adapter.state_dict()[name]))

    def test_checkpoint_never_overwritten(self):
        with tempfile.TemporaryDirectory() as ckpt_dir, tempfile.TemporaryDirectory() as manifest_dir:
            with self._patch_dirs(ckpt_dir, manifest_dir):
                er._manifest_entries.clear()
                adapter = build_adapter(
                    "mlp_fm", self._base,
                    budget=self._cfg.budget,
                    n_qubits=self._cfg.n_qubits,
                    layers=self._cfg.layers,
                    safety_fraction=self._cfg.safety_fraction,
                ).to(self._device)
                er._save_checkpoint(adapter, "mlp_fm", 0)
                path = os.path.join(ckpt_dir, "real_mlp_fm_seed0.pt")
                mtime = os.path.getmtime(path)
                content = open(path, "rb").read()
                self.assertIsNone(er._save_checkpoint(adapter, "mlp_fm", 0))
                self.assertEqual(os.path.getmtime(path), mtime)
                self.assertEqual(open(path, "rb").read(), content)

    def test_manifest_records_oversized_checkpoint(self):
        with tempfile.TemporaryDirectory() as ckpt_dir, tempfile.TemporaryDirectory() as manifest_dir:
            manifest_path = os.path.join(manifest_dir, "checkpoints_manifest_test.json")
            with mock.patch.multiple(
                er,
                CHECKPOINT_DIR=ckpt_dir,
                MANIFEST_PATH=manifest_path,
                MAX_CHECKPOINT_BYTES=0,
            ):
                er._manifest_entries.clear()
                adapter = build_adapter(
                    "mlp_fm", self._base,
                    budget=self._cfg.budget,
                    n_qubits=self._cfg.n_qubits,
                    layers=self._cfg.layers,
                    safety_fraction=self._cfg.safety_fraction,
                ).to(self._device)
                er._save_checkpoint(adapter, "mlp_fm", 0)
                self.assertEqual(len(er._manifest_entries), 1)
                entry = er._manifest_entries[0]
                self.assertEqual(entry["file"], "real_mlp_fm_seed0.pt")
                self.assertEqual(entry["size"], os.path.getsize(os.path.join(ckpt_dir, "real_mlp_fm_seed0.pt")))
                self.assertEqual(entry["sha256"], er._sha256_file(os.path.join(ckpt_dir, "real_mlp_fm_seed0.pt")))

    def test_no_manifest_for_small_checkpoint(self):
        with tempfile.TemporaryDirectory() as ckpt_dir, tempfile.TemporaryDirectory() as manifest_dir:
            manifest_path = os.path.join(manifest_dir, "checkpoints_manifest_test.json")
            with self._patch_dirs(ckpt_dir, manifest_dir):
                er._manifest_entries.clear()
                adapter = build_adapter(
                    "mlp_fm", self._base,
                    budget=self._cfg.budget,
                    n_qubits=self._cfg.n_qubits,
                    layers=self._cfg.layers,
                    safety_fraction=self._cfg.safety_fraction,
                ).to(self._device)
                er._save_checkpoint(adapter, "mlp_fm", 0)
                self.assertFalse(os.path.exists(manifest_path))

    def test_run_adapter_returns_record(self):
        with tempfile.TemporaryDirectory() as ckpt_dir, tempfile.TemporaryDirectory() as manifest_dir:
            with self._patch_dirs(ckpt_dir, manifest_dir):
                er._manifest_entries.clear()
                record = er.run_adapter(
                    "mlp_fm", 0, self._cfg, self._base, self._device, self._data
                )
                self.assertIsInstance(record, dict)
                self.assertEqual(record["adapter"], "mlp_fm")
                self.assertEqual(record["seed"], 0)
                self.assertIn(record["chosen_lr"], (1e-4, 3e-4, 1e-3, 3e-3))
                for key in ("val_metrics", "test_metrics"):
                    self.assertTrue(math.isfinite(record[key]["shock_relative_l2"]))
                er._pending_checkpoint["adapter"] = None
                er._pending_checkpoint["adapter_name"] = None
                er._pending_checkpoint["seed"] = None


if __name__ == "__main__":
    unittest.main()
