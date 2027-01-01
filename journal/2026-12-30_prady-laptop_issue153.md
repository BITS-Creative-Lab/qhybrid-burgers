# 2026-12-30 prady-laptop - issue #153: Check what the registered base checksum e18705c8 actually hashes (module vs file), read-only (prady-laptop)

- worker: prady-laptop (Windows, GPU: NVIDIA GeForce RTX 4060 Laptop GPU)
- base: main @ f37da93
- models tried: nvidia/nvidia/nemotron-3.5-super-vl-120b-a12b, nvidia/nvidia/nemotron-3.5-super-vl-120b-a12b
- finished with: nvidia/nvidia/nemotron-3.5-super-vl-120b-a12b
- wall time: 9.8 min
- python: 3.12.12

## Agent output (tail)

```
dd" to track)

Done. Task #153 is complete (read-only; no commit made).

## Summary

**Finding:** `e18705c8` is the SHA-256 of the **loaded model parameters**, not the file bytes — confirmed by direct computation.

**Evidence:**
- `_sha256_module` (`experiment/train.py:121`) hashes `module.state_dict()` tensors (name + shape + raw bytes, sorted by name, moved to CPU) — never the `.pt` file.
- `experiment/real_run.py` imports this same function (line 55) and verifies the base against pinned `e18705c8` before/after every run (lines 388, 449). `noise_mitigation.py` on task/147 uses the identical function.
- My temp script (deleted) loaded `base_w44_m12_b3_s1200_seed0.pt` with `load_base_instrumented` and hashed with `_sha256_module`:
  - CPU: `e18705c8...` (= pinned, ≠ file hash)
  - GPU (CUDA 12.4): `e18705c8...` (= pinned, ≠ file hash); CPU == GPU
- File hash (Get-FileHash): `53EAEF74...` (matches task background, differs from e18705c8)
- All 3 inspected records (quantum_fm seeds 0/5/9) record `e18705c8` as before/after with `base_unchanged=true`, matching my computed value.

**Yes/no:** existing function on loaded checkpoint → e18705c8? **YES**. e18705c8 = file hash? **NO**.

**Report:** `results/REPORT_module_hash_prady-laptop.md` (only untracked file; `git status` otherwise clean, temp script deleted, pycache gitignored).

**Not established:** cross-torch-version reproducibility (records span torch 2.6/2.14 on different GPUs); root cause for why e18705c8 was registered.

```
