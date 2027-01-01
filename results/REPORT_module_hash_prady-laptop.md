# Task #153 Report: registered base checksum e18705c8 — module hash vs file hash

Worker: prady-laptop
Branch: task/153-prady-laptop
Repo: BITS-Creative-Lab/qhybrid-burgers
Commit after `git pull origin main`: `37526126` (= origin/main, merge of PR #142 "docs/go-nogo-decision")
Working tree: clean (only this new report added; temp script deleted and pre-existing tracked file restored)

## Scope / rules observed
- Read-only: no training, no optimizer steps, no `.pt` writes, no edits to existing files, no git config changes, no commits to main.
- No web search. PowerShell only. Temp script written under the repo (relative path `_temp_module_hash_check.py`, since the sandbox forbids absolute/`%TEMP%` paths), run, then deleted.
- No hypothesis stated unless outputs prove it.

## Step 1 — git pull
`git pull origin main` fast-forwarded HEAD `8b604b4` -> `37526126` (origin/main). Recorded above.

## Step 2 — Checksum functions in experiment/real_run.py and helpers

### `_sha256_module` — the function used for base verification

Location: `experiment/train.py:121-130` (imported into `experiment/real_run.py` at line 55 as `from experiment.train import _sha256_module`). An identical copy also exists in `experiment/headroom.py:447-455`.

```python
def _sha256_module(module: torch.nn.Module) -> str:
    """Stable SHA-256 over every tensor in ``module.state_dict()``."""
    digest = hashlib.sha256()
    state = module.state_dict()
    for name in sorted(state):
        tensor = state[name].detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tuple(tensor.shape)).encode("utf-8"))
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()
```

Plain-words description of what it hashes:
- It hashes the **loaded module's in-memory parameters**, i.e. `module.state_dict()`, NOT the `.pt` file bytes.
- Tensors are taken in **sorted order by parameter name**.
- For each tensor it feeds three byte inputs to the digest, in this order:
  1. the parameter name, UTF-8 encoded;
  2. the shape tuple, rendered via `str(tuple(tensor.shape))`, UTF-8 encoded;
  3. the **raw contiguous bytes** of the tensor values, via `tensor.numpy().tobytes()`.
- Before hashing, each tensor is `detach().cpu().contiguous()` — moved to CPU, made contiguous, grad detached. The dtype is preserved as stored (no dtype conversion); `.tobytes()` serializes the tensor's actual dtype byte layout.
- Device: explicitly moved to CPU before hashing, so CPU vs GPU loading does not change the bytes hashed (modulo any floating-point representation differences introduced at load time).

### `_sha256_file` — file-bytes hash (NOT used for base verification)

Location: `experiment/real_run.py:198-203`. Reads the file in 1 MiB chunks. Defined in real_run but only used for the ignored-checkpoints manifest (`experiment/real_run.py:252`), never for the pinned base check.

### How the base checkpoint is loaded (loader used by real_run and train)

Location: `experiment/headroom.py:417-436` (`load_base_instrumented`, called by `experiment/real_run.py:387` and `real_run.py:41`); it delegates to `_load_checkpoint` from `experiment/train.py:145-150`.

```python
def load_base_instrumented(config: TrainConfig, device: torch.device):
    """Load the frozen base operator from its checkpoint."""
    path = base_checkpoint_path(config)
    ...
    from .train import _load_checkpoint
    checkpoint = _load_checkpoint(path, device)
    saved = checkpoint.get("config", {})
    base = BaseOperator(
        width=int(saved.get("width", config.width)),
        modes=int(saved.get("modes", config.modes)),
        blocks=int(saved.get("blocks", config.blocks)),
    ).to(device)
    base.load_state_dict(checkpoint["state_dict"])
    base.eval()
    base.requires_grad_(False)
    return base
```

```python
def _load_checkpoint(path: str, device: torch.device):
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except TypeError:  # older torch without ``weights_only``
        return torch.load(path, map_location=device)
```

Notes from reading the code:
- `pretrain_base` (`experiment/train.py:239-261`) saves a **dict** `{"state_dict": ..., "config": ..., "params": ..., "val_loss": ..., ...}` via `torch.save`. So the `.pt` file is a pickled container around `state_dict` plus metadata; its bytes therefore differ from the raw state_dict tensor bytes.
- `resolved device` for real_run: `resolve_device(config.device)` → CUDA if available else CPU (`experiment/train.py:110-113`); real_run refuses to run CPU when CUDA is present (`experiment/real_run.py:378-384`).
- Defaults that select this exact checkpoint: `experiment/headroom.py` `TrainConfig` defaults `width=44, modes=12, blocks=3, base_steps=1200, base_seed=0` → `results/exp/checkpoints/base_w44_m12_b3_s1200_seed0.pt`. `experiment/models.py:29-31` confirms `DEFAULT_WIDTH=44, DEFAULT_MODES=12, DEFAULT_BLOCKS=3`. The checkpoint file exists in the repo.
- Pinned value in real_run: `BASE_CHECKPOINT_SHA256 = "e18705c8227f272a8c595486ae6515f5eb28cf340c7ddc912f72bd01190109a4"` (`experiment/real_run.py:58-60`). Verified before every run (`real_run.py:388-393`) and after all runs (`real_run.py:449-454`).

## Step 3 — task/147 branch `experiment/noise_mitigation.py`

Fetched `origin/task/147-vaibhav-laptop` and read `experiment/noise_mitigation.py` via `git show origin/task/147-vaibhav-laptop:experiment/noise_mitigation.py`.

- It imports the same function: `from experiment.train import _load_checkpoint, _sha256_module, resolve_device`.
- `verify_base_checksum(base, label)` calls `_sha256_module(base)` and raises `RuntimeError` if it != `BASE_CHECKPOINT_SHA256` (`e18705c8...`), mirroring real_run.

**Answer: YES — `noise_mitigation.py` uses the SAME function (`_sha256_module` from `experiment.train`) as `experiment/real_run.py`.**

## Step 4 — Temp script: load with real_run's loader, hash with real_run's existing function

Script (`_temp_module_hash_check.py`, now deleted):

```python
import torch
from experiment.headroom import TrainConfig, load_base_instrumented
from experiment.real_run import _sha256_module

PINNED = "e18705c8227f272a8c595486ae6515f5eb28cf340c7ddc912f72bd01190109a4"
FILE_SHA = "53eaef74dd9352373514d0386d35acf9cfa3ac6f856b33ca445d40cc8c4ec77b"
...
base = load_base_instrumented(config, device)   # device = "cpu" or "cuda"
h = _sha256_module(base)
```

Environment: torch 2.6.0+cu124; CUDA available True; CUDA version 12.4; 1 GPU (NVIDIA GeForce RTX 4060 Laptop GPU).

| Device | Computed `_sha256_module(base)` | Equals pinned e18705c8? | Equals file sha 53eaef74? |
|---|---|---|---|
| cpu | e18705c8227f272a8c595486ae6515f5eb28cf340c7ddc912f72bd01190109a4 | YES | NO |
| cuda | e18705c8227f272a8c595486ae6515f5eb28cf340c7ddc912f72bd01190109a4 | YES | NO |

CPU vs GPU agree: YES (identical hash on both).

## Step 5 — File SHA-256 (Get-FileHash)

`Get-FileHash -Algorithm SHA256 results/exp/checkpoints/base_w44_m12_b3_s1200_seed0.pt` →
`53EAEF74DD9352373514D0386D35ACF9CFA3AC6F856B33CA445D40CC8C4EC77B`

This matches the value stated in the task background and differs from e18705c8.

## Step 6 — Three per-seed records (results/exp/real/, adapter quantum_fm, not edited)

| Seed | base_checksum_before | base_checksum_after | base_unchanged | torch_version | cuda_version | gpu_name |
|---|---|---|---|---|---|---|
| 0 | e18705c8227f272a8c595486ae6515f5eb28cf340c7ddc912f72bd01190109a4 | e18705c8227f272a8c595486ae6515f5eb28cf340c7ddc912f72bd01190109a4 | true | 2.6.0+cu124 | 12.4 | NVIDIA GeForce RTX 4060 Laptop GPU |
| 5 | e18705c8227f272a8c595486ae6515f5eb28cf340c7ddc912f72bd01190109a4 | e18705c8227f272a8c595486ae6515f5eb28cf340c7ddc912f72bd01190109a4 | true | 2.14.1+cu130 | 13.0 | NVIDIA GeForce RTX 5050 Laptop GPU |
| 9 | e18705c8227f272a8c595486ae6515f5eb28cf340c7ddc912f72bd01190109a4 | e18705c8227f272a8c595486ae6515f5eb28cf340c7ddc912f72bd01190109a4 | true | 2.14.1+cu130 | 13.0 | NVIDIA GeForce RTX 5050 Laptop GPU |

All three records equal `e18705c8...` for both before and after, and `base_unchanged = true`. Each recorded value **equals the value I computed in step 4** (`e18705c8...` on both CPU and GPU). All three share git_sha `bfff3fcaf07701d5337d5f1a340fbbb8f4f15bbe`.

## Evidence summary

Outputs show (facts only, no claimed cause):
- The existing function `_sha256_module` from `experiment.train` (re-exported by `experiment/real_run`) applied to the **loaded** base checkpoint returns exactly `e18705c8227f272a8c595486ae6515f5eb28cf340c7ddc912f72bd01190109a4`, on both CPU and GPU, and the two agree.
- The same function does **not** return the file hash: the `.pt` file SHA-256 is `53EAEF74DD9352373514D0386D35ACF9CFA3AC6F856B33CA445D40CC8C4EC77B`, which differs from e18705c8.
- All three inspected per-seed records record `e18705c8...` as `base_checksum_before`/`base_checksum_after` with `base_unchanged = true`, matching my computed value.

Clear yes/no:
- Does the existing function applied to the loaded checkpoint return e18705c8? **YES** (verified directly on CPU and GPU).
- Is e18705c8 the file hash? **NO** (file hash is 53eaef74).
- Does `_sha256_module` hash the loaded module parameters rather than the file bytes? **YES** — it iterates `state_dict()` tensors (name + shape + raw bytes); it never opens the `.pt` file.

Plain-words conclusion supported by outputs: e18705c8 is the SHA-256 of the base model's loaded parameters (state_dict tensors, name+shape+raw bytes, sorted by name, on CPU), computed by `_sha256_module`, and is intentionally distinct from the `.pt` file's byte hash (53eaef74), because the file is a pickled container (`state_dict` + config + metadata) produced by `torch.save`.

## Not established

- Cross-machine/version reproducibility: the three records were produced under torch 2.6.0+cu124 (seed 0) and torch 2.14.1+cu130 (seeds 5, 9) on different GPUs (RTX 4060 vs RTX 5050 Laptop), yet all record identical e18705c8. My run used torch 2.6.0+cu124 / CUDA 12.4 / RTX 4060 Laptop GPU and reproduced e18705c8 on CPU and GPU. I did not test whether torch 2.14.1+cu130 reproduces the same value, so identical output across torch/CUDA versions is not established by my run alone (the algorithm is deterministic given identical tensors, but tensor values could differ across versions if the checkpoint were regenerated — it was not; only loading was tested).
- Why the file hash differs from e18705c8 beyond the code observation: I observed from `pretrain_base` that the file wraps `state_dict` plus config/metadata in a pickled dict, which explains the byte difference, but I did not independently verify the pickle-level byte composition.
- No claim is made about any root cause for why e18705c8 was registered; only that the existing loader + `_sha256_module` reproduces it exactly, while the file hash does not.

## Step 7 — cleanup

Temp script `_temp_module_hash_check.py` deleted. `git status` is clean (working tree matches HEAD; `experiment/__pycache__` is gitignored). No edits to existing files, no checkpoints written, no commits.
