# Report: Task #143 — Qwen3.5-4B install and measured forward pass (arjun-laptop)

## Summary

- Worker: `arjun-laptop`; branch `task/143-arjun-laptop`; date 2026-12-30.
- Model: `Qwen/Qwen3.5-4B` (Apache-2.0), loaded in 4-bit NF4 with bitsandbytes in a new virtual environment `.venv-qwen`.
- The existing experiment environment was **not** modified: system Python still has `torch 2.11.0+cu128` and still has no `transformers`, `peft`, `bitsandbytes` or `accelerate`.
- One short fixed forward pass was run (10 input tokens). Peak PyTorch allocated VRAM: **3,332,551,168 bytes (3.104 GiB / 3,178 MiB)**; `nvidia-smi` memory used: **4,234 MiB after forward** (4,208 MiB after load) of 8,151 MiB total.
- Model load time: **14.195 s**. Forward pass time: **2.866 s**, **3.490 tokens/s** on the final run (earlier successful runs were slower; see Problems).
- Base weights: 9 selected tensors were hashed before and after the forward pass; all 9 hashes were identical.
- No adapter training was done and no claim about any hypothesis result is made. No parameter budget is chosen here; tables are given for the owner to choose.

Primary machine-readable record: `results/qwen35_measure_arjun-laptop_run5.json`.
Earlier preserved records (no result file was overwritten): `results/qwen35_measure_arjun-laptop.json` (attempt 1 error), `results/qwen35_measure_arjun-laptop_run2.json` (attempt 2 error), `results/qwen35_measure_arjun-laptop_run3.json`, `results/qwen35_measure_arjun-laptop_run4.json` (successful debug runs; see Problems).

Git SHA recorded in the primary JSON record: `cea2f1b1074043d220b9223c92418631fda02337` (the wrapper's WIP snapshot at measurement time; task started from `8b604b4`).

## Specs / environment

- OS/worker: Windows, worker `arjun-laptop`.
- Observed GPU: `NVIDIA GeForce RTX 5060 Laptop GPU`, 8,151 MiB total, driver `621.01`, CUDA available. (`TASK.md` says "RTX 5050 Laptop, 8 GB"; the runtime reports RTX 5060 Laptop GPU, same 8 GB class.)
- CUDA device memory reported by PyTorch: 8,518,369,280 bytes.
- System RAM observed: 25,459,679,232 bytes (~23.7 GiB).
- Existing environment (untouched): Python 3.12.10, `torch 2.11.0+cu128`, CUDA 12.8; `transformers`, `peft`, `bitsandbytes`, `accelerate` not installed there.
- New virtual environment: `.venv-qwen` (created with `python -m venv .venv-qwen`; excluded locally in `.git/info/exclude` along with `.hf_cache_qwen/` and `.run_qwen/`; the repo `.gitignore` was not edited).
- Model cache: `.hf_cache_qwen` (relative; under `HF_HOME=.hf_cache_qwen`), excluded locally in `.git/info/exclude`.
- New files only: this report, the JSON records listed above, and ignored helper/cache directories. No existing tracked file was edited.

### Versions installed in `.venv-qwen`

Key versions: Python `3.12.10`, torch `2.11.0+cu128` (CUDA 12.8), `transformers 5.27.1`, `peft 0.22.0`, `bitsandbytes 0.51.0`, `accelerate 1.16.0`, `huggingface_hub 2.8.0`, `safetensors 0.8.0`.

Full `pip freeze` output in `.venv-qwen`:

```text
accelerate==1.16.0
annotated-doc==0.0.7
annotated-types==0.9.0
anyio==4.17.0
bitsandbytes==0.51.0
click==8.5.1
colorama==0.4.6
filelock==4.6.1
fsspec==2026.9.0
h11==0.16.0
hf-xet==1.8.2
httpcore2==2.18.4
httpx2==2.18.4
huggingface_hub==2.8.0
idna==3.22
Jinja2==3.1.6
kernels==0.19.3
markdown-it-py==4.4.0
MarkupSafe==3.0.3
mdurl==0.1.2
mpmath==1.3.0
networkx==3.7
numpy==2.6.0
packaging==26.4
peft==0.22.0
psutil==7.2.2
pydantic==2.14.4
pydantic_core==2.50.5
Pygments==2.21.1
PyYAML==6.0.5
regex==2026.12.32
rich==15.0.0
safetensors==0.8.0
setuptools==78.1.0
shellingham==1.5.4
sympy==1.14.0
tokenizers==0.23.3
tomlkit==0.15.3
torch==2.11.0+cu128
tqdm==4.70.2
transformers==5.27.1
truststore==0.10.5
typer==0.32.0
typing-inspection==0.4.5
typing_extensions==4.16.0
```

## Commands run and outputs

1. `git pull origin main`
   - Output: `From https://github.com/BITS-Creative-Lab/qhybrid-burgers` / `* branch main -> FETCH_HEAD` / `Already up to date.`

2. `python -m unittest discover tests`
   - Initial run: `Ran 195 tests in 76.654s` / `OK (skipped=2)`; exit code 0 when captured directly (0 failed, 0 errors, 2 skipped).
   - Final rerun before finishing: `Ran 195 tests in 89.311s` / `OK (skipped=2)`; exit code 0 (0 failed, 0 errors, 2 skipped).

3. Read `AGENTS.md`, `TASK.md`, `docs/schedule.md`, `docs/hardware.md`, `glimmer_adapter/DESIGN.md`, `results/REPORT_qwen35_feasibility_arjun-laptop.md`, and relevant parts of `experiment/models.py` and `experiment/PREREGISTRATION_ADDENDUM_1.md`.

4. Direct URL check before download (no web search): fetched `https://huggingface.co/Qwen/Qwen3.5-4B/tree/main`.
   - Repository total shown: **9.34 GB** (under the 12 GB limit).
   - Files shown: `model.safetensors-00001-of-00002.safetensors` 5.33 GB, `model.safetensors-00002-of-00002.safetensors` 3.99 GB, `model.safetensors.index.json` 76.2 kB, `config.json` 3.16 kB, `LICENSE` 11.5 kB, `README.md` 77.7 kB, `chat_template.jinja` 7.76 kB, `tokenizer.json` 12.8 MB, `tokenizer_config.json` 16.7 kB, `vocab.json` 6.72 MB, `merges.txt` 3.35 MB, `preprocessor_config.json` 390 Bytes, `video_preprocessor_config.json` 385 Bytes, `.gitattributes` 1.57 kB.
   - Page showed `License: apache-2.0` and public files; no login, token or payment prompt was shown (no prompt occurred).
   - Download command (PowerShell, relative cache):
     ```powershell
     $env:HF_HOME = ".hf_cache_qwen"; $env:HF_HUB_DISABLE_TELEMETRY = "1"
     .\.venv-qwen\Scripts\python.exe -c "from huggingface_hub import snapshot_download; p=snapshot_download('Qwen/Qwen3.5-4B', token=False, allow_patterns=['*.json','*.safetensors','*.txt','*.jinja','LICENSE','*.md']); print('DOWNLOAD_PATH', p)"
     ```
   - Output: 13 files fetched in 11m22s; `DOWNLOAD_PATH` ended under `.hf_cache_qwen\hub\models--Qwen--Qwen3.5-4B\snapshots\851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`. Warnings only: unauthenticated HF request warning and Windows symlink warning.

5. Environment creation and installs:
   ```powershell
   python -m venv .venv-qwen
   .\.venv-qwen\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu128
   .\.venv-qwen\Scripts\python.exe -m pip install transformers peft bitsandbytes accelerate
   ```
   - Installed torch `2.11.0+cu128` (matching the CUDA 12.8 GPU build), then transformers `5.27.1`, peft `0.22.0`, bitsandbytes `0.51.0`, accelerate `1.16.0` and dependencies (full list above).

6. Verification in the new venv:
   ```powershell
   .\.venv-qwen\Scripts\python.exe -c "import torch, transformers, peft, bitsandbytes, accelerate, huggingface_hub; ..."
   ```
   Output: `torch 2.11.0+cu128`, `cuda_available True`, `cuda 12.8`, device `NVIDIA GeForce RTX 5060 Laptop GPU`, `transformers 5.27.1`, `peft 0.22.0`, `bitsandbytes 0.51.0`, `accelerate 1.16.0`, `huggingface_hub 2.8.0`.

7. Measurement command (final successful run):
   ```powershell
   .\.venv-qwen\Scripts\python.exe .run_qwen\measure_qwen35_4b.py --out results/qwen35_measure_arjun-laptop_run5.json --quant 4bit --prompt "The quick brown fox jumps over the lazy dog."
   ```
   - Script output: `{"out": "results/qwen35_measure_arjun-laptop_run5.json", "status": "success", "wall_time_s": 33.71385729999997}`.
   - Script settings: `BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)`, `device_map={"": 0}`, `low_cpu_mem_usage=True`, `use_kernels=False`, `use_cache=False`, `torch.inference_mode()`, `torch.manual_seed(0)`.
   - Script emitted: `causal_conv1d_fn` falling back to reference PyTorch (no `causal_conv1d`), `chunk_gated_delta_rule` falling back to reference PyTorch (no `flash-linear-attention`), and `triton not found` warning from torch flop counter.

## Measured results

### Model load and forward pass (primary record `results/qwen35_measure_arjun-laptop_run5.json`)

| Measurement | Value |
|---|---|
| GPU memory used before load (`nvidia-smi`) | 904 MiB / 8,151 MiB |
| Model load time (`from_pretrained`, incl. 4-bit quantization) | 14.195 s |
| Allocated after load (`torch.cuda.memory_allocated`) | 3,302,098,432 bytes = 3.075 GiB = 3,149 MiB |
| Peak allocated during load (`torch.cuda.max_memory_allocated`) | 3,324,461,056 bytes = 3.096 GiB = 3,170 MiB |
| Max reserved after load (`torch.cuda.max_memory_reserved`) | 3,347,054,592 bytes = 3.117 GiB = 3,192 MiB |
| `nvidia-smi` memory used after load | 4,208 MiB / 8,151 MiB |
| Prompt | `The quick brown fox jumps over the lazy dog.` |
| Prompt tokens | 10 (`[760, 3841, 13477, 37550, 33075, 888, 279, 15217, 5388, 13]`) |
| Forward pass time (one pass, `use_cache=False`) | 2.866 s |
| Tokens per second (10 tokens / forward time) | 3.490 tokens/s |
| Allocated after forward | 3,315,585,024 bytes = 3.088 GiB = 3,162 MiB |
| Peak allocated during/after forward (`torch.cuda.max_memory_allocated`) | **3,332,551,168 bytes = 3.104 GiB = 3,178 MiB** |
| Peak overall (max of load peak and forward peak) | 3,332,551,168 bytes = 3.104 GiB = 3,178 MiB |
| Max reserved after forward | 3,361,734,656 bytes = 3.131 GiB = 3,206 MiB |
| `nvidia-smi` memory used after forward | **4,234 MiB / 8,151 MiB** |
| Logits | shape `[1, 10, 248320]`, dtype `torch.bfloat16`, all finite; abs max 19.75, mean -1.9996 |

Earlier successful runs of the same script gave: run3 load 14.817 s, forward 17.927 s (0.558 tok/s), peak allocated 3,332,551,168 bytes, nvidia-smi after forward 4,250 MiB; run4 load 16.016 s, forward 18.798 s (0.532 tok/s), peak allocated 3,332,551,168 bytes, nvidia-smi after forward 4,322 MiB. Peak memory was stable across runs; tokens/s varied likely due first-call/reference-fallback overhead (see Problems).

### Base-weight hash check (before vs after forward)

Method: SHA-256 over raw stored tensor bytes; for bitsandbytes `Params4bit` weights, raw quantized data plus `quant_state` tensors (`absmax`, `quant_map`, `state2`). All 9 selected hashes were identical before and after the forward pass (`hash_check.equal = true`, `changed = []`).

| Tensor | SHA-256 before = after |
|---|---|
| `model.language_model.embed_tokens.weight` | `52f360182ad6d518608a6233c77a227c722328dcc502733d2b5984887cb148de` |
| `model.language_model.layers.0.linear_attn.in_proj_qkv.weight` | `a528b9fd0dc9791c96030b482bb8ca0dec3e3b15a7d882a110756105d0fd6889` |
| `model.language_model.layers.0.linear_attn.out_proj.weight` | `f2d27c4b363c956ec98e173df28442b1c2ac04037a889c27b7dcf5dc139d547c` |
| `model.language_model.layers.3.self_attn.q_proj.weight` | `fb7086f5918356c57523b440646c7c1b336d3f47151845edfb113e3915fd4bac` |
| `model.language_model.layers.3.self_attn.o_proj.weight` | `35c0e6e9aa8ac73d42258946e8712c84cd6b8a84410b5ff66aa5f6a73b5d57fe` |
| `model.language_model.layers.0.mlp.gate_proj.weight` | `1f1e8af6e6125ab8f832585da234fe030abf87e01373395d25878082284d6e70` |
| `model.language_model.layers.0.mlp.down_proj.weight` | `dec12c17304512ebbda587240ab0e0499b202c7041041087478360d58ebe6df3` |
| `model.language_model.norm.weight` | `662e762baf21f8e0946645bc029d2965c9f6b72db79d461cd0dbdc7c52e4de69` |
| `model.visual.patch_embed.proj.weight` | `1beef6e3c15f3465998beb224a2e26aa66194cfe3d1f17009ade90d27a8521f6` |

## LoRA parameter-count table (counted, not trained)

Definitions from the loaded `config.json` / `text_config`: 32 text layers with `layer_types` = 24 `linear_attention` + 8 `full_attention` (pattern `linear, linear, linear, full` repeated 8 times; full attention at 1-based layers 4, 8, 12, 16, 20, 24, 28, 32). `hidden_size=2560`, `intermediate_size=9216`, `num_attention_heads=16`, `num_key_value_heads=4`, `head_dim=256`, `attn_output_gate=true`.

Actual module shapes found on the loaded model (logical `out x in`):

- Full-attention (`self_attn`, 8 layers): `q_proj` `8192 x 2560` (includes output gate), `k_proj` `1024 x 2560`, `v_proj` `1024 x 2560`, `o_proj` `2560 x 4096` -> 32 modules.
- Linear-attention (`linear_attn`, 24 layers): `in_proj_qkv` `8192 x 2560`, `in_proj_z` `4096 x 2560`, `in_proj_b` `32 x 2560`, `in_proj_a` `32 x 2560`, `out_proj` `2560 x 4096` -> 120 modules. (The `conv1d`, `dt_bias`, `A_log` and `norm` are not LoRA linear projections and were not counted.)
- MLP (`mlp`, all 32 layers): `gate_proj` `9216 x 2560`, `up_proj` `9216 x 2560`, `down_proj` `2560 x 9216` -> 96 modules.

Counts below are **actual trainable parameters** from PEFT `LoraConfig`/`get_peft_model` attached to the loaded 4-bit model (base frozen, `lora_alpha=r`, `lora_dropout=0`, `bias="none"`, exact module-name targeting), cross-checked against `r * (in_features + out_features)` per targeted module (all matched).

| Attach point | Modules | Rank 1 | Rank 2 | Rank 4 |
|---|---:|---:|---:|---:|
| Attention projections only — full_attention layers (`q_proj,k_proj,v_proj,o_proj`) | 32 | 196,608 | 393,216 | 786,432 |
| Attention projections only — linear_attention layers (`in_proj_qkv,in_proj_z,in_proj_b,in_proj_a,out_proj`) | 120 | 701,952 | 1,403,904 | 2,807,808 |
| **Attention projections only — both attention layer types** | **152** | **898,560** | **1,797,120** | **3,594,240** |
| **MLP projections only — all 32 layers** (`gate_proj,up_proj,down_proj`) | **96** | **1,130,496** | **2,260,992** | **4,521,984** |
| **Both — all attention projections + MLP projections** | **248** | **2,029,056** | **4,058,112** | **8,116,224** |
| (supplementary) full_attention projections + MLP projections | 128 | 1,327,104 | 2,654,208 | 5,308,416 |

### Small hidden-stream feature-map adapter for comparison

Using `QuantumFeatureMapAdapter` from `experiment/models.py` with width = `hidden_size` = 2560 and `n_qubits=6`; parameter formula `n_qubits * (2 * width + 1 + 3 * layers) + width` (encode + head + rotations):

| Hidden-stream quantum feature-map adapter | Trainable parameters |
|---|---:|
| width 2560, n_qubits 6, layers 1 | 33,304 |
| width 2560, n_qubits 6, layers 2 (`DEFAULT_LAYERS` in `experiment/models.py`) | **33,322** |

For reference only (not a budget recommendation): the experiment's `_quantum_fm_dims(300, 44)` helper selects `(300, n_qubits=2, layers=13)` at budget 300 on the original width 44; at width 44 and budget 5000 it selects `(4178, n_qubits=6, layers=200)` (layers capped at 200 in the helper). The owner chooses the Qwen3.5 parameter budget; no budget is recommended here.

## Source URLs

Direct URL fetched in this task (no web search used):

- `https://huggingface.co/Qwen/Qwen3.5-4B/tree/main` (file sizes, public access, licence label)

Model repository downloaded and used:

- `https://huggingface.co/Qwen/Qwen3.5-4B` (Hugging Face model ID `Qwen/Qwen3.5-4B`; local snapshot `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`, including its `config.json` and safetensors files)

Earlier task reference documents read locally: `glimmer_adapter/DESIGN.md`, `results/REPORT_qwen35_feasibility_arjun-laptop.md`.

## Problems

- **Attempt 1 failed during model load (not a bitsandbytes/VRAM failure):** transformers 5.27.1 auto-loaded Hugging Face `kernels` (`kernels-community/fla`, `kernels-community/einops`) and the `fla` kernel raised `ModuleNotFoundError: No module named 'triton'`. The exact error and traceback are preserved in `results/qwen35_measure_arjun-laptop.json`. No library was patched; the documented `from_pretrained(..., use_kernels=False)` option was used for subsequent runs so the model's reference PyTorch implementations run. `causal_conv1d_fn` and `chunk_gated_delta_rule` then logged fallback-to-reference-PyTorch messages.
- **Attempt 2 and earlier script bugs:** preserved in `results/qwen35_measure_arjun-laptop_run2.json` (model load, forward and hash succeeded; LoRA counting script initially included `linear_attn.norm` RMSNorm modules, which PEFT rejected with `ValueError: Target module Qwen3_5RMSNorm... is not supported`, then fixed in the new script). Run3/run4 JSON records are successful runs; their shape cross-check fields had script-summary bugs (packed bitsandbytes weight shape / comparison variable) corrected in run5; the actual PEFT counts matched `r*(in+out)` in all successful runs.
- **Slow/variable tokens/s:** the first successful runs had forward time 17.9-18.8 s (0.53-0.56 tok/s), while run5 had 2.866 s (3.49 tok/s). No warmup pass was run (task asked for one short forward pass); transformers reported reference PyTorch fallbacks for linear-attention kernels (`causal_conv1d` and `flash-linear-attention` not installed), which likely explains the slow/variable timing. The measured peak VRAM was stable (3,332,551,168 bytes) across runs.
- **Hardware label mismatch:** `TASK.md` describes an RTX 5050 Laptop 8 GB, while runtime reports `NVIDIA GeForce RTX 5060 Laptop GPU` with 8,151 MiB total (same as Task #121).
- **Hugging Face cache warnings:** unsupported symlinks on Windows produced a cache warning (files still downloaded normally); unauthenticated request warning was shown despite `token=False` (no login/prompt occurred).
- **Test suite output:** tests emit ResourceWarnings and temporary paths; all 195 tests pass (2 skipped, 0 failures, 0 errors) with exit code 0.
- **Intermediate artifacts:** multiple preserved result JSON files exist because earlier result files were never overwritten; the primary record is `results/qwen35_measure_arjun-laptop_run5.json`.

## Not tested

- **Qwen3.5-9B** was not tested, downloaded or loaded (explicitly excluded by `TASK.md`).
- **No adapter training** (LoRA or quantum/feature-map), no optimizer steps, no dataset/narrow-task run, no training VRAM measurement, and no hypothesis result or budget decision.
- **Output quality:** only a single forward pass was run; no generation (`generate` was not run), no quality/accuracy claims, no evaluation of generated text.
- **No bitsandbytes 4-bit failure/alternative path was triggered** (4-bit load and forward succeeded, so 8-bit/bf16 alternative was not run).
- **No multi-token/long-context or training memory test**; no measurement of vision-tower forward pass; vision weights were loaded/hashed only as part of the full checkpoint.
- **No Hugging Face community quantizations** (e.g. Ollama/GGUF) were tested; only the official repository `Qwen/Qwen3.5-4B` was loaded via bitsandbytes 4-bit.
