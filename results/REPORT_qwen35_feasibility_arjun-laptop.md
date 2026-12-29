# Report: Task #121 — Qwen3.5 9B and 4B feasibility check and adapter design note (arjun-laptop)

## Specs / environment

- Worker: `arjun-laptop`
- Branch: `task/121-arjun-laptop` (starting commit `6e74323c562f2bc9662c7b24abc5912d8c6e5f11`)
- Date: 2026-12-28
- Python: 3.12.10
- GPU observed: `NVIDIA GeForce RTX 5060 Laptop GPU`, 8151 MiB total, driver 621.01, CUDA available; `torch 2.11.0+cu128`, CUDA 12.8, 1 device.
- `TASK.md` describes the laptop as "RTX 5050 Laptop, 8 GB"; this worker's runtime reports an RTX 5060 Laptop GPU with 8 GB. Both are 8 GB-class devices; the discrepancy is recorded under Problems.
- Packages checked (no installs): `torch 2.11.0+cu128` installed; `transformers`, `peft`, `bitsandbytes`, `accelerate` **NOT INSTALLED** (`PackageNotFoundError`).
- No forward pass, no model download, no 4-bit quantization and no adapter training were performed. No hypothesis claim is made. No experiment JSON record was written because no experiment was run.
- New files only: `glimmer_adapter/DESIGN.md` and this report. No existing file, test, `experiment/PREREGISTRATION*.md`, `burgers/`, `agent/` or `.github/` file was edited.

## Commands run and outputs

1. `git pull origin main`
   - Output: `From https://github.com/BITS-Creative-Lab/qhybrid-burgers` / `* branch main -> FETCH_HEAD` / `Already up to date.`

2. `python -m unittest discover tests` (initial run)
   - Output summary: `Ran 195 tests in 68.512s` / `OK (skipped=2)`.
   - ResourceWarnings from existing tests were printed; no test failed or errored.

3. Read `AGENTS.md`, `docs/proposal.md`, `docs/schedule.md`, `docs/hardware.md` (and for context `experiment/PREREGISTRATION*.md`, `experiment/models.py`, `docs/HARDWARE_SPEC_DRAFT.md`, `docs/REPORT_DRAFT.md`).

4. Fetched the seven required direct URLs (no web search tool was used):
   - https://huggingface.co/Qwen/Qwen3.5-4B
   - https://huggingface.co/Qwen/Qwen3.5-9B
   - https://huggingface.co/Qwen/Qwen3.5-4B/blob/main/config.json
   - https://huggingface.co/Qwen/Qwen3.5-9B/blob/main/config.json
   - https://huggingface.co/Qwen/Qwen3.5-4B/tree/main
   - https://huggingface.co/Qwen/Qwen3.5-9B/tree/main
   - https://ollama.com/library/qwen3.5/tags

5. Package check command (PowerShell):
   ```
   python -c "import importlib.metadata as m
   for p in ['transformers','peft','bitsandbytes','accelerate','torch']:
       try: print(p, m.version(p))
       except Exception as e: print(p, 'NOT INSTALLED', type(e).__name__)"
   ```
   - Output:
     ```
     transformers NOT INSTALLED PackageNotFoundError
     peft NOT INSTALLED PackageNotFoundError
     bitsandbytes NOT INSTALLED PackageNotFoundError
     accelerate NOT INSTALLED PackageNotFoundError
     torch 2.11.0+cu128
     ```

6. GPU check commands:
   - `python -c "import torch; ..."` -> `torch 2.11.0+cu128`, `cuda_available True`, `cuda_version 12.8`, `device_count 1`, `device_name NVIDIA GeForce RTX 5060 Laptop GPU`, `total_memory_gb 7.93`
   - `nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv` -> `NVIDIA GeForce RTX 5060 Laptop GPU, 8151 MiB, 621.01`

7. Wrote `glimmer_adapter/DESIGN.md` (new file) with adapter attachment, parameter-matched LoRA setup, candidate narrow task, estimate VRAM budgets, Glimmer memory ruling, open questions and sources.

8. Final test rerun before finishing:
   ```
   python -m unittest discover tests 2>&1 | Select-String -Pattern 'Ran [0-9]+ tests|^OK|^FAILED|skipped='
   ```
   - Output: `Ran 195 tests in 68.205s` / `OK (skipped=2)`; exit code 0. **0 failed, 0 errors, 2 skipped.**

## Results (fetched facts and design note summary)

Full details, tables and every source URL are in `glimmer_adapter/DESIGN.md`. Key fetched facts:

### Licence and parameter count

- Licence for both `Qwen/Qwen3.5-4B` and `Qwen/Qwen3.5-9B`: `apache-2.0` (https://huggingface.co/Qwen/Qwen3.5-4B, https://huggingface.co/Qwen/Qwen3.5-9B).
- Model-card "Number of Parameters": 4B for Qwen3.5-4B, 9B for Qwen3.5-9B; Safetensors "Model size" panel shows 5B params / 10B params (same two URLs).

### Architecture from config.json

Sources: https://huggingface.co/Qwen/Qwen3.5-4B/blob/main/config.json and https://huggingface.co/Qwen/Qwen3.5-9B/blob/main/config.json.

- Both: `architectures: ["Qwen3_5ForConditionalGeneration"]`, `model_type: "qwen3_5"`, text `model_type: "qwen3_5_text"`, vision `model_type: "qwen3_5"`.
- Both: 32 text layers; `layer_types` has 32 entries = 24 `linear_attention` + 8 `full_attention`, pattern 3 linear + 1 full repeated 8 times; `full_attention_interval: 4`.
- 4B: `hidden_size: 2560`, `intermediate_size: 9216`, `tie_word_embeddings: true`.
- 9B: `hidden_size: 4096`, `intermediate_size: 12288`, `tie_word_embeddings: false`.
- Both: `num_attention_heads: 16`, `num_key_value_heads: 4`, `head_dim: 256`, `attn_output_gate: true`, `attention_bias: false`, `linear_conv_kernel_dim: 4`, `linear_num_key_heads: 16`, `linear_key_head_dim: 128`, `linear_num_value_heads: 32`, `linear_value_head_dim: 128`, `mamba_ssm_dtype: "float32"`, `vocab_size: 248320`, `max_position_embeddings: 262144`, `hidden_act: "silu"`, `rms_norm_eps: 1e-06`, `mlp_only_layers: []`, `mtp_num_hidden_layers: 1`, `mtp_use_dedicated_embeddings: false`, `dtype: "bfloat16"`, `transformers_version: "4.57.0.dev0"`.
- Vision config: 4B depth 24 / hidden 1024 / intermediate 4096 / out_hidden_size 2560; 9B depth 27 / hidden 1152 / intermediate 4304 / out_hidden_size 4096; both patch_size 16, spatial_merge_size 2, temporal_patch_size 2, num_heads 16, num_position_embeddings 2304.
- MoE/expert fields: **not found** in the fetched `config.json` for these two sizes (the model card mentions "sparse Mixture-of-Experts", but the config fields fetched do not show expert/router fields).

### Published file sizes

Sources: https://huggingface.co/Qwen/Qwen3.5-4B/tree/main and https://huggingface.co/Qwen/Qwen3.5-9B/tree/main.

- 4B total 9.34 GB: safetensors shards 5.33 GB + 3.99 GB (2 shards); config 3.16 kB; LICENSE 11.5 kB; README 77.7 kB; chat_template 7.76 kB; tokenizer.json 12.8 MB; tokenizer_config 16.7 kB; vocab.json 6.72 MB; merges.txt 3.35 MB; index 76.2 kB; preprocessor 390 B; video preprocessor 385 B; .gitattributes 1.57 kB.
- 9B total 19.3 GB: safetensors shards 5.28 GB + 5.34 GB + 5.37 GB + 3.33 GB (4 shards); config 3.13 kB; LICENSE 11.5 kB; README 77.6 kB; chat_template 7.76 kB; tokenizer.json 12.8 MB; tokenizer_config 16.7 kB; vocab.json 6.72 MB; merges.txt 3.35 MB; index 79.7 kB; preprocessor 390 B; video preprocessor 385 B; .gitattributes 1.57 kB.
- Tensor types shown on model pages: BF16, F32.

### 4-bit formats found

- No 4-bit files in the two Hugging Face repositories: trees list only BF16/F32 safetensors and config/tokenizer files (sources above). The pages' "Browse Quantizations" links to external community repos were not fetched.
- Ollama page (https://ollama.com/library/qwen3.5/tags) listed 4-bit tags:
  - `qwen3.5:4b-q4_K_M` 3.3 GB (digest `d8b0f5e9760c`); `qwen3.5:4b-mtp-q4_K_M` 4.1 GB (`1a672101e149`)
  - `qwen3.5:9b-q4_K_M` 6.6 GB (`56671c2ab938`); `qwen3.5:9b-mtp-q4_K_M` 9.0 GB (`bf0f1496db06`)
  - `qwen3.5:4b-nvfp4` (MLX) 4.0 GB (`61aa3858e9d3`); `qwen3.5:9b-nvfp4` (MLX) 7.2 GB (`8218177ac78e`); `qwen3.5:9b-mtp-nvfp4` (MLX) 7.6 GB (`a010df198560`)
  - Also default tags `qwen3.5:4b` 3.3-4.0 GB, `qwen3.5:9b` 6.6-7.6 GB, `qwen3.5:latest` = 9b 6.6-7.6 GB; `int4` only for 27b (16 GB) and 35b-a3b (20 GB).

### Feasibility summary (estimates only; packages missing)

- `glimmer_adapter/DESIGN.md` states clearly that Muse Glimmer 1.5 was ruled out on memory, citing `TASK.md` (about 15-22 GB VRAM at 4-bit, does not fit 8 GB), `docs/schedule.md` line 9 and `docs/proposal.md` line 5.
- Design note recommends a text-decoder hidden-stream residual adapter (interface width `hidden_size`: 2560 for 4B, 4096 for 9B) as primary, with full-attention/FFN/linear-attention alternatives documented from config fields; includes parameter-matched LoRA formulas and budget caveats; proposes a candidate short-prompt single-token binary classification narrow task; lists open questions for the owner.
- **Estimated** 4B 4-bit budget: likely fits 8 GB with room for a small adapter (rough estimate ~4.0-5.5 GB total before any unquantized bf16 buffers). **Estimated** 9B 4-bit budget: likely tight/no comfortable training headroom on 8 GB (rough estimate ~7.1-9.1 GB total; `9b-mtp-q4_K_M` is 9.0 GB on file size alone). All VRAM figures are labelled estimates, not measured.

## Problems

- `transformers`, `peft`, `bitsandbytes` and `accelerate` are not installed; per `TASK.md` step 4 nothing was installed, and per step 5 no forward pass was attempted. All VRAM figures are therefore estimates, not measurements; load time, peak VRAM and tokens per second are not measured.
- Hardware mismatch: `TASK.md` says "RTX 5050 Laptop, 8 GB", while runtime queries report `NVIDIA GeForce RTX 5060 Laptop GPU`, 8151 MiB. Recorded for owner confirmation.
- Ollama tags are GGUF/MLX files, not verified as trainable PyTorch checkpoints; their listed sizes were used only as rough weight-memory estimates. `nvfp4 MLX` usability on this Windows/NVIDIA laptop was not verified.
- Existing test suite prints ResourceWarnings and temporary-directory paths; all tests still pass (0 failures, 0 errors, 2 skipped).
- `docs/proposal.md` and `docs/schedule.md` still mention Muse Glimmer 1.5; per "new files only" they were not edited; listed as an open question.

## Not tested

- No forward pass, no model download, no 4-bit conversion/quantization, no peak VRAM measurement, no load-time or tokens-per-second measurement.
- No adapter training, no LoRA/quantum/Fourier/MLP comparison, no narrow-task run, no hypothesis result.
- No Hugging Face community quantizations fetched; no gated/login/token/payment check (no prompt was seen on fetched public pages, but no download was attempted).
- No external Muse Glimmer page fetched or independently verified; the 15-22 GB figure is from `TASK.md`.
- Exact module attribute names and tensor shapes for Qwen3.5 in Transformers were not verified by importing the model code (`transformers` missing); config field names/shapes are reported as found.
- No safetensors header inspection for actual parameter count or exact tensor dtypes; only published model-card and tree-page facts were recorded.
