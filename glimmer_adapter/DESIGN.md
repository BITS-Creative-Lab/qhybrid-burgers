# Design note: Qwen3.5 4B/9B feasibility and adapter attachment (Task #121)

Worker: `arjun-laptop`. Date: 2026-12-28.
This note is a feasibility check and design note only: **no adapter was trained, no forward pass was run, and no claim about any hypothesis result is made**.

## 1. Glimmer 1.5 ruled out on memory

Muse Glimmer 1.5 was ruled out for this 8 GB laptop on memory grounds:

- `TASK.md` (Task #121, Goal) states that 4-bit Muse Glimmer 1.5 needs about **15-22 GB of VRAM**, so it does not fit an 8 GB laptop GPU.
- `docs/schedule.md` line 9 records the original weeks 8-11 plan: "Adapter on 4-bit Muse Glimmer 1.5, narrow task, versus parameter-matched LoRA".
- `docs/proposal.md` line 5 records the original plan to "test the same adapter on 4-bit Muse Glimmer 1.5".

No external Muse Glimmer page was requested or fetched in this task; the 15-22 GB figure is the statement in `TASK.md`.

## 2. Fetched facts about Qwen3.5-4B and Qwen3.5-9B

All facts below come from direct URL fetches on 2026-12-28 (no web search was used). Every row cites its source URL.

### 2.1 Licence and repository tags

| Fact | Qwen/Qwen3.5-4B | Qwen/Qwen3.5-9B |
|---|---|---|
| Licence | `apache-2.0` ([model page](https://huggingface.co/Qwen/Qwen3.5-4B)) | `apache-2.0` ([model page](https://huggingface.co/Qwen/Qwen3.5-9B)) |
| Pipeline tag | Image-Text-to-Text ([model page](https://huggingface.co/Qwen/Qwen3.5-4B)) | Image-Text-to-Text ([model page](https://huggingface.co/Qwen/Qwen3.5-9B)) |
| Library / format tags | Transformers, Safetensors, `qwen3_5`, conversational ([model page](https://huggingface.co/Qwen/Qwen3.5-4B)) | Transformers, Safetensors, `qwen3_5`, conversational ([model page](https://huggingface.co/Qwen/Qwen3.5-9B)) |
| Parameter count on model card | "Number of Parameters: 4B" ([model page](https://huggingface.co/Qwen/Qwen3.5-4B)) | "Number of Parameters: 9B" ([model page](https://huggingface.co/Qwen/Qwen3.5-9B)) |
| "Model size" shown in Safetensors panel | 5B params ([model page](https://huggingface.co/Qwen/Qwen3.5-4B)) | 10B params ([model page](https://huggingface.co/Qwen/Qwen3.5-9B)) |
| Tensor types shown | BF16, F32 ([model page](https://huggingface.co/Qwen/Qwen3.5-4B)) | BF16, F32 ([model page](https://huggingface.co/Qwen/Qwen3.5-9B)) |

The model card also describes "Gated Delta Networks combined with sparse Mixture-of-Experts" ([Qwen3.5-4B model page](https://huggingface.co/Qwen/Qwen3.5-4B), [Qwen3.5-9B model page](https://huggingface.co/Qwen/Qwen3.5-9B)). The fetched `config.json` text for these two sizes shows `intermediate_size` and `mlp_only_layers: []` but does not show expert/router fields; whether these two sizes use MoE or a dense FFN is **not found** in the fetched `config.json`.

### 2.2 Architecture from `config.json`

Sources: [Qwen3.5-4B config.json](https://huggingface.co/Qwen/Qwen3.5-4B/blob/main/config.json), [Qwen3.5-9B config.json](https://huggingface.co/Qwen/Qwen3.5-9B/blob/main/config.json).

| Field | Qwen3.5-4B | Qwen3.5-9B |
|---|---|---|
| `architectures` | `["Qwen3_5ForConditionalGeneration"]` | `["Qwen3_5ForConditionalGeneration"]` |
| `model_type` (top level) | `qwen3_5` | `qwen3_5` |
| `text_config.model_type` | `qwen3_5_text` | `qwen3_5_text` |
| `vision_config.model_type` | `qwen3_5` | `qwen3_5` |
| `text_config.hidden_size` | 2560 | 4096 |
| `text_config.intermediate_size` | 9216 | 12288 |
| `text_config.num_hidden_layers` | 32 | 32 |
| `text_config.layer_types` | 32 entries: 24 `linear_attention`, 8 `full_attention`, pattern `linear, linear, linear, full` repeated 8 times (full attention at 1-based layers 4, 8, 12, 16, 20, 24, 28, 32) | same 32-entry pattern |
| `text_config.full_attention_interval` | 4 | 4 |
| `text_config.num_attention_heads` / `num_key_value_heads` / `head_dim` | 16 / 4 / 256 | 16 / 4 / 256 |
| `text_config.linear_conv_kernel_dim` | 4 | 4 |
| `text_config.linear_key_head_dim` / `linear_num_key_heads` | 128 / 16 | 128 / 16 |
| `text_config.linear_value_head_dim` / `linear_num_value_heads` | 128 / 32 | 128 / 32 |
| `text_config.attn_output_gate` | `true` | `true` |
| `text_config.mamba_ssm_dtype` | `float32` | `float32` |
| `text_config.attention_bias` / `attention_dropout` | `false` / `0.0` | `false` / `0.0` |
| `text_config.hidden_act` | `silu` | `silu` |
| `text_config.rms_norm_eps` | `1e-06` | `1e-06` |
| `text_config.vocab_size` | 248320 | 248320 |
| `text_config.max_position_embeddings` | 262144 | 262144 |
| `text_config.tie_word_embeddings` | `true` | `false` |
| `text_config.dtype` | `bfloat16` | `bfloat16` |
| `text_config.mtp_num_hidden_layers` / `mtp_use_dedicated_embeddings` | 1 / `false` | 1 / `false` |
| `text_config.mlp_only_layers` | `[]` | `[]` |
| `text_config.rope_parameters` | `mrope_interleaved: true`, `mrope_section: [11, 11, 10]`, `rope_type: "default"`, `rope_theta: 10000000`, `partial_rotary_factor: 0.25` | same |
| `vision_config.depth` | 24 | 27 |
| `vision_config.hidden_size` | 1024 | 1152 |
| `vision_config.intermediate_size` | 4096 | 4304 |
| `vision_config.out_hidden_size` | 2560 | 4096 |
| `vision_config.num_heads` / `num_position_embeddings` | 16 / 2304 | 16 / 2304 |
| `vision_config.patch_size` / `spatial_merge_size` / `temporal_patch_size` | 16 / 2 / 2 | 16 / 2 / 2 |
| `vision_config.hidden_act` | `gelu_pytorch_tanh` | `gelu_pytorch_tanh` |
| `image_token_id` / `video_token_id` | 248056 / 248057 | 248056 / 248057 |
| `vision_start_token_id` / `vision_end_token_id` | 248053 / 248054 | 248053 / 248054 |
| `eos_token_id` | 248044 | 248044 |
| `transformers_version` | `4.57.0.dev0` | `4.57.0.dev0` |

The 4B and 9B model cards also list: hidden layout `8 × (3 × (Gated DeltaNet → FFN) → 1 × (Gated Attention → FFN))`; context length 262,144 natively, extensible up to 1,010,000 tokens; 4B Gated DeltaNet 32 linear-attention heads for V and 16 for QK, Gated Attention 16 Q heads / 4 KV heads, head dimension 256, RoPE dimension 64, FFN intermediate dimension 9216, LM output 248320 tied to token embedding; 9B the same layout with hidden 4096, FFN intermediate 12288, LM output 248320 padded ([4B model page](https://huggingface.co/Qwen/Qwen3.5-4B), [9B model page](https://huggingface.co/Qwen/Qwen3.5-9B)).

### 2.3 Published file sizes

Source: [Qwen3.5-4B tree](https://huggingface.co/Qwen/Qwen3.5-4B/tree/main), [Qwen3.5-9B tree](https://huggingface.co/Qwen/Qwen3.5-9B/tree/main).

| File | Qwen3.5-4B | Qwen3.5-9B |
|---|---|---|
| Repository total shown | 9.34 GB | 19.3 GB |
| `model.safetensors-00001-of-0000N.safetensors` | 5.33 GB (of 2) | 5.28 GB (of 4) |
| `model.safetensors-00002-of-0000N.safetensors` | 3.99 GB | 5.34 GB |
| `model.safetensors-00003-of-00004.safetensors` | not present | 5.37 GB |
| `model.safetensors-00004-of-00004.safetensors` | not present | 3.33 GB |
| `model.safetensors.index.json` | 76.2 kB | 79.7 kB |
| `config.json` | 3.16 kB | 3.13 kB |
| `LICENSE` | 11.5 kB | 11.5 kB |
| `README.md` | 77.7 kB | 77.6 kB |
| `chat_template.jinja` | 7.76 kB | 7.76 kB |
| `tokenizer.json` | 12.8 MB | 12.8 MB |
| `tokenizer_config.json` | 16.7 kB | 16.7 kB |
| `vocab.json` | 6.72 MB | 6.72 MB |
| `merges.txt` | 3.35 MB | 3.35 MB |
| `preprocessor_config.json` | 390 Bytes | 390 Bytes |
| `video_preprocessor_config.json` | 385 Bytes | 385 Bytes |
| `.gitattributes` | 1.57 kB | 1.57 kB |

The Hugging Face tree pages also state that the model files are Safetensors with tensor types BF16 and F32 ([4B model page](https://huggingface.co/Qwen/Qwen3.5-4B), [9B model page](https://huggingface.co/Qwen/Qwen3.5-9B)).

### 2.4 4-bit formats found

- In the two Hugging Face repositories fetched, **no 4-bit files were found**: the tree listings contain only BF16/F32 safetensors and tokenizer/config files ([4B tree](https://huggingface.co/Qwen/Qwen3.5-4B/tree/main), [9B tree](https://huggingface.co/Qwen/Qwen3.5-9B/tree/main)). Both model pages link to a "Browse Quantizations" search (external community repositories); those external repositories were **not fetched** in this task ([4B model page](https://huggingface.co/Qwen/Qwen3.5-4B), [9B model page](https://huggingface.co/Qwen/Qwen3.5-9B)).
- On the Ollama tags page, these 4-bit tags were listed ([Ollama qwen3.5 tags](https://ollama.com/library/qwen3.5/tags)):
  - `qwen3.5:4b-q4_K_M`, 3.3 GB, digest `d8b0f5e9760c`
  - `qwen3.5:4b-mtp-q4_K_M`, 4.1 GB, digest `1a672101e149`
  - `qwen3.5:9b-q4_K_M`, 6.6 GB, digest `56671c2ab938`
  - `qwen3.5:9b-mtp-q4_K_M`, 9.0 GB, digest `bf0f1496db06`
  - `qwen3.5:4b-nvfp4` (labeled MLX), 4.0 GB, digest `61aa3858e9d3`
  - `qwen3.5:9b-nvfp4` (labeled MLX), 7.2 GB, digest `8218177ac78e`
  - `qwen3.5:9b-mtp-nvfp4` (labeled MLX), 7.6 GB, digest `a010df198560`
  - `qwen3.5:0.8b-nvfp4` (1.0 GB) and `qwen3.5:2b-nvfp4` (2.5 GB) are also listed but are other model sizes.
  - `int4` tags on that page were listed for `qwen3.5:27b-int4` (16 GB) and `qwen3.5:35b-a3b-int4` (20 GB), not for the 4B or 9B sizes.
  - The page also lists default tags `qwen3.5:4b` 3.3 GB - 4.0 GB and `qwen3.5:9b` 6.6 GB - 7.6 GB (with `qwen3.5:latest` mapping to 9b), 256K context, Text and Image input ([Ollama qwen3.5 tags](https://ollama.com/library/qwen3.5/tags)).
  - Licence on the Ollama page: not found on the fetched tags page. Parameter counts are only implied by tag names and the page subtitle; the Hugging Face model cards above are the source used for licence and parameter counts.

## 3. Environment on this worker and estimate status

Measured on this worker before writing this note:

- Python 3.12.10.
- Installed: `torch 2.11.0+cu128` with CUDA available, CUDA 12.8, 1 device, `NVIDIA GeForce RTX 5060 Laptop GPU`, `8151 MiB` total (`nvidia-smi`, driver 621.01). `TASK.md` describes the laptop as "RTX 5050 Laptop, 8 GB"; the device reported in this checkout is an RTX 5060 Laptop GPU with 8 GB. Both are 8 GB-class devices.
- **Not installed:** `transformers`, `peft`, `bitsandbytes`, `accelerate` (all `PackageNotFoundError`).
- Per `TASK.md` steps 4-5, nothing was installed and **no forward pass was attempted** because these packages are missing.

**All VRAM figures in this note are estimates, not measurements.** They must be labelled as estimates until the packages are installed and a real forward pass/training probe is run.

## 4. Where an adapter would attach in the real Qwen3.5 architecture

The following is derived from the fetched `config.json` fields (sources in section 2.2). Exact PyTorch module attribute names were not verified because `transformers` is not installed here; they must be checked against the Qwen3.5 implementation in Transformers before writing code.

### 4.1 Text decoder structure

Both Qwen3.5-4B and Qwen3.5-9B have 32 text layers (`num_hidden_layers: 32`). Each layer has a token mixer followed by an FFN, per the model card layout `8 × (3 × (Gated DeltaNet → FFN) → 1 × (Gated Attention → FFN))`:

- **24 linear-attention layers** (`layer_types`: `linear_attention`, Gated DeltaNet): config gives `linear_conv_kernel_dim: 4`, `linear_num_key_heads: 16`, `linear_key_head_dim: 128`, `linear_num_value_heads: 32`, `linear_value_head_dim: 128`, `mamba_ssm_dtype: float32`. These layers contain convolution/recurrent-state machinery in addition to linear projections.
- **8 full-attention layers** (`layer_types`: `full_attention`, at 1-based layers 4, 8, 12, 16, 20, 24, 28, 32): `num_attention_heads: 16`, `num_key_value_heads: 4`, `head_dim: 256`, `attention_bias: false`, `attn_output_gate: true`.
- **FFN/MLP** in every layer: `hidden_size` to `intermediate_size` (`silu` activation): 2560 -> 9216 for 4B, 4096 -> 12288 for 9B. `mlp_only_layers: []`.
- **Embeddings / head:** `vocab_size: 248320`, `tie_word_embeddings: true` for 4B and `false` for 9B. `max_position_embeddings: 262144` (RoPE/MRoPE parameters as in section 2.2).
- **Vision encoder:** `vision_config` exists in both configs (depth 24/27, hidden 1024/1152, out_hidden_size 2560/4096). The 4B/9B model pages describe the models as "Causal Language Model with Vision Encoder" and show a `--language-model-only` vLLM option that "skips the vision encoder and multimodal profiling to free up memory" ([4B model page](https://huggingface.co/Qwen/Qwen3.5-4B), [9B model page](https://huggingface.co/Qwen/Qwen3.5-9B)).
- **MTP:** `mtp_num_hidden_layers: 1`, `mtp_use_dedicated_embeddings: false` in both configs.

### 4.2 Recommended attachment point and alternatives

For the weeks 8-11 adapter comparison, the primary recommendation is a **residual adapter on the frozen text-decoder hidden stream** (a feature/stream adapter at a fixed hook point, e.g. the final text hidden state before the LM head or the output of a fixed decoder layer), with interface width `H = hidden_size` (2560 for 4B, 4096 for 9B):

- It works on **all 32 layers' output** without depending on the different internals of linear_attention (Gated DeltaNet convolution/recurrent state) and full_attention layers.
- It uses the same tensor interface as the existing feature-map adapters in `experiment/models.py` (a residual added to a hidden feature map), so the quantum, Fourier, MLP and LoRA controls can be placed at exactly the same hook point.
- It is text-only and does not require touching the vision encoder; for a text-only narrow task, consider skipping the vision tower (as the model pages' `--language-model-only` option describes) to save memory.

Alternative per-layer attachment points, if the owner prefers standard LoRA-style weight perturbations:

- **Full-attention projections** (8 of 32 layers only): the config implies query output width `num_attention_heads * head_dim = 16 * 256 = 4096`, key/value output width `num_key_value_heads * head_dim = 4 * 256 = 1024`, input width `hidden_size` (2560 for 4B, 4096 for 9B). Because `attn_output_gate: true`, an output-gate projection may also exist; its exact module names/shapes are **not found** from `config.json` alone.
- **FFN/MLP projections** (all 32 layers): input width `hidden_size` (2560/4096), intermediate width `intermediate_size` (9216/12288). Exact gate/up/down module names are not in `config.json`; verify in Transformers.
- **Linear-attention/Gated DeltaNet projections** (24 of 32 layers): config implies key width `linear_num_key_heads * linear_key_head_dim = 16 * 128 = 2048`, value width `linear_num_value_heads * linear_value_head_dim = 32 * 128 = 4096`, plus kernel-size-4 convolution and `mamba_ssm_dtype: float32` state. Adapter code would need to handle the recurrence/conv state; not recommended as the first attachment point without checking the Transformers implementation.

## 5. Parameter-matched LoRA setup for comparison

Sources for the existing budgets: `experiment/PREREGISTRATION.md` (line 37: 5,000 trainable parameters, 5% tolerance) and `experiment/PREREGISTRATION_ADDENDUM_1.md` (line 55/87: 300 trainable parameters for the feature-map adapters, with rank granularity noted for `lora_fm`). Those budgets were set for the Burgers FNO width 44, not for Qwen3.5 hidden widths.

Proposed comparison setup (design only, no training):

1. **Same hook point and same trainable-parameter count.** Put the LoRA control at the same text-decoder hidden-stream interface as the feature adapter, `x` of width `H = hidden_size` (2560 for 4B, 4096 for 9B), and use a low-rank residual `delta = B A x` with `A` shape `(r, H)` and `B` shape `(H, r)`, no bias. Trainable parameters = `2 * H * r` (zero-initialise `B`, so the initial residual is zero; keep the base 4-bit weights frozen). This is the same construction as `LoRAFeatureMapAdapter` in `experiment/models.py` (line 760), with `H` from the Qwen config instead of width 44.
2. **Choose the budget and rank explicitly.** At the existing 300-parameter addendum budget, a hidden-stream LoRA cannot be parameter-matched on Qwen3.5: `2 * H * r` is 5120 parameters at `r=1` for 4B (`H=2560`) and 8192 parameters at `r=1` for 9B (`H=4096`) (design arithmetic from the config hidden sizes). At the original 5,000 budget, 4B `r=1` gives 5120 (2.4% over) but 9B `r=1` gives 8192 (63.8% over). The owner must choose a budget (or tolerance) large enough that rank granularity is acceptable, or match total parameters across several targeted linear projections instead of one hidden stream.
3. **Alternative if LoRA must be on layer weights:** standard LoRA on a frozen Linear weight of shape `(out_features, in_features)` with rank `r` has `r * (in_features + out_features)` trainable parameters (no bias, since `attention_bias: false`). Using config-derived dimensions (design arithmetic, module names not yet verified):
   - Full-attention query projection: 4B `r * (2560 + 4096) = 6656 r`; 9B `r * (4096 + 4096) = 8192 r`.
   - Full-attention key/value projection: 4B `r * (2560 + 1024) = 3584 r`; 9B `r * (4096 + 1024) = 5120 r`.
   - FFN down-projection (`intermediate_size -> hidden_size`): 4B `r * (9216 + 2560) = 11776 r`; 9B `r * (12288 + 4096) = 16384 r`.
   - If applied to multiple layers, multiply by the number of layers; choose the number of layers/rank to land as close as possible to the quantum adapter's trainable count and report the actual counts and relative difference (as the existing addendum does).
4. **Equal training protocol.** Same optimizer, step count, batch size, data order, learning-rate grid and validation selection for the quantum adapter and LoRA control; freeze and checksum-verify the 4-bit base weights; only adapter parameters receive gradients. Keep LoRA scaling `alpha/r` fixed and report it; do not tune LoRA beyond the shared LR grid.
5. **Exact parameter accounting.** Report the actual trainable scalar count from the instantiated modules (do not rely on the formulas above) and state whether any adapter is outside the agreed tolerance.

## 6. Candidate narrow task (candidate only; not run)

A candidate task for weeks 8-11 is a **short-prompt, single-token binary classification** task:

- Input: short text prompts (target maximum 128 tokens) generated by a fixed seeded script, e.g. short lists of integers with the question "Is the sum even?" answered with a single token `yes` or `no` (or an equivalent deterministic short classification rule).
- Splits: fixed train/validation/test splits with recorded seeds; test used once; metric = accuracy (and optionally loss) on the held-out split.
- Why: text-only, short sequences and one-token labels keep KV-cache/activation memory small enough to fit the 8 GB estimate for 4B; no external dataset licence is needed; a frozen base can be compared to a small feature adapter and parameter-matched LoRA/controls.
- This is a candidate for owner approval only. Whether a synthetic generated task is acceptable instead of a small public benchmark, and which exact rule/dataset to use, is an open question.

## 7. Estimated VRAM budget on 8 GB for 4B and 9B (ESTIMATES, NOT MEASURED)

No forward pass was run because `transformers`, `peft`, `bitsandbytes` and `accelerate` are missing. The figures below are **estimates** based on published 4-bit Ollama file sizes (section 2.4) and the published HF sizes (section 2.3), with explicit assumptions. Ollama tag sizes are on-disk GGUF footprints, not PyTorch training VRAM, so they are used only as a rough weight-memory scale.

Assumptions for the estimates: text-only task, short sequence length (about <=128 tokens), frozen 4-bit base weights, small adapter (thousands to ~100k parameters) with optimizer state only for the adapter, batch size 1-2, gradient checkpointing if available, and leaving margin for runtime/display overhead on an 8151 MiB device.

| Model | Published 4-bit weight size (Ollama, source URL) | Estimated training working memory (activations, KV cache, adapter, optimizer, CUDA overhead) | Estimated total VRAM | Estimated headroom on 8 GB (8151 MiB) | Estimate verdict |
|---|---|---|---|---|---|
| Qwen3.5-4B | `qwen3.5:4b-q4_K_M` 3.3 GB; default `qwen3.5:4b` 3.3-4.0 GB; `4b-mtp-q4_K_M` 4.1 GB ([Ollama tags](https://ollama.com/library/qwen3.5/tags)) | ~0.5-1.5 GB (short text, frozen base, small adapter) | ~4.0-5.5 GB, plus up to ~1-2 GB if HF/bitsandbytes leaves embeddings/norms/vision buffers in bf16 (unmeasured) | roughly 1.5-3.5 GB in the optimistic case; tighter if embeddings/vision are not 4-bit | **Likely feasible with room for a small adapter, estimate only** |
| Qwen3.5-9B | `qwen3.5:9b-q4_K_M` 6.6 GB; default `qwen3.5:9b` 6.6-7.6 GB; `9b-mtp-q4_K_M` 9.0 GB ([Ollama tags](https://ollama.com/library/qwen3.5/tags)) | ~0.5-1.5 GB (short text, frozen base, small adapter) | ~7.1-9.1 GB, plus any unquantized bf16 embeddings/vision buffers (9B has `tie_word_embeddings: false`; unmeasured) | roughly 0 to negative; weights alone approach the 8 GB capacity | **Likely no comfortable room to train an adapter on 8 GB; estimate only; `9b-mtp-q4_K_M` 9.0 GB exceeds 8 GB on file size alone** |

Additional notes on the estimates:

- The 4B `tie_word_embeddings: true` and 9B `tie_word_embeddings: false` difference from `config.json` matters for unquantized embedding/LM-head memory; it is not included as a measured value here.
- The `nvfp4 MLX` tags (4.0 GB for 4B, 7.2 GB for 9B) are reported as found on the Ollama page; they are labelled MLX there, and usability/format compatibility on this Windows/NVIDIA laptop was not tested or verified.
- No 4-bit Hugging Face `bitsandbytes` NF4 measurement exists here; the actual training VRAM must be measured after installing `transformers`, `peft`, `bitsandbytes` and `accelerate` (which was not allowed in this task).

## 8. Open questions for the owner

1. **Hardware label:** `TASK.md` says RTX 5050 Laptop 8 GB, while this worker's runtime reports an RTX 5060 Laptop GPU with 8151 MiB. Should the design note/report be written for the observed GPU or is the target machine the RTX 5050? Does the 9B decision change between them (both were 8 GB-class in `docs/hardware.md`/existing reports)?
2. **Package installation:** `transformers`, `peft`, `bitsandbytes` and `accelerate` are not installed and `TASK.md` forbids installing them here. Is a follow-up task allowed to install them and run one short 4-bit forward pass/training probe to replace the estimates with measured peak VRAM, load time and tokens/second?
3. **Attachment point:** Confirm whether the primary adapter should be a hidden-stream residual on the frozen text decoder (works across all 32 layers; same interface as existing feature adapters) or per-layer LoRA on the 8 full-attention layers vs FFN across all 32 layers; also whether to skip the vision encoder for the text-only narrow task.
4. **Trainable-parameter budget and tolerance:** The addendum budget of 300 parameters and the original budget of 5,000 parameters are both smaller than a single rank-1 hidden-stream LoRA on Qwen3.5 (5120 params for 4B, 8192 for 9B, design arithmetic). Which budget/tolerance should be used for Qwen3.5, and should matching be per hidden-stream or summed across selected layers?
5. **Quantization path:** Is the intended 4-bit path Hugging Face `bitsandbytes` NF4 for training, or Ollama GGUF (inference-oriented)? Which layers (embeddings, LM head, vision tower) stay in higher precision, and does the license/format meet the project requirements? No login, token or payment prompt was seen on the fetched public Hugging Face pages, but no download was attempted, so gated/authenticated access was not tested.
6. **9B on 8 GB:** If measured VRAM confirms no headroom for 9B adapter training on 8 GB, should 9B be dropped for the laptop and reserved for the cloud-hardware run mentioned in `docs/schedule.md` week 12-15 ("if access is confirmed")?
7. **Narrow task:** Approve or replace the candidate synthetic single-token binary classification task; specify dataset licence, size, exact metric, seeds, and whether a public benchmark subset is required instead.
8. **Documentation updates:** `docs/proposal.md` and `docs/schedule.md` still name 4-bit Muse Glimmer 1.5. This task allowed new files only, so those files were not edited; should a follow-up update them to record the Qwen3.5 replacement?

## 9. Sources

Direct URL fetches (2026-12-28, no web search):

- https://huggingface.co/Qwen/Qwen3.5-4B
- https://huggingface.co/Qwen/Qwen3.5-9B
- https://huggingface.co/Qwen/Qwen3.5-4B/blob/main/config.json
- https://huggingface.co/Qwen/Qwen3.5-9B/blob/main/config.json
- https://huggingface.co/Qwen/Qwen3.5-4B/tree/main
- https://huggingface.co/Qwen/Qwen3.5-9B/tree/main
- https://ollama.com/library/qwen3.5/tags

Local repository files read:

- `AGENTS.md`, `TASK.md`, `docs/proposal.md`, `docs/schedule.md`, `docs/hardware.md`
- `experiment/PREREGISTRATION.md`, `experiment/PREREGISTRATION_ADDENDUM_1.md`, `experiment/models.py`
