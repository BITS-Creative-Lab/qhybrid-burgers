# Qwen 3.5 9B / 4B feasibility check — design-note prep

Task #121 (replaces #103), worker `vaibhav-laptop`. Branch `task/121-vaibhav-laptop`.
Goal: determine whether Qwen 3.5 9B and Qwen 3.5 4B (4-bit) fit an RTX 5050 Laptop (8 GB) with room to train a small adapter, for the quantum-adapter weeks 8-11 in docs/schedule.md. No adapter training; no result claims.

## 1. Step 1 — sync and test suite

Commands run (PowerShell, repo root):

```
git pull origin main
python -m unittest discover tests
```

Output:

```
From https://github.com/BITS-Creative-Lab/qhybrid-burgers
 * branch            main       -> FETCH_HEAD
Already up to date.
```

```
Ran 195 tests in 48.475s

OK (skipped=2)
```

Branch `task/121-vaibhav-laptop` is up to date with `origin/main`; no merge was needed. Test suite: 195 tests, 0 failures, 2 skipped.

## 2. Local environment (as found; nothing installed)

PowerShell only. Python 3.12.10. Relevant packages checked by import (no installs attempted, per task rules):

| Package | Installed? | Version |
|---|---|---|
| torch | yes | 2.14.1+cu130 |
| transformers | no | — |
| peft | no | — |
| bitsandbytes | no | — |
| accelerate | no | — |

GPU (via torch): `torch.cuda.is_available() == True`; device `NVIDIA GeForce RTX 5050 Laptop GPU`; `torch.cuda.get_device_properties(0).total_memory` = 8.55 GB (RTX 5050 Laptop is an 8 GB-class Blackwell GPU; Windows WDDM reserves part of this, so usable VRAM is less). `nvidia-smi` is not usable from this shell (pipeline failed), so no driver/CUDA version string was captured.

Conclusion: none of transformers, peft, bitsandbytes, accelerate is installed, and per the task rules nothing may be installed. A 4-bit forward pass with bitsandbytes/transformers is therefore impossible on this machine as-is.

## 3. Step 3 — public facts about Qwen 3.5 9B and 4B

All facts below come from the public Hugging Face model pages (fetched directly; the web-search tool was unavailable during this task). Where a fact could not be verified, it is marked `not found`; nothing is guessed.

### Qwen 3.5-9B

| Fact | Value | Source URL |
|---|---|---|
| Where weights published | Hugging Face, `Qwen/Qwen3.5-9B` (Transformers/Safetensors format; also Base variant `Qwen/Qwen3.5-9B-Base`) | https://huggingface.co/Qwen/Qwen3.5-9B |
| Licence | apache-2.0 | https://huggingface.co/Qwen/Qwen3.5-9B (page header "License: apache-2.0") |
| Gated / login required? | No — files list as downloadable ("Safe"), direct resolve links shown; apache-2.0 | https://huggingface.co/Qwen/Qwen3.5-9B/tree/main |
| Parameter count | 9 B language-model parameters (HF UI reports "Model size 10B params" including vision encoder); 32 layers; hidden 4096; vocab 248320 padded; FFN intermediate 12288; MTP trained | https://huggingface.co/Qwen/Qwen3.5-9B (Model Overview) |
| Architecture | Causal language model with vision encoder (image-text-to-text); hidden layout 8 × (3 × (Gated DeltaNet → FFN) → 1 × (Gated Attention → FFN)); Gated Attention: 16 Q heads / 4 KV heads, head dim 256, RoPE dim 64; Gated DeltaNet: 32 V heads / 16 QK heads, head dim 128; multimodal RoPE (mrope_section [11,11,10]) | https://huggingface.co/Qwen/Qwen3.5-9B (Model Overview) |
| Context length | 262,144 natively, extensible up to 1,010,000 | https://huggingface.co/Qwen/Qwen3.5-9B |
| Published file sizes (BF16 safetensors, 4 shards) | 5.28 GB + 5.34 GB + 5.37 GB + 3.33 GB = ~19.3 GB total | https://huggingface.co/Qwen/Qwen3.5-9B/tree/main |
| 4-bit formats available | No official Qwen 4-bit release found. Community quantizations: GGUF (e.g. `bartowski/Qwen_Qwen3.5-9B-GGUF`: Q4_K_M 6.17 GB, Q4_K_S 5.86 GB, Q4_0 5.74 GB, IQ4_XS 5.50 GB, BF16 18.41 GB), MLX 4-bit (`mlx-community/Qwen3.5-9B-OptiQ-4bit`), 961 quantized models listed under the base model. bitsandbytes NF4 / GPTQ / AWQ official releases: not found. | https://huggingface.co/bartowski/Qwen_Qwen3.5-9B-GGUF ; https://huggingface.co/models?other=base_model:quantized:Qwen/Qwen3.5-9B |

### Qwen 3.5-4B

| Fact | Value | Source URL |
|---|---|---|
| Where weights published | Hugging Face, `Qwen/Qwen3.5-4B` (also Base `Qwen/Qwen3.5-4B-Base`) | https://huggingface.co/Qwen/Qwen3.5-4B |
| Licence | apache-2.0 | https://huggingface.co/Qwen/Qwen3.5-4B |
| Gated / login required? | No — same as above | https://huggingface.co/Qwen/Qwen3.5-4B/tree/main |
| Parameter count | 4 B language-model parameters (HF UI reports "Model size 5B params" including vision encoder); 32 layers; hidden 2560; vocab 248320 tied; FFN intermediate 9216; MTP trained | https://huggingface.co/Qwen/Qwen3.5-4B (Model Overview) |
| Architecture | Same family as 9B (Gated DeltaNet + sparse MoE-style hybrid layout, Gated Attention, vision encoder) | https://huggingface.co/Qwen/Qwen3.5-4B |
| Context length | 262,144 natively, extensible up to 1,010,000 | https://huggingface.co/Qwen/Qwen3.5-4B |
| Published file sizes (BF16 safetensors, 2 shards) | 5.33 GB + 3.99 GB = ~9.34 GB total | https://huggingface.co/Qwen/Qwen3.5-4B/tree/main |
| 4-bit formats available | No official Qwen 4-bit release found. Community quantizations: GGUF (e.g. `bartowski/Qwen_Qwen3.5-4B-GGUF`: Q4_K_M 3.01 GB, Q4_K_S 2.85 GB, Q4_0 2.78 GB, IQ4_XS 2.67 GB, BF16 8.67 GB), MLX 4-bit (`mlx-community/Qwen3.5-4B-OptiQ-4bit`), 976 quantized models listed. bitsandbytes NF4 / GPTQ / AWQ official releases: not found. | https://huggingface.co/bartowski/Qwen_Qwen3.5-4B-GGUF ; https://huggingface.co/models?other=base_model:quantized:Qwen/Qwen3.5-4B |

### Access and download assessment

- Weights obtainable without login, token, or payment: YES for both (apache-2.0, direct download links on HF, no gated notice on the model pages). Download was NOT attempted (nothing may be installed, and no framework is present to load the weights).
- 4-bit download under 10 GB: YES for community GGUF 4-bit (3.01 GB for 4B Q4_K_M; 6.17 GB for 9B Q4_K_M). The official BF16 downloads are 9.34 GB (4B, just under 10 GB but BF16, not 4-bit) and 19.3 GB (9B, over 10 GB).

## 4. Step 5 — 4-bit forward pass

**Not performed.** Reasons:
1. `transformers`, `peft`, `bitsandbytes`, and `accelerate` are all absent, and the task rules forbid installing anything.
2. Without those libraries there is no way to load 4-bit weights or run a forward pass, so `torch.cuda.max_memory_allocated`, load time, and tokens/second were not measured for either model.
3. Downloads were not attempted (19.3 GB / 9.34 GB official BF16; no installable loader available anyway).

## 5. Expected VRAM budget on 8 GB (estimates only — NOT measured)

RTX 5050 Laptop: 8 GB VRAM (torch reports 8.55 GB total; Windows WDDM reservation reduces usable memory, roughly 7–8 GB allocatable). All figures below are back-of-envelope expectations from published file sizes; none were measured.

| Model | 4-bit weights (GGUF Q4_K_M) | Expected inference peak (short text prompt) | Expected LoRA adapter training peak | Fits 8 GB? |
|---|---|---|---|---|
| Qwen 3.5-4B | ~3.0 GB | ~4–5 GB (weights + activations + small KV cache) | ~5–7 GB (adapter params/gradients/optimizer states are tiny; added backward-pass activations) | Yes, with room |
| Qwen 3.5-9B | ~6.2 GB (+vision encoder) | ~7–8 GB (little headroom; vision encoder adds weight) | Likely exceeds 8 GB without gradient checkpointing / CPU offload (backward activations on a 9B hybrid model) | Tight / likely no for training |

Note: Qwen 3.5 is vision-language, so loading via `AutoModelForMultimodalLM` also loads the vision encoder (HF reports "10B params" / "5B params" model size, above the 9B / 4B language-model counts), which increases the estimates above.

## 6. Problems encountered

- Web search tool cancelled repeatedly; all model facts were taken from direct Hugging Face URL fetches instead.
- `nvidia-smi` not usable from this shell; driver/CUDA version not recorded (torch reports CUDA via `2.14.1+cu130` build).
- `transformers`, `peft`, `bitsandbytes`, `accelerate` missing; no installs permitted, so step 5 could not be executed.
- `bitsandbytes` Windows + Blackwell (RTX 5050, compute capability 12.0) support could not be verified locally because the package is not installed and may not be installed; community reports indicate Windows support is unofficial and recent Blackwell support requires a recent bitsandbytes/CUDA 12.x — flagged as an open question, not a claim.

## 7. Not tested

- Any model download, load, or forward pass (no library installed, none may be installed).
- bitsandbytes NF4/4-bit loading on Windows + Blackwell.
- Actual peak VRAM, load time, tokens/second for either model.
- Actual LoRA/adapter training memory on either model.
- Whether the installed/pinnable transformers version supports Qwen 3.5's Gated DeltaNet architecture (model card points at latest transformers main).

Deliverable produced: `glimmer_adapter/DESIGN.md` (adapter design note).