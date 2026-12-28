# Task #121 feasibility report — Qwen 3.5 9B and 4B (worker: vaibhav-laptop)

Branch: task/121-vaibhav-laptop. Git SHA: a513da93a6799611cb7f3fa3041d4cb173ce7ce3.
Machine: Windows, Python 3.12.10 (venv at C:\Users\vaibh\Documents\qhybrid-burgers\.venv), torch 2.14.1+cu130.
GPU: NVIDIA GeForce RTX 5050 Laptop, 8151 MiB VRAM (~8 GB), compute capability 12.0 (Blackwell), driver 591.91, CUDA 13.1 (nvidia-smi, Mon Dec 28 2026).

No existing files were edited. New files: glimmer_adapter/DESIGN.md and this report. Nothing was installed (TASK.md forbids installation). No adapter was trained and no result claims are made.

## Step 1 — git pull and unit tests

`git pull origin main`: already up to date (branch task/121-vaibhav-laptop == main).

`python -m unittest discover tests`:
- Ran 195 tests in 49.142s
- OK (skipped=2)

## Step 2 — docs read

Read AGENTS.md, docs/proposal.md, docs/schedule.md, docs/hardware.md. Relevant context: docs/schedule.md weeks 8-11 plan adapter work on 4-bit Muse Glimmer 1.5 with a narrow task versus parameter-matched LoRA; docs/proposal.md describes the quantum adapter / LoRA / Fourier-feature comparison on Burgers' equation. docs/hardware.md describes a workstation purchase plan (not this laptop).

## Step 3 — Qwen 3.5 9B and 4B: public facts (direct Hugging Face URL fetches only; no web search tool used)

Note: "Qwen 3.5" is not a published model family. The public family is Qwen3 (Qwen/Qwen3-*, paper arxiv:2505.09388, tag "qwen3"). No model or family named "Qwen 3.5" was found; the closest public match for "Qwen 3.5 4B" is Qwen/Qwen3-4B.

### Qwen 3.5 4B → Qwen/Qwen3-4B (FOUND)

- Where published: https://huggingface.co/Qwen/Qwen3-4B (official Qwen organization)
- Files page: https://huggingface.co/Qwen/Qwen3-4B/tree/main
- License: apache-2.0, https://huggingface.co/Qwen/Qwen3-4B/blob/main/LICENSE
- Gated: false — weights obtainable without login, token, or payment (API field "gated": false)
- Parameter count: 4,022,468,096 total (~4.02B) — from safetensors metadata in the model API
- Architecture: Qwen3ForCausalLM, model_type "qwen3" (decoder-only transformer); AutoModelForCausalLM (transformers API)
- Full precision (BF16): 3 x model-0000{1-3}-of-00003.safetensors, totalFileSize 8,045,014,819 bytes (~8.05 GB)
- 4-bit formats:
  - Official AWQ: https://huggingface.co/Qwen/Qwen3-4B-AWQ — quantization_config bits=4, quant_method=awq, totalFileSize 2,666,027,672 bytes (~2.67 GB), single model.safetensors; gated: false, apache-2.0
  - Official GGUF: https://huggingface.co/Qwen/Qwen3-4B-GGUF — gated: false, apache-2.0; Q4_K_M 2.5 GB, Q5_0 2.82 GB, Q5_K_M 2.89 GB, Q6_K 3.31 GB, Q8_0 4.28 GGUF Q4_K_M is 2.5 GB — under 10 GB
  - bitsandbytes NF4: not a published file format; it is a runtime 4-bit quantization (transformers load_in_4bit). No official Qwen NF4 repo found/checked; reported as runtime-only.
  - Official GPTQ: https://huggingface.co/Qwen/Qwen3-4B-GPTQ — returned 401, treated as not found (see caveat below)

### Qwen 3.5 9B → Qwen/Qwen3-9B (NOT FOUND)

- https://huggingface.co/api/models/Qwen/Qwen3-9B and https://huggingface.co/Qwen/Qwen3-9B both return HTTP 401.
- Caveat: in this environment a definitely-nonexistent control (https://huggingface.co/api/models/Qwen/Qwen3-99B) also returns 401, so 401 cannot be distinguished from "not found / requires auth" here. Reported as not found.
- There is no Qwen3-9B in the published Qwen3 family (public sizes: 0.6B, 1.7B, 4B, 8B, 14B, 32B, 235B-A22B). No source URL exists for a nonexistent model.

All source URLs are direct Hugging Face model/API/file pages; no web search tool was used, per TASK.md.

## Step 4 — installed libraries (no installation attempted)

| Library | Status |
|---|---|
| transformers | NOT INSTALLED |
| peft | NOT INSTALLED |
| bitsandbytes | NOT INSTALLED |
| accelerate | NOT INSTALLED |
| torch | 2.14.1+cu130 (CUDA available) |

bitsandbytes is missing. In addition, even if it were installed, bitsandbytes does not reliably support Windows + CUDA 13 / Blackwell (CC 12.0); its CUDA backend is Linux-focused, so the bitsandbytes-on-Blackwell path would need verification before any 4-bit NF4 loading could be attempted. Per TASK.md nothing was installed, so this could not be checked.

## Step 5 — 4-bit forward pass: NOT ATTEMPTED

Conditions for Qwen3-4B were met (gated: false; AWQ download ~2.67 GB and GGUF Q4_K_M 2.5 GB, both under 10 GB), but the forward pass could not be run because transformers and bitsandbytes are not installed and TASK.md forbids installing anything. No runner for GGUF (e.g. llama.cpp) is available either. Therefore no peak VRAM (torch.cuda.max_memory_allocated), load time, or tokens-per-second was recorded for either model.

For Qwen3-9B there is nothing to download/run because the weights were not found.

## Step 6 — design note

Created glimmer_adapter/DESIGN.md (new file only): adapter attachment points in Qwen3 (q_proj/k_proj/v_proj/o_proj and gate_proj/up_proj/down_proj inside each Qwen3DecoderLayer), parameter-matched LoRA setup, candidate narrow task (GSM8K-style exact match, or a Burgers-equation text task), expected VRAM budget on 8 GB for 4B (fits, ~2.5-2.67 GB weights 4-bit plus adapter/KV/overhead; expected not measured) and 9B (model not found; a 9B 4-bit model would be ~5-6 GB and tight on 8 GB), and open questions for the owner. DESIGN.md states clearly that Glimmer 1.5 was ruled out on memory (15-22 GB at 4-bit per TASK.md vs 8 GB on this RTX 5050 Laptop), with sources.

## Problems

1. Qwen 3.5 9B is not publicly found (Qwen/Qwen3-9B returns 401; no Qwen3-9B exists in the Qwen3 family). Step 3 reports it as "not found" and does not guess.
2. Step 5 forward pass blocked: transformers, peft, bitsandbytes, accelerate all missing; installation forbidden by TASK.md. bitsandbytes Windows + Blackwell (CC 12.0) support is additionally uncertain/unverified.
3. HF API returns 401 both for inaccessible/gated models and (apparently) for nonexistent ones in this environment (control Qwen3-99B also 401), so "not found" vs "gated" could not be distinguished for Qwen3-9B or Qwen3-4B-GPTQ.
4. No experiment was run, so per AGENTS.md rule 5 no JSON experiment record exists under results/ (nothing to record; no training or inference was performed).

## Not tested

- Any 4-bit model loading, forward pass, peak VRAM, load time, or tokens/sec (blocked by missing libraries + no-install rule).
- bitsandbytes NF4 on Windows + Blackwell (library not installed; installation forbidden).
- GGUF inference via llama.cpp (no runner installed).
- Qwen3-9B anything (weights not found).
- Adapter training on either model (out of scope for this task; no claims made).

## Test counts

`python -m unittest discover tests`: 195 tests, OK (skipped=2), 49.142s. No failures.
