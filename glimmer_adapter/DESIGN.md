# Glimmer 1.5 Adapter Design Note

**Context:** Task #103 feasibility check (weeks 8-11 of docs/schedule.md): put the quantum adapter on 4-bit Muse Glimmer 1.5 for a narrow task, against a parameter-matched LoRA. This is a design note only — no adapter code written, no training run, no results claimed.

## Source of truth for the base model

Muse Glimmer 1.5 is published by Meta Inc. (Meta Superintelligence Labs) on Hugging Face under the org `meta-models`:

- Base repo: https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B (full-precision BF16 weights)
- 4-bit NVFP4 repo: https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4
- 4-bit INT4 repo: https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4
- Getting started: https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/main/GETTING_STARTED.md
- Papers: https://arxiv.org/abs/2504.13181 (perception encoder), https://arxiv.org/abs/2609.19969

Public facts from the model card (all source: the two HF pages above):

| Item | Value |
|---|---|
| License | Apache 2.0 |
| Release date | December 2026 |
| Parameters | ~29.6B total (~30B); LLM 29.6B including vision encoder; perception encoder ~1.8B (ViT-G/14, 50 layers, width 1536, patch 14) |
| Architecture | Dense causal transformer + perception encoder |
| Layers / hidden | 52 layers, hidden 6656 |
| Attention | GQA 32 Q heads / 2 KV heads (16:1), head dim 128, sliding window 2048, pattern [Local, Local, Local, Global] repeating, gated attention |
| FFN | SwiGLU, intermediate 19,968 |
| Position encoding | RoPE (theta = 500,000), local layers only |
| Vocab | 202,048; context 1M+ tokens |
| Modalities | Input: text + image + video; output: text |
| 4-bit formats | NVFP4 (1x16 blocks, FP8 block scales + FP32 tensor scale; Blackwell native) and INT4 (asymmetric INT4, group size 256, FP16 scales and zero points), both via quantization-aware distillation |
| Checkpoint sizes (4-bit) | NVFP4 17.4 GB + ~1.9 GB drafter; INT4 16.0 GB + ~1.8 GB drafter; BF16 59.6 GB + 5.5 GB |

## 1. Where the adapter would attach

For a text-only narrow task, the perception encoder (~1.8B ViT-G/14) is unused and stays frozen; only the LLM transformer is adapted.

Following the standard PEFT pattern, freeze all 29.6B base weights (held in 4-bit) and inject trainable low-rank modules into selected linear layers of each of the 52 transformer blocks:

`W' = W + B @ A`, with `A` of shape `(d_in, r)` and `B` of shape `(r, d_out)`, `r` = adapter rank.

Candidate target modules (same set for the quantum adapter and the LoRA baseline so the match is fair):

- Attention projections: `q_proj`, `k_proj`, `v_proj`, `o_proj` per layer (32 Q heads × 128, 2 KV heads × 128 → 6656).
- Optionally the SwiGLU FFN projections: `gate_proj`, `up_proj`, `down_proj` (6656 ↔ 19,968).

The quantum-adapter design carried over from the Burgers stage (weeks 6-7) attaches parameterized modules at the same attention projection points; the exact quantum-circuit parameterization and its trainable parameter budget are defined in the go/no-go stage output, not here.

## 2. Parameter-matched LoRA for comparison

- LoRA targets the same modules as the quantum adapter (e.g. `q_proj` and `v_proj` only, or `q,k,v,o`, or plus FFN projections).
- Choose the LoRA rank `r_lora` so total trainable LoRA parameters equal the quantum adapter's trainable parameter budget.
- LoRA parameters per linear module: `r_lora × (d_in + d_out)` (matrices A and B).
- Freeze the 4-bit base; train only LoRA matrices; same optimizer, learning-rate schedule, batch size, and seeds as the adapter run on the same narrow task.
- If the base is loaded in 4-bit, this is QLoRA-style: gradient flows only through adapter matrices; base weights stay frozen and quantized.

## 3. Candidate narrow task

Text-only coding task, matching an intended use of Glimmer 1.5 (coding agents, per the model card), e.g.:

- Input: a short Python function (< ~2k tokens) with its docstring removed.
- Output: generate the docstring (generation capped ~128 tokens), batch size 1.
- No images or video, so the perception encoder is never loaded.

Fallback per docs/schedule.md: if the Burgers go/no-go (20 March 2027) is a no-go, weeks 8-11 become a negative-result report and this design note may not be needed.

## 4. Expected VRAM budget on 8 GB

This is the feasibility result of Task #103:

- 4-bit base model weights alone: 16.0 GB (INT4) to 17.4 GB (NVFP4), plus ~1.8-1.9 GB if the DFlash-2 drafter is used for speculative decoding. BF16 reference is 59.6 GB.
- This laptop GPU: NVIDIA GeForce RTX 5050 Laptop, 8151 MiB total (~8 GB), WDDM driver (Windows), so usable GPU memory is below 8 GB after the CUDA context and display reservation. Compute capability 12.0 (Blackwell), so NVFP4 native tensor-core support exists in principle, but no 4-bit runtime is installed here.
- Even weights-only (16-17 GB) exceeds total GPU memory (8.55 GB) by ~2x, before activations, KV cache, or any adapter gradients/optimizer states.

**Conclusion:** the full 30B Glimmer 1.5 model, even quantized to 4-bit, does NOT fit on this 8 GB laptop GPU. Running an adapter on it here is infeasible; training one (forward + backward through adapter matrices) only adds memory on top.

Feasible paths:
1. Run on the planned workstation (2 × PNY RTX PRO 6000 Max-Q 96 GB, docs/hardware.md) or on cloud GPU instances.
2. Use a much smaller model (the 3B "assistant" repo is a drafter, not a substitute for the 30B base — confirm with the owner before substituting).
3. Validate the adapter design on the Burgers neural operator (already in scope, small enough for this laptop) instead of on Glimmer.

## 5. Open questions for the owner

- Did the Burgers go/no-go pass (20 March 2027, needs guide sign-off)? If no-go, weeks 8-11 are replaced by a negative-result report.
- Which Glimmer 1.5 variant exactly: base 30B, or a fine-tuned/instruct variant?
- Exact adapter attachment points, rank, and trainable-parameter budget (to be matched by LoRA).
- transformers has no native Muse Glimmer 1.5 support upstream yet (HF getting started page says to wait for upstream engine support); custom loading code will be needed for the 4-bit NVFP4/INT4 ModelOpt checkpoints.
- PEFT/LoRA support for quantized NVFP4/INT4 weights must be verified before any training; QLoRA on 4-bit requires bitsandbytes, which is not installed in this environment and must not be installed per the task rules.
- Verify Windows + CUDA 13 + Blackwell (CC 12.0) support for the chosen 4-bit runtime on the target machine before ordering/provisioning.
