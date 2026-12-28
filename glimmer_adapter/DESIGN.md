# glimmer_adapter/DESIGN.md

Adapter design note for issue #121 (Qwen 3.5 9B / 4B feasibility check), worker vaibhav-laptop. Supports weeks 8-11 of docs/schedule.md (adapter on a 4-bit model, narrow task, versus parameter-matched LoRA). No adapter training was performed and no result claims are made here.

## 1. Glimmer 1.5 ruled out on memory

Muse Glimmer 1.5 needs about 15-22 GB of VRAM at 4-bit (stated in the issue #121 task text, TASK.md "Goal"). This laptop has an NVIDIA GeForce RTX 5050 Laptop GPU with 8151 MiB (~8 GB) of VRAM, compute capability 12.0 (Blackwell), driver 591.91, CUDA 13.1 (nvidia-smi output recorded in the feasibility report). 15-22 GB > 8 GB, so Glimmer 1.5 cannot be loaded, let alone trained with an adapter, on this hardware.

Source for the memory claim: TASK.md (issue #121 goal statement). Source for the hardware: nvidia-smi on this machine, Mon Dec 28 2026. No separate public source for Glimmer 1.5 file sizes was fetched because Glimmer 1.5 is out of scope once ruled out.

Consequence: docs/schedule.md weeks 8-11 assumed Muse Glimmer 1.5; on this laptop that assumption is infeasible. The feasible substitute checked in this task is Qwen3-4B (4-bit, ~2.5-2.67 GB), which fits with room for a small adapter (section 5).

## 2. Where an adapter would attach

Assuming the model is a Qwen3-style decoder-only transformer (Qwen3ForCausalLM, model_type "qwen3", verified for Qwen/Qwen3-4B on Hugging Face), the adapter attaches inside each Qwen3DecoderLayer:

- Attention block: q_proj, k_proj, v_proj, o_proj (and optionally the q/k norm parameters if trainable).
- MLP block: gate_proj, up_proj, down_proj.

Base model weights stay frozen; the adapter adds a small trainable set of parameters in parallel with the frozen linear projections, and only adapter parameters are updated during training.

## 3. Parameter-matched LoRA for comparison

Set up a standard LoRA (peft LoraConfig) on the same target modules as the quantum adapter (e.g. q_proj, v_proj, or the full attention + MLP set), with base weights frozen. Choose LoRA rank r and alpha so that the total number of trainable LoRA parameters equals the quantum adapter's trainable parameter count. Compare both adapters on the same narrow task, same seeds, same exact-match metric. This keeps the comparison controlled on parameter count rather than on adapter design.

## 4. Candidate narrow task

A narrow, deterministic task with an exact-match metric, short enough to fit the 8 GB budget with a small context window. Example: grade-school math word problems (GSM8K-style) — prompt: a one-paragraph word problem; target: the numeric answer; metric: exact match of the final number. Alternative in the project domain: a Burgers-equation text task (e.g. predict shock position/viscosity regime from a short description) to keep a link to docs/proposal.md. The owner should confirm the task and metric before training.

## 5. Expected VRAM budget on 8 GB (expected, not measured — no forward pass was run)

Measured values: none. The environment lacks transformers, peft, bitsandbytes and accelerate, and TASK.md forbids installing anything, so no model was loaded and no forward pass was executed (see problems in the feasibility report). All figures below are estimates from published file sizes.

- Qwen3-4B 4-bit: official AWQ release Qwen/Qwen3-4B-AWQ is 2,666,027,672 bytes (~2.67 GB); official GGUF Qwen/Qwen3-4B-GGUF Q4_K_M is 2.5 GB (Q5_0 2.82 GB, Q5_K_M 2.89 GB, Q6_K 3.31 GB, Q8_0 4.28 GB). Weights plus a small LoRA adapter (tens to hundreds of MB of trainable params/grads/optimizer states at low rank) plus short-context KV cache and torch/Python overhead (~1-2 GB) is expected to total well under 8 GB, leaving room to train a small adapter on the RTX 5050 Laptop. Not measured.
- Qwen3-9B: not found (Qwen/Qwen3-9B returns 401 on Hugging Face; indistinguishable from "not found" here because a definitely-nonexistent control model returns the same 401). No Qwen3-9B public weights exist in the Qwen3 family (published sizes are 0.6B, 1.7B, 4B, 8B, 14B, 32B, 235B-A22B). If a 9B 4-bit model existed (~5-6 GB weights), 8 GB would be tight for adapter training; unmeasured.

## 6. Open questions for the owner

- Confirm the target model: "Qwen 3.5" is not a published family (the public family is Qwen3). Qwen 3.5 4B maps to Qwen/Qwen3-4B; Qwen 3.5 9B is not found. Decide whether to proceed with Qwen3-4B or wait for a different release.
- 4-bit training stack on Windows + Blackwell: bitsandbytes is not installed and its Windows CUDA backend does not reliably support CC 12.0 (Blackwell). transformers/peft/accelerate are also not installed, and installing anything is forbidden by TASK.md. Owner must decide whether to install a supported stack or rule out adapter training on this laptop.
- Inference-only fallback: Qwen3-4B-GGUF (Q4_K_M, 2.5 GB) can run via llama.cpp on Windows for inference, but that is not an adapter-training path.
- Confirm the candidate narrow task (section 4), its metric, seed count, and the go/no-go rule before any training.
