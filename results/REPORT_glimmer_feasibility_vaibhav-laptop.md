# Report: Glimmer 1.5 4-bit feasibility check (worker: vaibhav-laptop)

**Task:** #103 Glimmer 1.5 4-bit feasibility check and adapter design note  
**Branch:** task/103-vaibhav-laptop (git SHA 7034d13d69b7beb45328296954bed272eeef1c86)  
**Date:** 2026-12-27  
**No code written, no training run, no results claimed.** Feasibility check only.

## Environment specs

- OS: Windows 11 (PowerShell shell), machine: vaibhav-laptop
- GPU: NVIDIA GeForce RTX 5050 Laptop, 8151 MiB total (~8 GB), WDDM driver, driver 591.91, CUDA 13.1, compute capability 12.0 (Blackwell)
- Python 3.12; torch 2.14.1+cu130 (CUDA 13.0 build); `torch.cuda.is_available() == True`, 1 device

## Commands run and outputs

**1. `git pull origin main`** (TASK.md step 1)
```
From https://github.com/BITS-Creative-Lab/qhybrid-burgers
 * branch            main       -> FETCH_HEAD
Already up to date.
```
Exit code 0. Branch is `task/103-vaibhav-laptop`, per rule 1.

**2. `python -m unittest discover tests`** (TASK.md step 1)
```
Ran 186 tests in 57.021s
OK (skipped=2)
```
Exit code 0. All pre-existing tests pass; no existing tests were edited (rule 3).

**3. Installed package versions** (TASK.md step 4; nothing installed)
```
transformers=NOT INSTALLED
peft=NOT INSTALLED
bitsandbytes=NOT INSTALLED
accelerate=NOT INSTALLED
torch=2.14.1+cu130
```

**4. Web research** (TASK.md step 3): the `websearch` tool failed repeatedly ("Web search cancelled"), so sources were fetched directly with `webfetch` from Hugging Face. No downloads of model weights were performed (10 GB cap in TASK.md rule 13 respected; the smallest 4-bit checkpoint is 16 GB).

## Findings: Muse Glimmer 1.5 (TASK.md step 3)

All facts below have a source URL; nothing is guessed.

| Fact | Value | Source |
|---|---|---|
| Publisher | Meta Inc. / Meta Superintelligence Labs, HF org `meta-models` | https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B |
| Weights published at | Hugging Face: `meta-models/Muse-Glimmer-1.5-30B` (BF16), `Muse-Glimmer-1.5-30B-NVFP4`, `Muse-Glimmer-1.5-30B-INT4`, `Muse-Glimmer-1.5-30B-GGUF` variants | https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B |
| License | Apache 2.0 | https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B (links https://www.apache.org/licenses/LICENSE-2.0) |
| Release date | December 2026 | Model card |
| Parameter count | ~29.6B total (~30B); LLM 29.6B incl. vision encoder; perception encoder ~1.8B (ViT-G/14) | Model card |
| Architecture | Dense causal transformer + perception encoder; 52 layers, hidden 6656, GQA 32/2 (16:1), head dim 128, SwiGLU FFN 19,968, RoPE θ=500,000 local only, sliding window 2048, context 1M+, vocab 202,048; multimodal (text+image+video in, text out) | Model card |
| Papers | arxiv:2504.13181 (perception encoder), arxiv:2609.19969 | Model card |
| 4-bit format | NVFP4 (1x16 blocks, FP8 block scales + FP32 tensor scale, native on NVIDIA Blackwell) and INT4 (asymmetric INT4, group size 256, FP16 scales and zero points), both via quantization-aware distillation; sizes: NVFP4 17.4 GB + ~1.9 GB drafter; INT4 16.0 GB + ~1.8 GB drafter; BF16 59.6 GB + 5.5 GB | https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/main/GETTING_STARTED.md and model card "Optimized for Local Deployments" table |
| Access | Public listing; Apache 2.0; model page shows no login/token/payment requirement; 83,905 downloads last month (base repo) | https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B |

## Step 4 result: libraries installed

transformers, peft, bitsandbytes, and accelerate are all NOT INSTALLED; only torch 2.14.1+cu130 is present. Per the task rules, nothing was installed. Therefore bitsandbytes-based 4-bit loading cannot be used or verified on this Windows + CUDA 13 + Blackwell (CC 12.0) combination. (NVFP4 native support exists in principle on Blackwell, but it is unverified without a runtime installed.)

## Step 5 result: 4-bit forward pass — NOT attempted

Not attempted, for three independent reasons:

1. Required libraries (transformers, peft, bitsandbytes, accelerate) are not installed and the task prohibits installing anything.
2. The smallest 4-bit checkpoint (INT4, 16.0 GB) exceeds the TASK.md 10 GB download cap, so the weights could not be obtained here even though they are publicly listed under Apache 2.0 with no apparent token/payment gate.
3. Even if obtained, 16.0-17.4 GB of 4-bit weights exceed this laptop's 8.55 GB total GPU memory, so the model could not be loaded on this device regardless.

No tokens or keys were written to any file or printed (rule 4). Per TASK.md step 5, because access is not practically usable here, this is recorded in the report rather than worked around.

Peak VRAM via `torch.cuda.max_memory_allocated` and load time: **not measured** (no model loaded). See Not tested below.

## Step 6: design note written

New file `glimmer_adapter/DESIGN.md` (created, no existing files edited). It covers:

1. Where an adapter attaches: frozen 4-bit base, low-rank `W' = W + BA` modules injected into attention projections (`q,k,v,o`, optionally SwiGLU FFN projections) of the 52 transformer blocks; perception encoder frozen/unused for a text-only task.
2. Parameter-matched LoRA: same target modules, rank chosen so trainable LoRA params equal the quantum adapter's parameter budget, frozen base, same optimizer/schedule/seeds.
3. Candidate narrow task: text-only coding docstring generation (< 2k tokens context, batch 1, ~128 new tokens), matching Glimmer 1.5's coding-agent intended use.
4. Expected VRAM budget on 8 GB: 4-bit weights alone (16.0-17.4 GB) exceed the 8.55 GB GPU; full-model inference/training on this laptop is infeasible. Feasible paths: planned workstation (2 × RTX PRO 6000 96 GB, docs/hardware.md), cloud, a smaller model (owner to confirm — the 3B "assistant" repo is a drafter, not a 30B substitute), or validating the adapter on the Burgers neural operator instead.
5. Open questions for the owner: go/no-go outcome (20 March 2027), exact Glimmer variant, attachment points/rank, transformers native support status (not upstream yet), PEFT/QLoRA support for NVFP4/INT4, Windows+CUDA 13+Blackwell runtime verification.

## Problems

- The `websearch` tool failed on every attempt ("Web search cancelled"); used `webfetch` directly on Hugging Face model pages instead. No impact on findings.
- No 4-bit runtime/library is installed here, and installation is prohibited, so no forward pass or VRAM measurement could be performed.

## Not tested

- 4-bit forward pass on Muse Glimmer 1.5 (libraries missing, weights > 10 GB cap, model > 8 GB GPU memory)
- Peak VRAM measurement with `torch.cuda.max_memory_allocated`
- Model load time measurement
- Adapter training and LoRA training
- Parameter-matched trainable-parameter counts (requires the quantum adapter budget from the go/no-go stage)
- Multi-GPU/workstation (2 × 96 GB) or cloud execution
- bitsandbytes/transformers/peft/accelerate installation or Windows+Blackwell 4-bit runtime verification

## Conclusion

Muse Glimmer 1.5 is a real, publicly listed, Apache 2.0, ~29.6B-parameter multimodal model from Meta on Hugging Face, with official 4-bit NVFP4 and INT4 checkpoints. However, its 4-bit weights alone (16-17 GB) exceed the 8 GB laptop GPU's total memory, so the weeks 8-11 plan (adapter on 4-bit Glimmer 1.5 vs parameter-matched LoRA on an 8 GB laptop GPU) is **not feasible on this machine**. It should target the planned 2 × 96 GB workstation or cloud, pending the Burgers go/no-go decision.
