# Report: Task #149 — LoRA parameter options near 33,322 for Qwen3.5-4B (arjun-laptop)

## Summary / scope

- Worker: `arjun-laptop`; branch `task/149-arjun-laptop`; starting commit `8b604b41c36ac2090174650ae0b30aba412fb4f5` (the wrapper also made WIP snapshot `0af4440` while the task ran).
- Date: 2026-12-30.
- **Counting task only.** No training, no optimizer steps, no forward pass, no generation and no Qwen3.5-9B work were done. No parameter budget is chosen or recommended, and no hypothesis/quality result is claimed. The owner chooses.
- New files only: `results/lora_param_options_arjun-laptop.csv` (486 rows), `results/lora_param_options_arjun-laptop.json` (run record), and this report. No existing tracked file was edited. A temporary counting script was created for the run and deleted before finishing; no stray temp files were left in the repo.
- Reused read-only via relative paths: `..\issue-143-arjun-laptop\.venv-qwen` and `..\issue-143-arjun-laptop\.hf_cache_qwen` (the cached `Qwen/Qwen3.5-4B` snapshot). Nothing was copied into this repo, nothing in those folders was edited, and no model file was downloaded. No login, token or payment prompt occurred. No web search tool was used.

## Specs / environment

- Observed GPU: `NVIDIA GeForce RTX 5060 Laptop GPU`, 8,151 MiB total, driver `621.01`; CUDA available, 1 device. GPU before script: 1,159 MiB used / 6,741 MiB free; after 4-bit load: 4,462 MiB used / 3,438 MiB free; end: 4,461 MiB used / 3,439 MiB free.
- Python `3.12.10`, `torch 2.11.0+cu128`, CUDA `12.8`, `transformers 5.27.1`, `peft 0.22.0`, `bitsandbytes 0.51.0`, `accelerate 1.16.0`, `huggingface_hub 2.8.0` (all from the reused task #143 environment).
- Model: `Qwen/Qwen3.5-4B`, loaded in 4-bit NF4 with bitsandbytes **only to attach PEFT LoRA adapters and count trainable parameters**. No forward pass was run. Load time `16.958 s`; CUDA allocated after load `3,302,098,432` bytes; max allocated after load `3,324,461,056` bytes. No VRAM exhaustion occurred.
- Loaded model shape check: 248 text-decoder projection modules matched the task #143 report shapes; 0 shape mismatches.

## Commands run and outputs

1. `git pull origin main`
   - Output: `From https://github.com/BITS-Creative-Lab/qhybrid-burgers` / `* branch main -> FETCH_HEAD` / `Already up to date.`

2. Read `AGENTS.md`, `TASK.md`, `results/REPORT_qwen35_feasibility_arjun-laptop.md`, `glimmer_adapter/DESIGN.md`, `experiment/models.py`.

3. Fetched and read the task #143 shapes/counts report:
   - `git fetch origin task/143-arjun-laptop`
   - `git show origin/task/143-arjun-laptop:results/REPORT_qwen35_measure_arjun-laptop.md`

4. Checked the sibling task #143 work folder (read-only listing; no edits, no copy):
   - `Get-ChildItem -Force ..\issue-143-arjun-laptop`
   - Found `.venv-qwen`, `.hf_cache_qwen`, `.run_qwen`.
   - Checked cached snapshot `..\issue-143-arjun-laptop\.hf_cache_qwen\hub\models--Qwen--Qwen3.5-4B\snapshots\851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` (13 files present).

5. GPU check before the run:
   - `nvidia-smi --query-gpu=name,memory.used,memory.free,memory.total --format=csv,noheader,nounits`
   - Output: `NVIDIA GeForce RTX 5060 Laptop GPU, 993, 6907, 8151`.

6. Counting + PEFT verification + real-class quantum adapter count (temporary script deleted afterwards):
   ```powershell
   ..\issue-143-arjun-laptop\.venv-qwen\Scripts\python.exe .tmp_task149_count.py
   ```
   - Output summary:
     ```json
     {
       "csv": "results\\lora_param_options_arjun-laptop.csv",
       "json": "results\\lora_param_options_arjun-laptop.json",
       "n_rows": 486,
       "row_counts_by_target_set": {"a": 36, "b": 36, "c": 27, "d": 6, "e": 381},
       "within_10pct_rows": 32,
       "quantum_all_match": true,
       "wall_time_s": 25.04304430000002
     }
     ```
   - The script set `HF_HOME` to the sibling cache via relative path, `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `local_files_only=True`, `token=False`, and `use_kernels=False`.

7. Cleanup: `Remove-Item .tmp_task149_count.py`; verified no `.tmp`/`.tmp*` files remained in the repo root.

8. Tests:
   ```powershell
   $out = python -m unittest discover tests 2>&1; $code = $LASTEXITCODE; $out | Select-String -Pattern 'Ran [0-9]+ tests|^OK|^FAILED|skipped='; "EXIT:$code"
   ```
   - Output: `Ran 195 tests in 92.528s` / `OK (skipped=2)` / `EXIT:0`.
   - **0 failed, 0 errors, 2 skipped.** Existing ResourceWarnings were printed; no test failed or errored.

## Shapes used (from the task #143 report; re-checked on the loaded model)

32 text layers: 24 `linear_attention` + 8 `full_attention`, pattern linear, linear, linear, full repeated 8 times; full-attention layers 1-based: 4, 8, 12, 16, 20, 24, 28, 32. `hidden_size=2560`, `intermediate_size=9216`.

| Module path | Layers | in_features | out_features | params per rank |
|---|---:|---:|---:|---:|
| `self_attn.q_proj` | 8 full | 2560 | 8192 | 10,752 |
| `self_attn.k_proj` | 8 full | 2560 | 1024 | 3,584 |
| `self_attn.v_proj` | 8 full | 2560 | 1024 | 3,584 |
| `self_attn.o_proj` | 8 full | 4096 | 2560 | 6,656 |
| `linear_attn.in_proj_qkv` | 24 linear | 2560 | 8192 | 10,752 |
| `linear_attn.in_proj_z` | 24 linear | 2560 | 4096 | 6,656 |
| `linear_attn.in_proj_a` | 24 linear | 2560 | 32 | 2,592 |
| `linear_attn.in_proj_b` | 24 linear | 2560 | 32 | 2,592 |
| `linear_attn.out_proj` | 24 linear | 4096 | 2560 | 6,656 |
| `mlp.gate_proj` | 32 all | 2560 | 9216 | 11,776 |
| `mlp.up_proj` | 32 all | 2560 | 9216 | 11,776 |
| `mlp.down_proj` | 32 all | 9216 | 2560 | 11,776 |

Formula used for each targeted module: `rank * (in_features + out_features)`, base frozen, no bias. Ratio = `trainable_parameters / 33322`; `*` marks options within 10% of 33,322 (`abs(params - 33322) <= 0.10 * 33322`).

## Results — full table

Full machine-readable table: `results/lora_param_options_arjun-laptop.csv` (486 rows). Columns: `option_id, target_set, target_description, layer_selection, layer_indices_1based, layer_count, modules, module_count, rank, trainable_parameters, ratio_to_33322, abs_diff_from_33322, within_10pct_of_33322, peft_verified, peft_actual_trainable_parameters, peft_matches_formula, notes`.

Counts of rows per target set: `a` 36, `b` 36, `c` 27, `d` 6, `e` 381. **32 rows** fall within 10% of 33,322.

### Target set (a): single module type across all layers where it exists

Each cell is `trainable parameters (ratio to 33,322)`. None are within 10%.

| Target description | Modules | Rank 1 | Rank 2 | Rank 4 |
|---|---:|---:|---:|---:|
| `self_attn.q_proj` only | 8 | 86,016 (2.581) | 172,032 (5.163) | 344,064 (10.325) |
| `self_attn.k_proj` only | 8 | 28,672 (0.860) | 57,344 (1.721) | 114,688 (3.442) |
| `self_attn.v_proj` only | 8 | 28,672 (0.860) | 57,344 (1.721) | 114,688 (3.442) |
| `self_attn.o_proj` only | 8 | 53,248 (1.598) | 106,496 (3.196) | 212,992 (6.392) |
| `linear_attn.in_proj_qkv` only | 24 | 258,048 (7.744) | 516,096 (15.488) | 1,032,192 (30.976) |
| `linear_attn.in_proj_z` only | 24 | 159,744 (4.794) | 319,488 (9.588) | 638,976 (19.176) |
| `linear_attn.in_proj_a` only | 24 | 62,208 (1.867) | 124,416 (3.734) | 248,832 (7.467) |
| `linear_attn.in_proj_b` only | 24 | 62,208 (1.867) | 124,416 (3.734) | 248,832 (7.467) |
| `linear_attn.out_proj` only | 24 | 159,744 (4.794) | 319,488 (9.588) | 638,976 (19.176) |
| `mlp.gate_proj` only | 32 | 376,832 (11.309) | 753,664 (22.618) | 1,507,328 (45.235) |
| `mlp.up_proj` only | 32 | 376,832 (11.309) | 753,664 (22.618) | 1,507,328 (45.235) |
| `mlp.down_proj` only | 32 | 376,832 (11.309) | 753,664 (22.618) | 1,507,328 (45.235) |

### Target set (b): same single module types restricted to only the 8 full-attention layers

| Target description | Modules | Rank 1 | Rank 2 | Rank 4 |
|---|---:|---:|---:|---:|
| `self_attn.q_proj` only on 8 full-attention layers | 8 | 86,016 (2.581) | 172,032 (5.163) | 344,064 (10.325) |
| `self_attn.k_proj` only on 8 full-attention layers | 8 | 28,672 (0.860) | 57,344 (1.721) | 114,688 (3.442) |
| `self_attn.v_proj` only on 8 full-attention layers | 8 | 28,672 (0.860) | 57,344 (1.721) | 114,688 (3.442) |
| `self_attn.o_proj` only on 8 full-attention layers | 8 | 53,248 (1.598) | 106,496 (3.196) | 212,992 (6.392) |
| `linear_attn.in_proj_qkv` / `in_proj_z` / `in_proj_a` / `in_proj_b` / `out_proj` on 8 full-attention layers | 0 (not present) | 0 (0.000) | 0 (0.000) | 0 (0.000) |
| `mlp.gate_proj` only on 8 full-attention layers | 8 | 94,208 (2.827) | 188,416 (5.654) | 376,832 (11.309) |
| `mlp.up_proj` only on 8 full-attention layers | 8 | 94,208 (2.827) | 188,416 (5.654) | 376,832 (11.309) |
| `mlp.down_proj` only on 8 full-attention layers | 8 | 94,208 (2.827) | 188,416 (5.654) | 376,832 (11.309) |

None are within 10%. (The linear-attention module paths do not exist in full-attention layers and are recorded as 0-module rows in the CSV; they appear as 15 separate rows in the CSV, one per module type × rank.)

### Target set (c): all projections of ONE layer

| Target description | Modules | Rank 1 | Rank 2 | Rank 4 |
|---|---:|---:|---:|---:|
| Attention projections only, layer 4 (full-attention) | 4 | 24,576 (0.738) | 49,152 (1.475) | 98,304 (2.950) |
| MLP projections only, layer 4 (full-attention) | 3 | **35,328 (1.060)\*** | 70,656 (2.120) | 141,312 (4.241) |
| All projections (attention + MLP), layer 4 (full-attention) | 7 | 59,904 (1.798) | 119,808 (3.595) | 239,616 (7.191) |
| Linear-attention projections only, layer 1 (linear-attention) | 5 | 29,248 (0.878) | 58,496 (1.755) | 116,992 (3.511) |
| MLP projections only, layer 1 (linear-attention) | 3 | **35,328 (1.060)\*** | 70,656 (2.120) | 141,312 (4.241) |
| All projections (attention + MLP), layer 1 (linear-attention) | 8 | 64,576 (1.938) | 129,152 (3.876) | 258,304 (7.752) |
| Attention projections only, layer 32 (last layer, full-attention) | 4 | 24,576 (0.738) | 49,152 (1.475) | 98,304 (2.950) |
| MLP projections only, layer 32 (last layer, full-attention) | 3 | **35,328 (1.060)\*** | 70,656 (2.120) | 141,312 (4.241) |
| All projections (attention + MLP), layer 32 (last layer, full-attention) | 7 | 59,904 (1.798) | 119,808 (3.595) | 239,616 (7.191) |

### Target set (d): final 2 and final 4 layers, all attention projections

| Target description | Modules | Rank 1 | Rank 2 | Rank 4 |
|---|---:|---:|---:|---:|
| All attention projections, final 2 layers (31-32; layer 31 linear + layer 32 full) | 9 | 53,824 (1.615) | 107,648 (3.231) | 215,296 (6.461) |
| All attention projections, final 4 layers (29-32; layers 29-31 linear + layer 32 full) | 19 | 112,320 (3.371) | 224,640 (6.741) | 449,280 (13.483) |

None are within 10%.

### Target set (e): other restricted options in 10,000–100,000 parameters

381 rows in the CSV. They cover: single module types on final `n` of the layers where they exist; grouped projections on final `n` layers (all full-attention projections, all linear-attention projections, all 3 MLP projections, all attention projections across both types); subsets of full-attention modules on final `n` full-attention layers; and module-type subsets across all layers where present. 32 rows in total (across sets a–e) are within 10% of 33,322; the closest parameter counts are 33,280 (3 rows), 33,696 (2), 32,256 (2), 34,816 (2), 35,328 (6), 31,104 (6), 35,840 (5), 30,720 (2), and 36,288 (4).

## Closest 10 options to 33,322

Sorted by absolute difference from 33,322 (then option id). Full rows for all 486 options are in the CSV.

| Option ID | Set | Target description | Modules | Rank | Trainable params | Ratio to 33,322 | Within 10% | PEFT verified |
|---|---|---|---:|---:|---:|---:|:---:|:---:|
| e058 | e | `self_attn.o_proj` only on final 5 of 8 full-attention layers | 5 | 1 | 33,280 | 0.998740 | yes | yes |
| e089 | e | `linear_attn.in_proj_z` only on final 5 of 24 linear-attention layers | 5 | 1 | 33,280 | 0.998740 | yes | no |
| e207 | e | `linear_attn.out_proj` only on final 5 of 24 linear-attention layers | 5 | 1 | 33,280 | 0.998740 | yes | no |
| e132 | e | `linear_attn.in_proj_a` only on final 13 of 24 linear-attention layers | 13 | 1 | 33,696 | 1.011224 | yes | no |
| e179 | e | `linear_attn.in_proj_b` only on final 13 of 24 linear-attention layers | 13 | 1 | 33,696 | 1.011224 | yes | yes |
| e007 | e | `self_attn.q_proj` only on final 3 of 8 full-attention layers | 3 | 1 | 32,256 | 0.968009 | yes | no |
| e070 | e | `linear_attn.in_proj_qkv` only on final 3 of 24 linear-attention layers | 3 | 1 | 32,256 | 0.968009 | yes | no |
| e294 | e | `self_attn.q_proj` + `self_attn.o_proj` on final 1 of 8 full-attention layers | 2 | 2 | 34,816 | 1.044835 | yes | no |
| e296 | e | `self_attn.q_proj` + `self_attn.o_proj` on final 2 of 8 full-attention layers | 4 | 1 | 34,816 | 1.044835 | yes | no |
| c004 | c | MLP projections only of layer 4 (full-attention layer) | 3 | 1 | 35,328 | 1.060200 | yes | no |

(All 32 within-10% rows are listed in the CSV with the `within_10pct_of_33322` column set to `True`.)

## PEFT verification result

PEFT `LoraConfig`/`get_peft_model` was attached to the loaded 4-bit `Qwen/Qwen3.5-4B` text decoder for **11 options** (task asked for at least 5). Settings: `lora_alpha=r`, `lora_dropout=0.0`, `bias="none"`, `task_type=None`, exact full module-name regex targeting, base frozen. No forward pass or training was run.

| Option ID | Target description | Modules | Rank | Formula params | Actual trainable params | `lora_` parameter sum | Matches formula |
|---|---|---:|---:|---:|---:|---:|:---:|
| a001 | `self_attn.q_proj` only across all layers where it exists | 8 | 1 | 86,016 | 86,016 | 86,016 | yes |
| a010 | `self_attn.o_proj` only across all layers where it exists | 8 | 1 | 53,248 | 53,248 | 53,248 | yes |
| a034 | `mlp.down_proj` only across all layers where it exists | 32 | 1 | 376,832 | 376,832 | 376,832 | yes |
| b028 | `mlp.gate_proj` only on the 8 full-attention layers | 8 | 1 | 94,208 | 94,208 | 94,208 | yes |
| c007 | All projections (attention + MLP), layer 4 (full-attention) | 7 | 1 | 59,904 | 59,904 | 59,904 | yes |
| c016 | All projections (attention + MLP), layer 1 (linear-attention) | 8 | 1 | 64,576 | 64,576 | 64,576 | yes |
| d001 | All attention projections, final 2 layers (31-32) | 9 | 1 | 53,824 | 53,824 | 53,824 | yes |
| e058 | `self_attn.o_proj` only on final 5 of 8 full-attention layers | 5 | 1 | 33,280 | 33,280 | 33,280 | yes |
| e179 | `linear_attn.in_proj_b` only on final 13 of 24 linear-attention layers | 13 | 1 | 33,696 | 33,696 | 33,696 | yes |
| c011 | Linear-attention projections only, layer 1 (linear-attention) | 5 | 2 | 58,496 | 58,496 | 58,496 | yes |
| e348 | `self_attn.q_proj` + `self_attn.k_proj` + `self_attn.v_proj` on final 2 of 8 full-attention layers | 6 | 1 | 35,840 | 35,840 | 35,840 | yes |

**Result: 11 verified options, 11 matches, 0 mismatches with the formula.** One further planned verification label (`e_mlp3_final1_r1`, the 3-MLP-projection group on the final layer) had no distinct row because that module set was already represented in target set `c` as option `c022` (MLP projections only of layer 32, rank 1, 35,328 params); it was not attached and is not counted among the 11 verified options. That is a bookkeeping deduplication, not a formula mismatch.

## Quantum feature-map adapter counts (`experiment/models.py`, real class)

Imported the real `QuantumFeatureMapAdapter` from `experiment/models.py` via `importlib` (not formula alone), with `width=2560`, `budget=None` (so the specified `n_qubits` and `layers` are used instead of budget selection), and no forward pass. Formula compared: `n_qubits * (2 * width + 1 + 3 * layers) + width`.

| n_qubits | layers | Real class total params | Real class trainable params | Formula result | Matches |
|---:|---:|---:|---:|---:|:---:|
| 2 | 1 | 12,808 | 12,808 | 12,808 | yes |
| 2 | 2 | 12,814 | 12,814 | 12,814 | yes |
| 2 | 4 | 12,826 | 12,826 | 12,826 | yes |
| 4 | 1 | 23,056 | 23,056 | 23,056 | yes |
| 4 | 2 | 23,068 | 23,068 | 23,068 | yes |
| 4 | 4 | 23,092 | 23,092 | 23,092 | yes |
| 6 | 1 | 33,304 | 33,304 | 33,304 | yes |
| 6 | 2 | **33,322** | **33,322** | **33,322** | yes |
| 6 | 4 | 33,358 | 33,358 | 33,358 | yes |
| 8 | 1 | 43,552 | 43,552 | 43,552 | yes |
| 8 | 2 | 43,576 | 43,576 | 43,576 | yes |
| 8 | 4 | 43,624 | 43,624 | 43,624 | yes |

All 12 combinations match the formula exactly (`count_parameters == trainable_parameter_count == formula result`). In particular, `n_qubits=6, layers=2` at width 2560 has **33,322** trainable parameters, matching the task's reference count.

## Problems / notes

- The 12th planned PEFT verification label was not found as a distinct target-set-e row because the same module set was deduplicated into target set `c` (`c022`); 11 options were verified (well above the required 5), all matched the formula. This is recorded as `option_not_found` for that label in the JSON.
- Model loading used about 4.46 GB of the 8.15 GB GPU memory (4-bit NF4); no forward pass or training was attempted and no VRAM exhaustion occurred.
- Loaded shapes matched the task #143 report exactly (248 projection modules, 0 mismatches).
- Existing test suite emits ResourceWarnings; all 195 tests pass (2 skipped, 0 failures, 0 errors).

## Not tested

- **No training of any kind**: no optimizer steps, no gradients, no backward pass, no adapter training, no PEFT training, no dataset/narrow-task run, no hypothesis or quality claim, and no parameter-budget decision or recommendation.
- **No forward pass, generation, inference, perplexity, accuracy or loss evaluation** was run on Qwen3.5-4B; the model was only loaded into memory to attach LoRA adapters for parameter counting.
- **No Qwen3.5-9B** download, load, counting or testing was done.
- **No model download or quantization conversion** was performed; only the existing task #143 read-only cache/environment was reused.
- **No PEFT verification of all 486 CSV rows** (11 selected options were verified); no PEFT verification of the quantum adapter itself; quantum adapter counts were done by importing the class without a forward pass.
- No long-context, VRAM-training, speed, or multi-seed measurement was done; no statistics beyond parameter counts/ratios were computed.
- No web search was used; no external URLs were fetched in this task; no login/token/payment prompt was encountered.
