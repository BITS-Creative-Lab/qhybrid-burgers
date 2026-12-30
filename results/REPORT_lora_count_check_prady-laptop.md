# Report: Task #159 — Verify LoRA parameter counts in PR #150 and the cumulative-count concern (prady-laptop)

## Scope

Read-only verification only. No existing file edited, nothing trained, no model downloaded, no parameter budget chosen, no hypothesis/quality claim made. All data read via `git show origin/<branch>:<path>` from the fetched branches `task/149-arjun-laptop` (PR #150) and `task/143-arjun-laptop` (#143).

## Sources read

- `origin/task/149-arjun-laptop:results/REPORT_lora_param_options_arjun-laptop.md` (PR #150 report)
- `origin/task/143-arjun-laptop:results/REPORT_qwen35_measure_arjun-laptop.md` (#143 report)
- `origin/task/143-arjun-laptop:results/qwen35_measure_arjun-laptop_run3.json` (#143 run3 JSON record, the record cited in step 4)

Shapes source (both reports agree): 32 text layers = 24 `linear_attention` + 8 `full_attention`; `hidden_size=2560`, `intermediate_size=9216`. LoRA formula per targeted linear module: `r * (in_features + out_features)`, base frozen, no bias.

## Recomputed counts vs reported counts

Hand-written arithmetic from module shapes (throwaway script read shapes and printed a table; script not committed):

| Module | in | out | Layers | r=1 | r=2 | r=4 |
|---|---:|---:|---:|---:|---:|---:|
| self_attn.q_proj | 2560 | 8192 | 8 full | 86,016 | 172,032 | 344,064 |
| self_attn.k_proj | 2560 | 1024 | 8 full | 28,672 | 57,344 | 114,688 |
| self_attn.v_proj | 2560 | 1024 | 8 full | 28,672 | 57,344 | 114,688 |
| self_attn.o_proj | 4096 | 2560 | 8 full | 53,248 | 106,496 | 212,992 |
| linear_attn.in_proj_qkv | 2560 | 8192 | 24 linear | 258,048 | 516,096 | 1,032,192 |
| linear_attn.in_proj_z | 2560 | 4096 | 24 linear | 159,744 | 319,488 | 638,976 |
| linear_attn.in_proj_a | 2560 | 32 | 24 linear | 62,208 | 124,416 | 248,832 |
| linear_attn.in_proj_b | 2560 | 32 | 24 linear | 62,208 | 124,416 | 248,832 |
| linear_attn.out_proj | 4096 | 2560 | 24 linear | 159,744 | 319,488 | 638,976 |
| mlp.gate_proj | 2560 | 9216 | 32 all | 376,832 | 753,664 | 1,507,328 |
| mlp.up_proj | 2560 | 9216 | 32 all | 376,832 | 753,664 | 1,507,328 |
| mlp.down_proj | 9216 | 2560 | 32 all | 376,832 | 753,664 | 1,507,328 |

These match the #143 aggregate table and the #150 target-set tables (sets a–c) exactly.

### Specific claims from PR #150 — all verified

| Claim | Recomputed | Reported | Match |
|---|---|---|---|
| rank-1 o_proj on last 5 full-attention layers | 5 × (4096+2560) = 33,280 | 33,280 | Yes |
| MLP projections on one layer at rank 1 | (2560+9216) + (2560+9216) + (9216+2560) = 35,328 | 35,328 | Yes |
| QFM adapter width 2560, 6 qubits, 1 layer | 6×(2·2560+1+3·1)+2560 = 33,304 | 33,304 | Yes |
| QFM adapter width 2560, 6 qubits, 2 layers | 6×(2·2560+1+3·2)+2560 = 33,322 | 33,322 | Yes |

The #150 CSV row e058 independently confirms `self_attn.o_proj` on final 5 full-attention layers rank 1 = 33,280 (PEFT-verified). The #143 JSON `quantum_feature_map_adapter_counts` confirms 33,304 (1 layer) and 33,322 (2 layers).

## Cumulative-count concern

**Yes, the concern is real for `n_lora_layers_total`, but `trainable_parameters` is not affected.**

From the #143 run3 JSON `lora_counts.groups`, rank 1:

| Group | n_lora_layers_total | n_targeted_named | Match? |
|---|---:|---:|---|
| attention_full_only | 32 | 32 | OK |
| attention_linear_only | 152 | 120 | INFLATED |
| attention_all | 152 | 152 | OK |
| mlp_only | 248 | 96 | INFLATED |
| both_all | 248 | 248 | OK |
| attention_full_plus_mlp | 248 | 128 | INFLATED |

`n_lora_layers_total` exceeds `n_targeted_named` in 3 of 6 groups, so it includes adapters from earlier groups (cumulative behavior when multiple LoRA configs are attached sequentially to the same PEFT model object). Example: `mlp_only` targets 96 modules but reports `n_lora_layers_total=248`, which equals the cumulative total carried from the preceding `attention_all` group (152) plus this group's 96.

Reason: PEFT's layer counter accumulates across sequential `get_peft_model`/attach calls on the same model object.

Effect on reported counts: none on `trainable_parameters` or `lora_parameter_sum`. Both equal `r*(in+out)` summed over only the targeted modules of the current group (e.g. `mlp_only` rank 1 = 96 × 11,776 = 1,130,496, matching the report exactly). Only the diagnostic `n_lora_layers_total` field is inflated/cumulative.

## Comparison #143 vs #150 where they overlap

| Quantity | #143 (run3 JSON / report) | #150 (report + CSV) | Difference |
|---|---:|---:|---|
| o_proj per module rank 1 | 6,656 (shape table) | 6,656 (set a/b) | None |
| MLP per layer rank 1 | 35,328 (set c implied by aggregate 1,130,496 / 32) | 35,328 (set c row c004) | None |
| QFM width 2560, 6 qubits, 1 layer | 33,304 | 33,304 | None |
| QFM width 2560, 6 qubits, 2 layers | 33,322 | 33,322 | None |

No differences found where the two reports overlap; all overlapping numbers agree. The #143 report's narrative does not flag the `n_lora_layers_total` inflation visible in its own JSON.

## Not tested

- No training, optimizer steps, gradients, backward passes, or adapter training.
- No forward pass, generation, inference, perplexity, accuracy, or loss evaluation.
- No model download or quantization conversion; read-only via git show.
- No PEFT verification of all CSV rows (done by #150 on 11 options); this task recomputed by arithmetic only.
- No parameter-budget decision or recommendation; no hypothesis/quality result claimed.
- Qwen3.5-9B not touched.
- Statistics beyond parameter counts/ratios were not computed (no independent arithmetic beyond the r*(in+out) formula shown).
