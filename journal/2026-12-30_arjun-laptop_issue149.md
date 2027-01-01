# 2026-12-30 arjun-laptop - issue #149: Count LoRA options near the 33k quantum-adapter size for Qwen3.5-4B, counting only (arjun-laptop)

- worker: arjun-laptop (Windows, GPU: NVIDIA GeForce RTX 5060 Laptop GPU)
- base: main @ 7527973
- models tried: opencode/deepseek-v4.1-flash-free
- finished with: opencode/deepseek-v4.1-flash-free
- wall time: 7.6 min
- python: 3.12.10

## Agent output (tail)

```
\.tmp|tmp$'
results/REPORT_lora_param_options_arjun-laptop.md
results/lora_param_options_arjun-laptop.csv
results/lora_param_options_arjun-laptop.json
> build · deepseek-v4.1-flash-free
Task #149 completed on branch `task/149-arjun-laptop` (commit `7527973`).

Deliverables:
- `results/lora_param_options_arjun-laptop.csv` — 486-row full table across target sets (a)–(e), ranks 1/2/4, with ratios and 10% markers.
- `results/lora_param_options_arjun-laptop.json` — run record with git SHA, config, seeds, versions, hardware, wall time, PEFT verification, and quantum adapter counts.
- `results/REPORT_lora_param_options_arjun-laptop.md` — commands/outputs, tables, closest-10 options, PEFT verification, quantum counts, and Not tested section.

Key results:
- Closest option: `33,280` parameters (ratio `0.998740` to `33,322`) for rank-1 `o_proj` on 5 full-attention layers, `in_proj_z` on 5 linear-attention layers, or `out_proj` on 5 linear-attention layers.
- 32 rows fall within 10% of `33,322`.
- PEFT verification on the cached 4-bit model: 11 options verified, all matched the formula; 0 mismatches.
- `QuantumFeatureMapAdapter` real-class counts at width 2560 matched the formula for all 12 `n_qubits` × `layers` combinations; `n_qubits=6, layers=2` = `33,322`.
- Tests: `Ran 195 tests in 92.528s`, `OK (skipped=2)` — 0 failed, 0 errors, 2 skipped.
- Temporary script deleted; working tree clean. No training, forward pass, generation, model download, or Qwen3.5-9B work was performed.

```
