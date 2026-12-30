# 2026-12-30 prady-laptop - issue #159: Verify LoRA parameter counts in PR #150 and the cumulative-count concern, read-only (prady-laptop)

- worker: prady-laptop (Windows, GPU: NVIDIA GeForce RTX 4060 Laptop GPU)
- base: main @ 0356b84
- models tried: nvidia/nvidia/nemotron-3.5-super-vl-120b-a12b
- finished with: nvidia/nvidia/nemotron-3.5-super-vl-120b-a12b
- wall time: 7.6 min
- python: 3.12.12

## Agent output (tail)

```
ead of 'origin/main' by 1 commit.
  (use "git push" to publish your local commits)

Untracked files:
  (use "git add <file>..." to include in what will be committed)
	results/REPORT_lora_count_check_prady-laptop.md

nothing added to commit but untracked files present (use "git add" to track)

The task is complete. Summary:

**Read-only verification of PR #150 (branch `task/149-arjun-laptop`) and #143 (`task/143-arjun-laptop`), all done via `git show` — no files edited, nothing trained/downloaded.**

All four claims from PR #150 verified by hand-written arithmetic `r*(in+out)`:
- rank-1 `o_proj` on last 5 full-attention layers = 33,280 ✓
- MLP projections on one layer rank 1 = 35,328 ✓
- QFM adapter width 2560, 6 qubits: 1 layer = 33,304, 2 layers = 33,322 ✓

**Cumulative-count concern:** Yes for `n_lora_layers_total`, no for `trainable_parameters`. In the #143 run3 JSON, `n_lora_layers_total` exceeds `n_targeted_named` in 3 of 6 groups (e.g. `mlp_only`: 248 vs 96) because PEFT's layer counter accumulates across sequential LoRA attach calls on the same model object. `trainable_parameters`/`lora_parameter_sum` are unaffected — they count only the current group's targeted modules (match `r*(in+out)` exactly).

**#143 vs #150 comparison:** all overlapping numbers agree; no differences found.

Report written: `results/REPORT_lora_count_check_prady-laptop.md` (new file only, on branch `task/159-prady-laptop`). No source changed, so no tests were affected by this read-only task.

```
