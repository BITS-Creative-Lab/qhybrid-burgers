# Report: results/REPORT_noise_plan_prady-laptop.md

Task #69: design note for noise tests (docs/weeks 12-15). Worker: prady-laptop. Branch: task/69-prady-laptop.

## Specs
- Deliverable: `docs/NOISE_TEST_PLAN.md` (design note only). Per TASK.md: no training, no GPU use, no code changes, no claims about results.
- Scope: six questions in TASK.md §7-14 (noise injection points; adapter weight persistence in real_run.py; test matrix with preregistered metric + GPU-time estimate; file layout; risks/open questions; exploratory-outside-decision-rule statement).

## Files read
- experiment/models.py (StatevectorSimulator:299, run:383, z_expectations:429, QuantumAdapter.forward:523, _QuantumFeatureMapBase.forward:737, _quantum_fm_dims:785)
- experiment/train.py (run:318, _eval_metrics:152)
- experiment/real_run.py (run_adapter:201, _adapter_record:136, _write_record:163)
- experiment/metrics.py (all_errors:91, shock_mask:41, relative_l2:64)
- experiment/PREREGISTRATION.md (primary metric:51-62; seeds/splits)
- experiment/PREREGISTRATION_ADDENDUM_1.md (feature-map adapters, budget 300, seeds 0..9, n_qubits<=6)
- docs/proposal.md, docs/schedule.md (weeks 12-15 = noise tests)
- results/exp/quantum_resource_sweep_prady-laptop.json (RTX 4060 Laptop GPU, torch 2.6.0+cu124, cuda 12.4; n_qubits=10 step_time_mean_ms=51.93)
- results/exp/quantum_resource_sweep.json (not used for numbers; different torch/cuda)

## Files created
- docs/NOISE_TEST_PLAN.md (new file only)

## Commands run
- `git branch --show-current`, `git rev-parse HEAD`, `git log --oneline -5` (confirm branch task/69-prady-laptop, HEAD c7bdb68)
- `git status --short` (only docs/NOISE_TEST_PLAN.md untracked)
- Directory listings of docs/, tests/, experiment/ via Get-ChildItem

## Results
- Design note written covering all six required items, citing exact file:function names.
- Finding: real_run.py does NOT save trained adapter weights (run_adapter calls sweep_lr_instrumented with save=False; _write_record writes JSON only). What would be needed is documented (torch.save of adapter.state_dict under a new checkpoints dir) but not implemented.
- GPU-time estimate uses numbers from results/exp/quantum_resource_sweep_prady-laptop.json (n_qubits=10: ~26 s per 500-step run, ~104 s per 4-LR sweep) and flags that the addendum's quantum_fm config (budget 300, n_qubits<=6) per-step time is unknown/not in the sweep files.

## Tests
- No tests run and no tests added: this is a design-only task with no code changes (per TASK.md). tests/ and experiment/ are untouched. experiment/PREREGISTRATION*.md, burgers/, agent/, .github/ untouched.

## Problems / not tested
- Nothing failed. Not verified empirically: GPU-time estimates are derived from the sweep JSON and marked as estimates; the feature-map-config per-step time was not measured (no GPU use permitted by this task).
- No experiment was run; no results JSON was written under results/ (rule 5 not applicable: no experiment).
