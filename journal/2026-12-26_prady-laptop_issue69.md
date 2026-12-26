# 2026-12-26 prady-laptop - issue #69: Design note: noise tests for the quantum adapter

- worker: prady-laptop (Windows, GPU: NVIDIA GeForce RTX 4060 Laptop GPU)
- base: main @ ae14bf5
- models tried: nvidia/nvidia/nemotron-3.5-super-vl-120b-a12b
- finished with: nvidia/nvidia/nemotron-3.5-super-vl-120b-a12b
- wall time: 4.1 min
- python: 3.12.12

## Agent output (tail)

```
ted_matches_count_but_not_output) ... ok
test_bell_state_probs_and_correlations (test_experiment.SimulatorTests.test_bell_state_probs_and_correlations) ... ok
test_gradients_flow_to_every_quantum_parameter (test_experiment.SimulatorTests.test_gradients_flow_to_every_quantum_parameter) ... ok
test_norm_preserved_for_entangling_and_ablated_circuits (test_experiment.SimulatorTests.test_norm_preserved_for_entangling_and_ablated_circuits) ... ok
test_qubit_bounds (test_experiment.SimulatorTests.test_qubit_bounds) ... ok
test_simulator_is_deterministic (test_experiment.SimulatorTests.test_simulator_is_deterministic) ... ok
test_determinism_same_seed_on_cpu (test_experiment.TrainingTests.test_determinism_same_seed_on_cpu) ... ok
test_records_base_unchanged_and_param_counts (test_experiment.TrainingTests.test_records_base_unchanged_and_param_counts) ... ok
test_saved_json_matches_record (test_experiment.TrainingTests.test_saved_json_matches_record) ... ok
test_smoke_two_seeds_all_adapters_under_three_minutes (test_experiment.TrainingTests.test_smoke_two_seeds_all_adapters_under_three_minutes) ... ok
test_sweep_lr_selects_on_validation_shock_metric (test_experiment.TrainingTests.test_sweep_lr_selects_on_validation_shock_metric) ... ok

----------------------------------------------------------------------
Ran 24 tests in 4.996s

OK

← Write docs/NOISE_TEST_PLAN.md
Wrote file successfully.

All 24 existing tests pass. Now I'll write the design note and the report.

```
