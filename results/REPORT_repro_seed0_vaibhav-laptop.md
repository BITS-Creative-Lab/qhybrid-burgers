# Report: REPORT_repro_seed0_vaibhav-laptop

Task: #55 Cross-hardware repeat: seed 0 on vaibhav-laptop (RTX 5050).
Output directory: results/exp/repro_seed0_vaibhav-laptop/ (separate from results/exp/real/; reproducibility check only, not part of preregistered analysis).

## Specs
- Issue: 55
- Worker: vaibhav-laptop
- Branch: task/55-vaibhav-laptop
- Git SHA: 4739fc8f3961d9e9f63c79114580ff6793e7fd58
- Seed: 0
- Budget: 300
- Steps: 500
- LR grid: {1e-4, 3e-4, 1e-3, 3e-3} (unchanged)
- Adapters: mlp_fm, fourier_fm, quantum_fm, quantum_ablated_fm, lora_fm (+ no_adapter reference)

## Commands run
1. `git pull origin main` (already up to date)
2. `python -m unittest discover tests` -> 112 tests, OK (skipped=2)
3. `python -m experiment.real_run --seeds 0 --budget 300 --steps 500 --out-dir results/exp/repro_seed0_vaibhav-laptop`

## Environment / versions
- GPU: NVIDIA GeForce RTX 5050 Laptop GPU
- torch: 2.14.1+cu130
- cuda: 13.0
- python: 3.12.10
- device: cuda

## Timing
- Start: 25 December 2026 01:02:17
- End: 25 December 2026 01:31:24
- Driver wall time: 1700.8 s (~28.3 min)
- Overall clock wall time: ~1727 s (~28.8 min)

## JSON files written (6)
results/exp/repro_seed0_vaibhav-laptop/:
1. real_no_adapter_seed0.json
2. real_mlp_fm_seed0.json
3. real_fourier_fm_seed0.json
4. real_quantum_fm_seed0.json
5. real_quantum_ablated_fm_seed0.json
6. real_lora_fm_seed0.json

## Chosen LR per adapter (this repeat vs main seed0)
| adapter | chosen_lr (repeat) | chosen_lr (main) | matched? |
|---|---|---|---|
| mlp_fm | 0.003 | 0.003 | yes |
| fourier_fm | 0.003 | 0.003 | yes |
| quantum_fm | 0.003 | 0.003 | yes |
| quantum_ablated_fm | 0.003 | 0.003 | yes |
| lora_fm | 0.003 | 0.003 | yes |
| no_adapter | null | null | yes |

Chosen LR matched for every adapter: yes.

## Comparison table (test shock-region relative L2)
| adapter | repeat (this run) | main (results/exp/real/real_<adapter>_seed0.json) | abs difference |
|---|---|---|---|
| no_adapter | 0.6103265698348399 | 0.6103265696409552 | 0.0000000001938847 |
| mlp_fm | 0.5327518634734404 | 0.5327519364158035 | 0.0000000729423631 |
| fourier_fm | 0.5470546827631617 | 0.5470547536515341 | 0.0000000708883724 |
| quantum_fm | 0.4916521403051667 | 0.4916521077798113 | 0.0000000325253554 |
| quantum_ablated_fm | 0.5004758893452039 | 0.5004759015123775 | 0.0000000121671736 |
| lora_fm | 0.5462186998724073 | 0.5462187376284139 | 0.0000000377560066 |

## base_unchanged
base_unchanged = true for every record (all 6 records). Final driver message: "real-run driver finished in 1700.8s; base unchanged = True".

## Notes / not tested
- No hypothesis claims, no decision-rule statements, no explanation of the differences (per task).
- Paired-bootstrap / analyze.py not run (repeat files are a reproducibility check only, not part of preregistered analysis).
- No existing files under results/exp/real/, experiment/, burgers/, agent/, .github/ were edited.
