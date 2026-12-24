# Report: Real Run Seeds 5-9 on vaibhav-laptop

## Commands Run

1. `git pull origin main` — already up to date; on branch `task/47-vaibhav-laptop`
2. `python -m unittest discover tests` — 112 tests, OK (skipped=2)
3. `python -m experiment.real_run --seeds 5 6 7 8 9 --budget 300 --steps 500 --out-dir results/exp/real`

## Specs

- Git SHA: `bfff3fcaf07701d5337d5f1a340fbbb8f4f15bbe`
- GPU: NVIDIA GeForce RTX 5050 Laptop GPU
- CUDA: 13.0 (torch 2.14.1+cu130)
- Python: 3.12.10
- Budget: 300
- Steps: 500
- Adapters: quantum_fm, quantum_ablated_fm, mlp_fm, fourier_fm, lora_fm (no_adapter recorded automatically)
- Seeds: 5, 6, 7, 8, 9

## Results

Total wall time (driver reported): 7963.7s
Number of JSON files written: 30 (5 seeds × 6 adapters including no_adapter)
Output directory: `results/exp/real/`

### Chosen LR per (seed, adapter)

| seed | quantum_fm | quantum_ablated_fm | mlp_fm | fourier_fm | lora_fm | no_adapter |
|------|------------|--------------------|--------|------------|---------|------------|
| 5    | 0.003      | 0.003              | 0.003  | 0.003      | 0.003   | None       |
| 6    | 0.003      | 0.003              | 0.003  | 0.003      | 0.003   | None       |
| 7    | 0.003      | 0.003              | 0.003  | 0.003      | 0.003   | None       |
| 8    | 0.003      | 0.003              | 0.003  | 0.003      | 0.003   | None       |
| 9    | 0.003      | 0.003              | 0.003  | 0.003      | 0.003   | None       |

### Test Shock-Region Relative L2 per (seed, adapter)

| seed | quantum_fm | quantum_ablated_fm | mlp_fm | fourier_fm | lora_fm | no_adapter |
|------|------------|--------------------|--------|------------|---------|------------|
| 5    | 0.504917   | 0.523249           | 0.536558 | 0.545894   | 0.541442 | 0.610327   |
| 6    | 0.492686   | 0.522078           | 0.536308 | 0.551889   | 0.551465 | 0.610327   |
| 7    | 0.502911   | 0.506954           | 0.540391 | 0.548577   | 0.547402 | 0.610327   |
| 8    | 0.495486   | 0.506897           | 0.533908 | 0.547365   | 0.550867 | 0.610327   |
| 9    | 0.521167   | 0.502160           | 0.539241 | 0.547604   | 0.548189 | 0.610327   |

### Base Unchanged

`base_unchanged` was `true` for every record.

## Test Results

`python -m unittest discover tests`: Ran 112 tests, OK (skipped=2).

## Not Tested

- No hypothesis claims made.
- No decision-rule statements made.
- Paired-bootstrap analysis (experiment/analyze.py) was not run as part of this task.