# Test Suite Report

## Command
```
python -m unittest discover tests -v
```

## Results
- **Total tests run**: 76
- **Passed**: 50
- **Skipped**: 26
- **Failed**: 0
- **Wall time**: 18.650s

## Environment
- **Python version**: 3.12.12
- **Torch version**: not installed

## Failures
None.

## Not Tested
- GPU paths (torch not installed)
- All 26 skipped tests are marked 'torch is required for experiment model tests', 'torch is required for experiment training tests', or 'RLIMIT_AS test is Linux-only'
- Experiment training tests (require torch)
- Experiment model tests (require torch)
- Linux-specific RLIMIT_AS hard limit tests