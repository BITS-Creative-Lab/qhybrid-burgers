# Burgers' test harness

Runs the same code on a laptop or on the workstation. It reads the device specs, then ramps the Burgers' grid size and a statevector qubit count upward, and stops before the device's limit.

```
pip install -r requirements.txt
python burgers/run_burgers.py --mode probe                # specs and limits only
python burgers/run_burgers.py --mode ramp --max-minutes 10 # full ramp, writes results/<host>_report.json
```

Stop conditions: memory above safe-fraction (default 0.6) of free RAM or GPU memory, free RAM running low, a predicted next step that would exceed the time budget, or GPU temperature of 85 C or more.

Scope: this is a hardware-aware data generator and statevector stress test. It does not yet contain the neural operator or the quantum adapter comparison.

Tested on an 8 GB CPU-only Linux sandbox. Not yet tested on a GPU, Windows or macOS. Memory estimates for the Burgers' stage are heuristics. The qubit ramp uses CuPy when installed with a CUDA GPU, otherwise NumPy.
