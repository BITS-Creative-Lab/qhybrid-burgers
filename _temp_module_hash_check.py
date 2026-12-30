"""TEMP script for task #153 (read-only). Loads the frozen base checkpoint with
the same loader as experiment.real_run (experiment.headroom.load_base_instrumented)
and hashes it with the EXISTING function imported from experiment.real_run
(which re-exports experiment.train._sha256_module). No training, no writes."""
import torch
from experiment.headroom import TrainConfig, load_base_instrumented
from experiment.real_run import _sha256_module

PINNED = "e18705c8227f272a8c595486ae6515f5eb28cf340c7ddc912f72bd01190109a4"
FILE_SHA = "53eaef74dd9352373514d0386d35acf9cfa3ac6f856b33ca445d40cc8c4ec77b"

print("torch", torch.__version__)
print("cuda_available", bool(torch.cuda.is_available()))
print("cuda_version", getattr(torch.version, "cuda", None))

devices = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
results = {}
for device_name in devices:
    device = torch.device(device_name)
    config = TrainConfig()
    config.device = device_name
    base = load_base_instrumented(config, device)
    h = _sha256_module(base)
    results[device_name] = h
    print(device_name, h)
    print(device_name, "equals_pinned", h == PINNED)
    print(device_name, "equals_file_sha", h == FILE_SHA)

if len(results) == 2:
    print("cpu_gpu_agree", results["cpu"] == results["cuda"])
