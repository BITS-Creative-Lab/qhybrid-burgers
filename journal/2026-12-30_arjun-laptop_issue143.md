# 2026-12-30 arjun-laptop - issue #143: Qwen3.5-4B install and measured forward pass, no training (arjun-laptop)

- worker: arjun-laptop (Windows, GPU: NVIDIA GeForce RTX 5060 Laptop GPU)
- base: main @ d70e00e
- models tried: opencode/deepseek-v4.1-flash-free
- finished with: opencode/deepseek-v4.1-flash-free
- wall time: 31.5 min
- python: 3.12.10

## Agent output (tail)

```
un-laptop.md', LF will be replaced by CRLF the next time Git touches it
[task/143-arjun-laptop d70e00e] Task #143: measured Qwen3.5-4B 4-bit forward pass report (arjun-laptop)
 1 file changed, 229 insertions(+)
 create mode 100644 results/REPORT_qwen35_measure_arjun-laptop.md
> build · deepseek-v4.1-flash-free
Task #143 completed on branch `task/143-arjun-laptop`.

**Report:** `results/REPORT_qwen35_measure_arjun-laptop.md`  
**Primary JSON record:** `results/qwen35_measure_arjun-laptop_run5.json`

Key measured results for `Qwen/Qwen3.5-4B` in 4-bit (NF4) on the RTX 5060 Laptop GPU:
- Load time: **14.195 s**
- Forward pass (10-token fixed prompt): **2.866 s**, **3.490 tokens/s**
- Peak allocated VRAM (`torch.cuda.max_memory_allocated`): **3,332,551,168 bytes (3.104 GiB)**
- `nvidia-smi` memory after forward: **4,234 MiB / 8,151 MiB**
- Base-weight hash check: **all 9 selected tensors identical before and after** the forward pass
- LoRA parameter counts (ranks 1/2/4) and 6-qubit hidden-stream adapter counts are in the report table; no budget was chosen.

Environment/versions: new `.venv-qwen` with torch `2.11.0+cu128`, transformers `5.27.1`, peft `0.22.0`, bitsandbytes `0.51.0`, accelerate `1.16.0`; existing experiment environment untouched. Download was 9.34 GB public, no login/payment.

Tests: `python -m unittest discover tests` -> **Ran 195 tests, OK (skipped=2)**, exit code 0 (0 failures, 0 errors).  
Not tested: Qwen3.5-9B, adapter training, output quality/generation.

```
