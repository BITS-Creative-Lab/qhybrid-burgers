# 2026-12-30 prady-laptop - issue #151: Trace checkpoint hash mismatch e18705c8 vs 53eaef74, read-only (prady-laptop)

- worker: prady-laptop (Windows, GPU: NVIDIA GeForce RTX 4060 Laptop GPU)
- base: main @ 01d3fa8
- models tried: nvidia/nvidia/nemotron-3.5-super-vl-120b-a12b, nvidia/nvidia/nemotron-3.5-super-vl-120b-a12b
- finished with: nvidia/nvidia/nemotron-3.5-super-vl-120b-a12b
- wall time: 11.7 min
- python: 3.12.12

## Agent output (tail)

```
s `e18705c8...`; the adhyayan-laptop fact-check computed `53EAEF74...` — mismatch confirmed on two machines.
- **Step 3 (history):** Both git-history commits (`d5237cb`, `bf72b2a`) share blob `3a041a54...`; every version hashes to `53EAEF74...` (size 588,152). **No historical version hashes to `e18705c8`; all hash to `53eaef74`.**
- **Step 4:** `core.autocrlf`/`core.eol` unset, no `.gitattributes`, no LFS, `*.pt` not binary, working tree == committed blob. No conversion explains the mismatch.
- **Step 5 (records):** All 60 per-seed JSON records carry `base_checksum_before`/`after` = `e18705c8...`; none carries `53eaef74`. `analysis.json` has no checksum field.
- **Step 6:** All `s1200_seed0` versions are 588,152 bytes; only the unrelated `s400_seed0` differs (588,133).
- **Step 7:** 23 local copies found (21 under `council-work/issue-*`, 2 earlier clones under `Documents\Creativelab\`); all 588,152 bytes, all `53EAEF74...`; none `e18705c8`.

**Evidence summary:** `e18705c8` appears only as a recorded value (in the addendum and 60 JSON records), never as a computed file hash. Every copy and every historical version computes to `53EAEF74...`. **Cause not established** — the evidence shows what the file hashes to, but not how `e18705c8` was derived or which hash is "right" (not decided, per the task).

Temp-file cleanup was rejected by permissions; temp files live under `%TEMP%` (outside the repo) and don't affect anything. No tests were run (read-only trace, no code changed).

```
