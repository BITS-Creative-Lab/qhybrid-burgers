# 2026-12-24 prady-laptop - issue #31: Failover smoke test

- worker: prady-laptop (Windows, GPU: NVIDIA GeForce RTX 4060 Laptop GPU)
- base: main @ 4e3c1f8
- models tried: nvidia/nvidia/nemotron-3-ultra-550b-a55b, nvidia/nvidia/nemotron-3.5-super-vl-120b-a12b
- finished with: nvidia/nvidia/nemotron-3.5-super-vl-120b-a12b
- wall time: 2.0 min
- python: 3.12.12

## Agent output (tail)

```

> build · nvidia/nemotron-3.5-super-vl-120b-a12b

→ Read AGENTS.md
→ Read TASK.md

$ Get-ChildItem -LiteralPath results -ErrorAction SilentlyContinue; git branch --show-current
Directory: C:\Users\prady\council-work\issue-31-prady-laptop\results

Mode                 LastWriteTime         Length Name
----                 -------------         ------ ----
d----         24 Dec 2026  3:14 PM                exp
-a---         24 Dec 2026  3:14 PM          13209 REPORT_exp_scaffold_1.md
-a---         24 Dec 2026  3:14 PM          12183 REPORT_headroom_1.md
-a---         24 Dec 2026  3:14 PM           9836 REPORT_pilot_1.md
-a---         24 Dec 2026  3:14 PM          12811 REPORT_redesign_1.md
-a---         24 Dec 2026  3:14 PM           1524 REPORT_testsuite_torch_prady-laptop.md
task/31-prady-laptop

← Write results/failover_smoke_test.md
Wrote file successfully.

→ Read results/failover_smoke_test.md
Done. Created `results/failover_smoke_test.md` with exactly one line (`failover smoke test ok.`), no other changes. On branch `task/31-prady-laptop` per rule 1.

```
