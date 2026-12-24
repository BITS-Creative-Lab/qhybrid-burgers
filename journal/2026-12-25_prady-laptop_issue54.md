# 2026-12-25 prady-laptop - issue #54: Analysis: paired bootstrap on seeds 0-9 on prady-laptop

- worker: prady-laptop (Windows, GPU: NVIDIA GeForce RTX 4060 Laptop GPU)
- base: main @ 4739fc8
- models tried: nvidia/nvidia/nemotron-3.5-super-vl-120b-a12b
- finished with: nvidia/nvidia/nemotron-3.5-super-vl-120b-a12b
- wall time: 4.4 min
- python: 3.12.12

## Agent output (tail)

```
on

$ python -c "
import json, glob, os
files = sorted(glob.glob('results/exp/real/real_*.json'))
print('files:', len(files))
bad = []
for f in files:
    r = json.load(open(f))
    b = r.get('base_unchanged')
    if b is False:
        bad.append((f, b))
print('base_unchanged false:', bad)
print('distinct values:', sorted({str(json.load(open(f)).get('base_unchanged')) for f in files}))
"
files: 60
base_unchanged false: []
distinct values: ['True']

$ git rev-parse HEAD
4739fc8f3961d9e9f63c79114580ff6793e7fd58

← Write results/REPORT_analysis_seeds0-9_prady-laptop.md
Wrote file successfully.

$ git status --short
?? analyze_output.txt
?? results/REPORT_analysis_seeds0-9_prady-laptop.md
?? results/exp/real/analysis.json

I accidentally created an extra file `analyze_output.txt`; removing it to keep only the two required new files.
$ Remove-Item analyze_output.txt
(no output)

Done. Task #54 complete:

- `git pull origin main` — already up to date (SHA 4739fc8f...)
- `python -m unittest discover tests` — 112 tests, OK (skipped=2)
- `python -m experiment.analyze --in-dir results/exp/real --seeds 0 1 2 3 4 5 6 7 8 9 --out results/exp/real/analysis.json` — exited 0
- 60 result files found (seeds 0-9); none missing; no file had `base_unchanged` false
- Decision: **success** (both CIs strictly below zero)
- Created only the two required files: `results/exp/real/analysis.json` and `results/REPORT_analysis_seeds0-9_prady-laptop.md` (no commit, per AGENTS.md rule)

```
