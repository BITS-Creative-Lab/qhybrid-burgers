# Council system: setup and operation

**Roles.** Head (Perplexity, via the GitHub connector): writes task issues, reviews PRs, adjudicates. Workers: one OpenCode agent per machine, run by `agent/agentd.py`. Builder and reviewer must be different workers. Statistics come only from scripts in the repo. The human owner approves every merge.

**How a task flows.** Issue with label `agent-task` -> an eligible worker posts `CLAIM`, the earliest claim wins -> worker clones, branches `task/<n>-<worker>`, runs `opencode run` with model failover -> journal entry + PR -> issue labelled `state:done`. Idle workers only poll GitHub (no LLM tokens).

**Routing labels.** `needs:gpu`, `vram:<GB>`, `target:<worker-id>`, `base:<branch>`, `p0`-`p2`. States: `state:claimed|running|done|failed|blocked`. To retry: remove the state label, comment `RESET`.

## One-time owner setup
1. Merge this PR. Create a fine-grained token (this repo only; Contents, Issues, Pull requests: read/write; 90-day expiry).
2. `setx COUNCIL_GH_TOKEN "<token>"` (Windows) and restart the terminal.
3. `python agent/agentd.py --init-repo` (creates labels and the roster issue).
4. Enable branch protection on `main`: require a PR and 1 approval, block force pushes and deletions (needs GitHub Pro on the repo owner). Do NOT require signed commits for task branches; sign the `prereg-v1` tag instead.

## Add a machine or teammate (about 10 minutes)
1. Owner invites the teammate as collaborator; they accept.
2. Teammate clones the repo, creates the venv, installs `opencode`, runs `opencode auth login` for each provider (OpenCode free models, NVIDIA NIM, OpenRouter), and creates their own fine-grained token.
3. `copy agent\config.example.json agent\config.json`; edit `model_patterns` to match `opencode models` output.
4. `python agent/agentd.py --check` must print their login, worker id, GPU and a non-empty model chain.
5. Install as a service: `agent/install_windows.ps1` (Windows) or `agent/council-agent.service` (Linux). On first start the worker adds itself to the roster issue; the hourly watchdog also lists collaborators who still have no worker.
6. Smoke test: owner creates an issue "hello" with `agent-task` and `target:<worker-id>` asking the agent to add a journal note. Expect a PR.

## Security rules
- Tokens only in environment variables, never in files. `pre-commit install` on every machine (gitleaks).
- Only tasks authored by OWNER/MEMBER/COLLABORATOR run. Treat issue text as code that runs on a laptop.
- Free API providers may log prompts: do not put unpublished sensitive material in tasks that can fall back to them. Prefer local models on the workstation when available.
- Keep laptops awake and plugged in. Close GPU-hungry apps before GPU tasks.
- Backups: every clone is a full copy; the workstation also runs a nightly `git bundle`.

## Status
Written without access to real runners or OpenCode: unit tests cover routing, claims, failover and roster parsing; the end-to-end path is untested until the smoke test above passes.
