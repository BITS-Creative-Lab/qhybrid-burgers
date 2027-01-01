# Worker setup for Vaibhav (OpenCode guides you)

This turns your laptop into a worker for qhybrid-burgers. The worker watches GitHub for issues labelled `agent-task`, does them with an AI model, and opens a pull request. It never merges anything. Prady reviews every PR.

You do Part A by hand, because it involves installs, sign-ins and your private token. Then you start OpenCode and it does Part B with you.

## Part A - What you do yourself (about 20 minutes)

1. **Install three programs.** Python 3.12 (tick "Add python.exe to PATH" on the first screen), Git, and Node.js LTS. Restart the laptop.
2. **Install OpenCode and sign in.** In PowerShell run `npm install -g opencode-ai`, then `opencode auth login`, and add any provider keys you have. The free `opencode/...-free` models need no key.
3. **Create your own GitHub token.** Sign in to GitHub as `Shxxdow132007`. Go to Settings, Developer settings, Personal access tokens, Tokens (classic), Generate new token (classic). Name it `qhybrid-worker`, set an expiry of 30 to 90 days, tick only the `repo` box, and generate it. Copy it. Never paste it into chat, an issue, a file or OpenCode.
4. **Save the token on this laptop.** In PowerShell run the line below, replacing PASTE_TOKEN_HERE. Then close PowerShell and open a new window.

```
[Environment]::SetEnvironmentVariable("COUNCIL_GH_TOKEN", "PASTE_TOKEN_HERE", "User")
```

5. **Download the project.** A GitHub sign-in window may appear; sign in as `Shxxdow132007`.

```
cd $HOME\Documents
git clone https://github.com/prady4the4bady/qhybrid-burgers.git
cd qhybrid-burgers
```

6. **Hand over to OpenCode.** In that folder run `opencode`, type `/models`, choose a free model, then paste this one line:

```
Read docs/VAIBHAV_WORKER_SETUP.md and do Part B. Guide me step by step, say what you are about to run before you run it, and tell me what you did.
```

## Part B - Instructions for the OpenCode agent

You are helping Vaibhav (GitHub user `Shxxdow132007`) set up his worker, named `vaibhav-laptop`, on Windows. Use plain words. Work one step at a time.

Rules:

- The only file you may create or change is `agent\config.json` (it is git-ignored). This one-time setup is the only exception to the repo rule that agents never edit `agent/`. Do not edit anything else. Do not commit, push or create branches.
- Never print, read, echo, copy or ask for the `COUNCIL_GH_TOKEN` environment variable. To test that it exists, use only: `if ($env:COUNCIL_GH_TOKEN) { "token is set" } else { "token is missing" }`
- Do not start the worker (`python agent/agentd.py` without `--check`). Vaibhav starts it himself in step B8.
- If a step fails, stop, show the error, and try the troubleshooting table below. If it is still stuck, tell Vaibhav to send the full output to Prady.

Steps:

**B1. Check the programs.** Run `python --version` (must be 3.12.x), `git --version`, `node --version` and `opencode --version`. If one is missing, tell Vaibhav which Part A step to redo.

**B2. Check the folder and token.** Run `git remote get-url origin`; it must contain `prady4the4bady/qhybrid-burgers`. Run the token test above. If the token is missing, walk Vaibhav through Part A steps 3 and 4, and remind him to open a new PowerShell window afterwards.

**B3. Create the Python environment.** Run these, then confirm that `pip` finished without errors. Do not install torch.

```
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**B4. Find the working models.** Run `opencode models`. Choose up to 6 candidates, trying these first if they are listed: `nvidia/nvidia/nemotron-3.5-super-vl-120b-a12b`, `nvidia/nvidia/nemotron-3.5-lightning-30b-a3b`, `opencode/nemotron-3.5-lightning-free`. For each one run `opencode run --model MODEL "reply with the single word ok"`. Treat a model as failed if it errors or does not answer within 90 seconds. Keep the ones that answer ok, best first. If none work, ask Vaibhav to run `opencode auth login` again.

**B5. Write the config.** Create `agent\config.json` with the working models, saved without a byte-order mark:

```
$json = '{"worker_name": "vaibhav-laptop", "explicit_chain": ["MODEL1", "MODEL2"]}'
[System.IO.File]::WriteAllText((Join-Path (Get-Location) "agent\config.json"), $json, (New-Object System.Text.UTF8Encoding $false))
```

**B6. Check the worker.** Run `python agent/agentd.py --check` and show the full output. It must show `"login": "Shxxdow132007"`, `"id": "vaibhav-laptop"`, his GPU, and the chain you wrote.

**B7. Run the tests.** Run `python -m unittest discover tests`. It should end with `OK`; 2 skipped tests are normal on Windows. Show the last 10 lines.

**B8. Hand back.** Tell Vaibhav in plain words which models work and whether B6 and B7 passed. Then tell him to close OpenCode, open a new PowerShell, and run the following. He should see `worker vaibhav-laptop online; polling every 60 s`. He must leave the window open, keep the laptop plugged in, and stop it from sleeping while the worker runs. Then he should message Prady.

```
cd $HOME\Documents\qhybrid-burgers
.\.venv\Scripts\Activate.ps1
python agent/agentd.py
```

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `Activate.ps1` is blocked | Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, answer Y, retry. |
| "set environment variable COUNCIL_GH_TOKEN" | The token is not saved, or PowerShell was not reopened after saving it. |
| 401 Bad credentials | The token is wrong or expired. Create a new one (Part A step 3) and save it again. |
| 403 or 404 on the repo | The token lacks the `repo` box, or the account is not a collaborator on the repo. |
| "roster issue missing" | Prady must run `python agent/agentd.py --init-repo` once. |
| Empty chain warning | No model answered ok. Run `opencode auth login` again and test other models. |
| JSON error reading the config | The file has a byte-order mark. Rewrite it with the B5 command. |
| `pip install` fails | Send the full output to Prady. |

## Every day

- Start: open PowerShell, `cd $HOME\Documents\qhybrid-burgers`, activate the environment, `git pull`, then `python agent/agentd.py`.
- If a task ends as failed or blocked, post a comment with the single word `RESET` on that issue to retry it.
- If the token leaks, delete it in GitHub (Settings, Developer settings, Personal access tokens) and tell Prady.
