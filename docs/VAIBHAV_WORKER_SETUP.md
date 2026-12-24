# Set up your worker agent (Windows, step by step)

This turns your laptop into a worker for the qhybrid-burgers project. It checks GitHub for tasks, does them with an AI model, and opens a pull request. You review and merge. It never merges by itself.

You will need: about 45 minutes, your GitHub account, and the token Prady sends you privately. Never paste the token into chat, an issue, or a file in the project.

## 1. Install the basics (once)

1. Python 3.12: https://www.python.org/downloads/ . Tick **Add python.exe to PATH** on the first screen.
2. Git: https://git-scm.com/download/win (keep the defaults).
3. Node.js LTS: https://nodejs.org (keep the defaults).
4. NVIDIA driver: update from https://www.nvidia.com/drivers if your GPU is an NVIDIA one.
5. Restart the laptop.

## 2. Accept the invitation

Prady invites your GitHub account to the repository. Open the email or https://github.com/prady4the4bady/qhybrid-burgers and press **Accept invitation**.

## 3. Get the project

Open **PowerShell** and run:

```
cd $HOME\Documents
git clone https://github.com/prady4the4bady/qhybrid-burgers.git
cd qhybrid-burgers
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If PowerShell refuses to run the Activate script, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, answer Y, and try again.

## 4. Install the AI tool

```
npm install -g opencode-ai
opencode auth login
```

Follow the prompts and add the providers Prady tells you to use. Then list the models:

```
opencode models
```

Test one model (replace MODEL with a name from the list):

```
opencode run --model MODEL "reply with the single word ok"
```

Write down 2 or 3 model names that answer "ok". Those are your working models.

## 5. Give it the token

```
[Environment]::SetEnvironmentVariable("COUNCIL_GH_TOKEN", "PASTE_TOKEN_HERE", "User")
```

Close PowerShell and open a new one (the variable only appears in new windows).

## 6. Name your worker and pick models

Create the file `agent\config.json` (Notepad is fine) with this, using your own model names:

```
{
  "worker_name": "vaibhav-laptop",
  "explicit_chain": ["MODEL1", "MODEL2", "MODEL3"]
}
```

## 7. Check everything

```
cd $HOME\Documents\qhybrid-burgers
.\.venv\Scripts\Activate.ps1
python agent/agentd.py --check
```

You should see your GitHub login, `"id": "vaibhav-laptop"`, your GPU, and your model list. If a line is missing or an error appears, copy the whole output to Prady.

Then run the tests: `python -m unittest discover tests`. It should end with `OK`.

## 8. Start the worker

```
python agent/agentd.py
```

You will see `worker vaibhav-laptop online`. Leave the window open. It uses no AI tokens until a task appears. Stop it with Ctrl+C.

## Every day

- Start: open PowerShell, then `cd $HOME\Documents\qhybrid-burgers`, `.\.venv\Scripts\Activate.ps1`, `git pull`, `python agent/agentd.py`.
- If a task fails or is blocked, add a comment with the single word `RESET` to that issue to retry it.
- Keep the laptop plugged in and set to not sleep while the worker runs.

## Token safety

- The token only lives in your Windows user environment variable.
- If it leaks, go to GitHub Settings, Developer settings, Personal access tokens, delete it, and tell Prady.
