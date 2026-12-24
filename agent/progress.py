"""Live progress for a running task: one console line and one GitHub issue comment, refreshed every tick.

Called from proc_runner while the agent runs. Never raises: a failure here must not affect the task.
The issue number and worker id come from the work folder name (issue-<n>-<worker>). The token is read from the
daemon's own environment (the agent process never sees it) and is scrubbed from everything that is posted.
"""
import json, os, re, subprocess, time

HERE = os.path.dirname(os.path.abspath(__file__))
ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
_state = {}


def _cfg():
    c = json.load(open(os.path.join(HERE, "config.example.json"), encoding="utf-8-sig"))
    p = os.path.join(HERE, "config.json")
    if os.path.exists(p):
        c.update(json.load(open(p, encoding="utf-8-sig")))
    return c


def _tail(path, token):
    with open(path, "rb") as f:
        f.seek(0, 2)
        f.seek(max(0, f.tell() - 4000))
        txt = f.read().decode("utf-8", errors="replace")
    txt = ANSI.sub("", txt).replace("```", "'''")
    if token:
        txt = txt.replace(token, "***")
    lines = [l for l in txt.splitlines() if l.strip()]
    return "\n".join(lines[-8:])[-700:]


def tick(cwd, logpath, elapsed):
    try:
        _tick(cwd, logpath, elapsed)
    except Exception as e:
        print(time.strftime("%H:%M:%S"), "[progress] skipped:", str(e)[:150], flush=True)


def _tick(cwd, logpath, elapsed):
    m = re.match(r"issue-(\d+)-(.+)$", os.path.basename(os.path.normpath(cwd)))
    if not m:
        return
    n, worker = int(m.group(1)), m.group(2)
    cfg = _cfg()
    token = os.environ.get(cfg["token_env"])
    r = subprocess.run(["git", "status", "--porcelain"], cwd=cwd, capture_output=True, text=True,
                       encoding="utf-8", errors="replace", timeout=20)
    files = [l for l in r.stdout.splitlines() if l.strip()]
    tail = _tail(logpath, token)
    mins = round(elapsed / 60, 1)
    last = tail.splitlines()[-1][:110] if tail else "(no output yet)"
    print(time.strftime("%H:%M:%S"), f"[progress] issue #{n} {worker}: {mins}/{cfg['max_task_minutes']} min, "
          f"{len(files)} changed file(s) | {last}", flush=True)
    if not token:
        return
    from ghapi import GH
    gh = GH(cfg["repo"], token)
    body = (f"**Live progress** from `{worker}`: {mins} of {cfg['max_task_minutes']} min, "
            f"{len(files)} changed file(s). Updated {time.strftime('%H:%M:%S UTC', time.gmtime())}.\n\n"
            + ("Files:\n" + "\n".join(f"- `{l.strip()}`" for l in files[:15]) + "\n\n" if files else "No files changed yet.\n\n")
            + "Last output:\n```\n" + (tail or "(none)") + "\n```")
    key = (n, cwd)
    cid, prev = _state.get(key, (None, 0))
    if cid and elapsed >= prev:
        gh.patch(f"/issues/comments/{cid}", {"body": body})
    else:
        cid = gh.post(f"/issues/{n}/comments", {"body": body})["id"]
    _state[key] = (cid, elapsed)
