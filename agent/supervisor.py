"""Keeps the worker daemon running and updates it when main changes the agent code.

  python agent/supervisor.py            use this instead of `python agent/agentd.py`

Every --interval seconds it fetches origin/main. If main is ahead:
  - changes outside agent/ (results, docs, AGENTS.md): fast-forward the checkout, no restart. Tasks clone main fresh anyway.
  - changes inside agent/: wait until the roster shows this worker idle (checked twice, 10 s apart), stop the daemon,
    fast-forward, start it again. A task or test run in progress is never interrupted.
  - if the update changed supervisor.py, agentd.py or ghapi.py (code the supervisor itself loaded), the supervisor then
    relaunches itself so it runs the new code and waits for the new copy. If the new copy exits with an error within
    300 s, the old one rolls the checkout back, skips that commit and carries on with the old code.
If the daemon dies within 90 s of an update, the checkout is rolled back to the previous commit and that commit of main
is skipped, so a bad merge cannot leave the worker down. A daemon that keeps crashing at start stops the supervisor.
Needs a clean checkout on branch main; otherwise it logs and does not update.
"""
import argparse, base64, json, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
IGNORE = {"agent/config.json"}
# agent files the supervisor process has already imported or runs; a change to any of them means it must relaunch itself
SELF_FILES = {"agent/supervisor.py", "agent/agentd.py", "agent/ghapi.py"}
EARLY_DEATH = 90
SELF_EARLY_DEATH = 300


def log(*a): print(time.strftime("%H:%M:%S"), "[supervisor]", *a, flush=True)


def needs_restart(files):
    """True if any changed file is daemon code (anything under agent/ except local config and caches)."""
    for f in files:
        f = f.replace("\\", "/")
        if f.startswith("agent/") and f not in IGNORE and "__pycache__" not in f and not f.endswith(".pyc"):
            return True
    return False


def needs_self_restart(files):
    """True if a changed file is code the running supervisor process has already loaded."""
    return any(f.replace("\\", "/") in SELF_FILES for f in files)


def rollback_needed(returncode, lived):
    """True if a relaunched supervisor exited with an error soon after it started (so the update that launched it was bad)."""
    return returncode != 0 and lived < SELF_EARLY_DEATH


def roster_status(comments, worker_id):
    """Status word from this worker's roster comment (idle, busy, reviewing PR #n), or None if not found."""
    for c in comments:
        head = (c.get("body") or "").split("-->")[0]
        if f'"id": "{worker_id}"' in head:
            try: return json.loads(head.split("<!--worker:", 1)[1]).get("status")
            except Exception: return None
    return None


def git(repo, token, *args):
    cmd = ["git"]
    if token:
        hdr = base64.b64encode(f"x-access-token:{token}".encode()).decode()
        cmd += ["-c", f"http.extraheader=AUTHORIZATION: basic {hdr}"]
    r = subprocess.run(cmd + list(args), cwd=repo, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=180)
    if r.returncode:
        err = (r.stderr or r.stdout).strip()[-300:]
        raise RuntimeError(f"git {args[0]} failed: {err.replace(token, '***') if token else err}")
    return r.stdout.strip()


def _ok(repo, *args):
    return subprocess.run(["git", *args], cwd=repo, capture_output=True).returncode == 0


def check_update(repo, token, branch="main"):
    """Fetch origin/branch. Returns None if the checkout is up to date or ahead, else {'head','remote','files'}."""
    git(repo, token, "fetch", "origin", branch)
    head, remote = git(repo, None, "rev-parse", "HEAD"), git(repo, None, "rev-parse", f"origin/{branch}")
    if head == remote or _ok(repo, "merge-base", "--is-ancestor", remote, head):
        return None
    files = git(repo, None, "diff", "--name-only", head, remote).splitlines()
    return {"head": head, "remote": remote, "files": files}


def apply_update(repo, branch="main"):
    """Fast-forward the checkout to origin/branch. Refuses if not on that branch or the merge cannot fast-forward."""
    cur = git(repo, None, "rev-parse", "--abbrev-ref", "HEAD")
    if cur != branch:
        raise RuntimeError(f"checkout is on '{cur}', not '{branch}'; not updating")
    git(repo, None, "merge", "--ff-only", f"origin/{branch}")
    return git(repo, None, "rev-parse", "HEAD")


def start_child():
    return subprocess.Popen([sys.executable, "-u", os.path.join(HERE, "agentd.py")], cwd=ROOT)


def stop_child(p):
    if p.poll() is not None: return
    p.terminate()
    try: p.wait(30)
    except subprocess.TimeoutExpired:
        p.kill(); p.wait(30)


def run(interval):
    sys.path.insert(0, HERE)
    import agentd
    from ghapi import GH
    cfg = agentd.load_config()
    token = os.environ.get(cfg["token_env"])
    if not token: sys.exit(f"set environment variable {cfg['token_env']} first")
    gh = GH(cfg["repo"], token)
    wid = agentd.make_profile(cfg, gh.req("GET", "https://api.github.com/user")["login"])["id"]
    roster = gh.get("/issues", labels="roster", state="open", per_page=1)[0]["number"]
    status = lambda: roster_status(gh.get(f"/issues/{roster}/comments", per_page=100), wid)
    child, started, crashes, last_update, skip = start_child(), time.time(), 0, None, set()
    log(f"daemon started for {wid}; checking main every {interval} s")
    try:
        while True:
            time.sleep(interval)
            if child.poll() is not None:
                code, lived = child.returncode, time.time() - started
                log(f"daemon exited with code {code} after {int(lived)} s")
                if last_update and time.time() - last_update["t"] < EARLY_DEATH:
                    git(ROOT, None, "reset", "--hard", last_update["prev"])
                    skip.add(last_update["remote"])
                    log(f"update {last_update['remote'][:7]} broke the daemon; rolled back to {last_update['prev'][:7]}")
                    last_update, crashes = None, 0
                else:
                    crashes = crashes + 1 if lived < EARLY_DEATH else 0
                    if crashes >= 5: sys.exit("daemon keeps crashing at start; stopping the supervisor")
                    time.sleep(min(10 * crashes, 60))
                child, started = start_child(), time.time()
                continue
            try:
                upd = check_update(ROOT, token)
            except Exception as e:
                log("update check failed:", str(e)[:200]); continue
            if not upd or upd["remote"] in skip: continue
            if not needs_restart(upd["files"]):
                try: apply_update(ROOT); log(f"pulled {upd['remote'][:7]} (no agent code changed, no restart)")
                except Exception as e: log("pull skipped:", str(e)[:200]); skip.add(upd["remote"])
                continue
            try:
                if status() != "idle": log(f"agent code changed in {upd['remote'][:7]}; waiting for the worker to be idle"); continue
                time.sleep(10)
                if status() != "idle": continue
            except Exception as e:
                log("roster check failed:", str(e)[:200]); continue
            log(f"agent code changed in {upd['remote'][:7]}; worker idle: restarting")
            stop_child(child)
            try:
                apply_update(ROOT)
            except Exception as e:
                log("update failed, restarting the old code:", str(e)[:200]); skip.add(upd["remote"])
                child, started = start_child(), time.time(); continue
            if needs_self_restart(upd["files"]):
                log(f"supervisor code changed in {upd['remote'][:7]}; relaunching the supervisor")
                t0 = time.time()
                rc = subprocess.call([sys.executable, "-u", os.path.abspath(__file__), "--interval", str(interval)], cwd=ROOT)
                if not rollback_needed(rc, time.time() - t0): sys.exit(rc)
                try: git(ROOT, None, "reset", "--hard", upd["head"])
                except Exception as e: sys.exit(f"relaunched supervisor failed (exit {rc}) and the rollback failed: {str(e)[:200]}")
                skip.add(upd["remote"])
                log(f"relaunched supervisor failed (exit {rc}) within {SELF_EARLY_DEATH} s; rolled back to {upd['head'][:7]}, staying on the old code")
                child, started = start_child(), time.time()
                continue
            last_update = {"prev": upd["head"], "remote": upd["remote"], "t": time.time()}
            child, started = start_child(), time.time()
    except KeyboardInterrupt:
        log("stopping"); stop_child(child)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--interval", type=int, default=120)
    run(ap.parse_args().interval)
