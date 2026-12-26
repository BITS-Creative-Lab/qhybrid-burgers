"""Worker daemon. Polls GitHub for tasks, runs OpenCode with model failover, opens a PR.
Idle cost: one HTTP request per poll and ZERO LLM tokens.

  python agent/agentd.py --check       verify token, repo access, opencode, models, GPU
  python agent/agentd.py --init-repo   (owner, once) create labels and the roster issue
  python agent/agentd.py --once        poll once
  python agent/agentd.py               run forever
"""
import argparse, base64, datetime as dt, json, os, platform, re, shutil, signal, subprocess, sys, time, uuid
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import earlypr as EP
import failover as F
import routing as R
import safety as S
import fsutil
import proc_runner
import progress
import reviewer as V
import sync
import taskcheck as T
from ghapi import GH

HERE = os.path.dirname(os.path.abspath(__file__))
LABELS = {"agent-task": "0e8a16", "roster": "5319e7", "worker-offline": "d93f0b", "needs:gpu": "fbca04",
          "state:claimed": "c5def5", "state:running": "1d76db", "state:done": "0e8a16",
          "state:failed": "b60205", "state:blocked": "e99695", "p0": "b60205", "p1": "fbca04", "p2": "c2e0c6"}
COOLDOWNS = {}
REVIEWED = set()


def now_iso(): return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
def log(*a): print(time.strftime("%H:%M:%S"), *a, flush=True)


def load_config():
    cfg = json.load(open(os.path.join(HERE, "config.example.json")))
    p = os.path.join(HERE, "config.json")
    if os.path.exists(p): cfg.update(json.load(open(p)))
    return cfg


def gpu_info():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=15).stdout.strip().splitlines()
        return [(l.split(",")[0].strip(), float(l.split(",")[1]) / 1024) for l in out if "," in l]
    except Exception:
        return []


def make_profile(cfg, login):
    g = gpu_info()
    wid = cfg["worker_name"] or f"{login}-{platform.node()}"
    return {"id": re.sub(r"[^A-Za-z0-9_.-]", "-", wid).lower(), "login": login, "host": platform.node(),
            "os": platform.system(), "gpus": [n for n, _ in g], "vram_gb": round(max([v for _, v in g] or [0]), 1)}


def hb_body(p, status, task=None):
    meta = {**p, "status": status, "task": task, "ts": now_iso()}
    return (f"<!--worker:{json.dumps(meta)}-->\n**{p['id']}** - {status}" + (f" (issue #{task})" if task else "")
            + f"\nGPU: {', '.join(p['gpus']) or 'none'} ({p['vram_gb']} GB) | seen {meta['ts']}")


class Roster:
    def __init__(self, gh, p):
        self.gh, self.p, self.cid, self.n = gh, p, None, None
        r = gh.get("/issues", labels="roster", state="open", per_page=1)
        if not r: raise RuntimeError("roster issue missing; owner must run --init-repo")
        self.n = r[0]["number"]
        for c in gh.get(f"/issues/{self.n}/comments", per_page=100):
            if f'"id": "{p["id"]}"' in c["body"].split("-->")[0]: self.cid = c["id"]

    def beat(self, status, task=None):
        body = hb_body(self.p, status, task)
        if self.cid: self.gh.patch(f"/issues/comments/{self.cid}", {"body": body})
        else: self.cid = self.gh.post(f"/issues/{self.n}/comments", {"body": body})["id"]


def git(cfg, token, cwd, *args):
    hdr = base64.b64encode(f"x-access-token:{token}".encode()).decode()
    r = subprocess.run(["git", "-c", f"http.extraheader=AUTHORIZATION: basic {hdr}", *args], cwd=cwd,
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode: raise RuntimeError(f"git {args[0]} failed: {r.stderr.strip()[-400:].replace(token, '***')}")
    return r.stdout.strip()


def set_state(gh, n, state):
    for s in R.BUSY:
        if s != state:
            try: gh.req("DELETE", f"/issues/{n}/labels/{s.replace(':', '%3A')}")
            except Exception: pass
    gh.post(f"/issues/{n}/labels", {"labels": [state]})


def apply_resets(gh, issues, allowed_authors=None):
    """A trusted RESET newer than the last failure clears state:failed / state:blocked so the task can be claimed again."""
    for i in issues:
        if not (R.label_names(i) & R.RETRYABLE) or i.get("author_association") not in R.TRUSTED: continue
        if not R.author_allowed(i, allowed_authors): continue
        n = i["number"]
        if R.reset_pending(gh.get(f"/issues/{n}/comments", per_page=100)):
            for s in R.RETRYABLE:
                try: gh.req("DELETE", f"/issues/{n}/labels/{s.replace(':', '%3A')}")
                except Exception: pass
            R.strip_busy(i)
            log("reset applied to issue", n)


def try_claim(gh, p, issue):
    n = issue["number"]
    c = gh.post(f"/issues/{n}/comments", {"body": f"CLAIM {p['id']} {uuid.uuid4().hex[:8]}"})
    time.sleep(6)
    if R.claim_winner(gh.get(f"/issues/{n}/comments", per_page=100)) != p["id"]:
        try: gh.req("DELETE", f"/issues/comments/{c['id']}")
        except Exception: pass
        return False
    set_state(gh, n, "state:claimed")
    return True


def kill_tree(proc):
    """Kill the agent and every child it started (taskkill /T on Windows, process group elsewhere)."""
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True, timeout=30)
        else:
            os.killpg(proc.pid, signal.SIGKILL)
    except Exception:
        try: proc.kill()
        except Exception: pass


def agent_env(cfg):
    """Environment for the agent process: the GitHub token is removed so the model cannot read or leak it."""
    env = {k: v for k, v in os.environ.items() if k != cfg["token_env"]}
    env["GIT_TERMINAL_PROMPT"] = "0"
    return env


def run_task(cfg, gh, token, p, issue):
    n, spec = issue["number"], R.parse_labels(R.label_names(issue))
    wd = os.path.join(os.path.expanduser(cfg["work_dir"]), f"issue-{n}-{p['id']}")
    EP.forget(wd)
    fsutil.rmtree_force(wd)
    os.makedirs(os.path.dirname(wd), exist_ok=True)
    git(cfg, token, ".", "clone", f"https://github.com/{cfg['repo']}.git", wd)
    branch = f"task/{n}-{p['id']}"
    git(cfg, token, wd, "checkout", "-b", branch, f"origin/{spec['base']}")
    git(cfg, token, wd, "config", "user.name", f"council-{p['id']}")
    git(cfg, token, wd, "config", "user.email", f"council-{p['id']}@users.noreply.github.com")
    open(os.path.join(wd, ".git", "council_base"), "w", encoding="utf-8").write(spec["base"])
    open(os.path.join(wd, "TASK.md"), "w", encoding="utf-8").write(f"# Task #{n}: {issue['title']}\n\n{issue['body'] or ''}\n")
    open(os.path.join(wd, ".git", "info", "exclude"), "a").write("\nTASK.md\n")
    prompt = ("Read AGENTS.md and TASK.md in this repo and carry out the task exactly. Follow every rule in AGENTS.md. "
              "Work only inside the current folder and use relative paths; never type an absolute path.")
    opencode = shutil.which(cfg["opencode_cmd"]) or cfg["opencode_cmd"]
    chain = F.build_chain(cfg["model_patterns"], F.available_models(opencode), cfg["explicit_chain"], cfg["per_pattern"])
    env = agent_env(cfg)
    nudge = {"on": False}

    def run(model, attempt):
        text = T.NUDGE if nudge["on"] else prompt
        cmd = [opencode, "run", "--model", model] + (["--continue"] if attempt or nudge["on"] else []) + [text]
        kw = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {"start_new_session": True}
        return proc_runner.run_agent(cmd, wd, env, cfg["max_task_minutes"] * 60, kw, kill_tree)

    t0 = time.time()
    res = F.run_with_failover(chain, run, COOLDOWNS, cfg["cooldown_minutes"] * 60, cfg["max_wait_minutes"] * 60)
    need_report = cfg.get("require_report", True)
    for _ in range(cfg.get("report_retries", 1) if need_report else 0):
        if T.has_report(sync.branch_files(wd)): break
        log(f"issue #{n}: no results/REPORT file yet, asking the agent to continue")
        nudge["on"] = True
        more = F.run_with_failover(chain, run, COOLDOWNS, cfg["cooldown_minutes"] * 60, cfg["max_wait_minutes"] * 60)
        res = {**more, "output": res["output"] + "\n--- continued ---\n" + more["output"], "used": res["used"] + more["used"]}
    if need_report and not T.has_report(sync.branch_files(wd)):
        raise RuntimeError(T.failure_message(res["output"]) + "\nLast output:\n" + S.clean(res["output"], [token])[-600:])
    mins = round((time.time() - t0) / 60, 1)
    today = dt.date.today().isoformat()
    jp = f"journal/{today}_{p['id']}_issue{n}.md"
    os.makedirs(os.path.join(wd, "journal"), exist_ok=True)
    tail = S.clean(res["output"], [token])[-1500:]
    open(os.path.join(wd, jp), "w", encoding="utf-8").write(
        f"# {today} {p['id']} - issue #{n}: {issue['title']}\n\n- worker: {p['id']} ({p['os']}, GPU: {', '.join(p['gpus']) or 'none'})\n"
        f"- base: {spec['base']} @ {git(cfg, token, wd, 'rev-parse', '--short', 'HEAD')}\n- models tried: {', '.join(res['used'])}\n"
        f"- finished with: {res['model']}\n- wall time: {mins} min\n- python: {sys.version.split()[0]}\n\n"
        f"## Agent output (tail)\n\n```\n{tail}\n```\n")
    git(cfg, token, wd, "add", "-A")
    staged = git(cfg, token, wd, "-c", "core.quotepath=off", "diff", "--cached", "--name-only", "-z")
    problems = S.audit(wd, [x for x in staged.split("\0") if x], [token])
    if problems: raise RuntimeError("commit blocked by safety audit: " + "; ".join(problems))
    early = EP.state(wd)
    dirty = bool(git(cfg, token, wd, "status", "--porcelain"))
    if not dirty and not early.get("pr"):
        return {"pr": None, "mins": mins, "used": res["used"], "sync": "none"}
    if dirty:
        git(cfg, token, wd, "commit", "-m", f"Task #{n}: {issue['title']} [{p['id']}, {res['model']}]")
    sres = sync.merge_main(wd, token)
    notes = [f"Main at PR time: {sync.describe(sres)}."]
    if sres["status"] in ("fast-forwarded", "merged"):
        notes.append("Main was merged into this branch after the agent finished; tests were not re-run after that merge.")
    if sres["status"] in ("conflict", "deferred"):
        notes.append("This branch could NOT be merged with main cleanly. Resolve before merging.")
    try:
        ovl = sync.overlaps(gh, sync.branch_files(wd), branch, spec["base"])
    except Exception:
        ovl = {}
    if ovl:
        notes.append("Other open PRs touch the same files: " + "; ".join(f"#{k} ({', '.join(v[:5])})" for k, v in ovl.items()) + ".")
    flag = "[CONFLICT WITH MAIN] " if sres["status"] in ("conflict", "deferred") else ""
    title = f"{flag}Task #{n}: {issue['title']}"
    if early.get("pr"):
        git(cfg, token, wd, "push", "origin", branch)
        body = (f"Refs #{n}. Worker `{p['id']}`, models: {', '.join(res['used'])}, {mins} min.\nJournal: `{jp}`. Not merged; needs review.\n\n"
                + "\n".join(notes))
        if not EP.finish(gh, early, title, body):
            gh.post(f"/issues/{early['pr']}/comments", {"body": "Task finished, but the PR could not be marked ready automatically. Press 'Ready for review'."})
        url = early["url"]
        EP.forget(wd)
        return {"pr": url, "mins": mins, "used": res["used"], "sync": sres["status"]}
    if git(cfg, token, wd, "ls-remote", "--heads", "origin", branch):
        newb = f"{branch}-r{int(time.time())}"
        git(cfg, token, wd, "branch", "-m", newb)
        branch = newb
        notes.append(f"Branch name was already taken on the remote, so this one is `{newb}`.")
    git(cfg, token, wd, "push", "origin", branch)
    pr = gh.post("/pulls", {"title": title, "head": branch, "base": spec["base"],
                            "body": f"Refs #{n}. Worker `{p['id']}`, models: {', '.join(res['used'])}, {mins} min.\nJournal: `{jp}`. Not merged; needs review.\n\n" + "\n".join(notes)})
    return {"pr": pr["html_url"], "mins": mins, "used": res["used"], "sync": sres["status"]}


def handle(cfg, gh, token, p, issue, roster):
    n = issue["number"]
    set_state(gh, n, "state:running"); roster.beat("busy", n)
    try:
        r = run_task(cfg, gh, token, p, issue)
        set_state(gh, n, "state:done")
        warn = " WARNING: conflicts with main, see PR." if r.get("sync") in ("conflict", "deferred") else ""
        gh.post(f"/issues/{n}/comments", {"body": f"Done by `{p['id']}` in {r['mins']} min. PR: {r['pr'] or 'no changes'}. Models: {', '.join(r['used'])}{warn}"})
    except F.Blocked as e:
        set_state(gh, n, "state:blocked"); gh.post(f"/issues/{n}/comments", {"body": f"Blocked on `{p['id']}`: {S.clean(str(e), [token])}. Post `RESET` to retry."})
        EP.report(gh, n, p["id"], f"Task blocked on `{p['id']}`; this draft PR will not be completed. Post `RESET` on issue #{n} to retry.")
    except Exception as e:
        set_state(gh, n, "state:failed"); gh.post(f"/issues/{n}/comments", {"body": f"Failed on `{p['id']}`: {S.clean(str(e), [token])[-1500:]}\nPost `RESET` to retry."})
        EP.report(gh, n, p["id"], f"Task failed on `{p['id']}`; this draft PR will not be completed. Post `RESET` on issue #{n} to retry.")
    roster.beat("idle")


def review_one(cfg, gh, token, p, roster):
    """Idle work: run the test suite on one open PR written by another worker and post PASS/FAIL. Uses no LLM tokens.
    A live comment on the PR is edited every minute (see progress.py) and becomes the PASS/FAIL result.
    Returns True if a review was posted."""
    for pr in gh.get("/pulls", state="open", sort="created", direction="desc", per_page=10):
        n, sha = pr["number"], pr["head"]["sha"]
        if (n, sha) in REVIEWED: continue
        files = [f["filename"] for f in gh.get(f"/pulls/{n}/files", per_page=100)]
        verdicts = V.parse_verdicts(gh.get(f"/issues/{n}/comments", per_page=100))
        if not V.needs_review(pr, files, p["id"], verdicts, cfg.get("review_max_age_days", 7)): continue
        REVIEWED.add((n, sha))
        wd = os.path.join(os.path.expanduser(cfg["work_dir"]), f"review-{n}-{p['id']}")
        fsutil.rmtree_force(wd)
        os.makedirs(os.path.dirname(wd), exist_ok=True)
        mins = cfg.get("review_timeout_minutes", 30)
        log(f"reviewing PR #{n} ({pr['title'][:60]}) at {sha[:7]}: running tests, up to {mins} min")
        roster.beat(f"reviewing PR #{n}")
        live = None
        try:
            live = gh.post(f"/issues/{n}/comments", {"body": f"**Test run started** by `{p['id']}` at {sha[:7]}. Progress is edited here every minute; this comment becomes the PASS/FAIL result."})["id"]
            progress._state[("review_cid", wd)] = live
        except Exception:
            live = None
        t0 = time.time()
        try:
            git(cfg, token, ".", "clone", f"https://github.com/{cfg['repo']}.git", wd)
            git(cfg, token, wd, "checkout", "--detach", sha)
            kw = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {"start_new_session": True}
            rc, out = proc_runner.run_agent([sys.executable, "-m", "unittest", "discover", "tests"], wd, agent_env(cfg),
                                            mins * 60, kw, kill_tree)
            body = V.verdict_body(p["id"], sha, rc, S.clean(out, [token]))
        except Exception as e:
            body = f"FAIL {p['id']} {sha[:7]} could not run the tests: {S.clean(str(e), [token])[-300:]}"
        finally:
            progress._state.pop(("review_cid", wd), None)
            fsutil.rmtree_force(wd)
        if live: gh.patch(f"/issues/comments/{live}", {"body": body})
        else: gh.post(f"/issues/{n}/comments", {"body": body})
        roster.beat("idle")
        log(f"reviewed PR #{n} in {round((time.time() - t0) / 60, 1)} min ->", body.splitlines()[0])
        return True
    return False


def check(cfg, token):
    gh = GH(cfg["repo"], token)
    me = gh.req("GET", "https://api.github.com/user")["login"]
    gh.get("")
    p = make_profile(cfg, me)
    oc = shutil.which(cfg["opencode_cmd"])
    models = F.available_models(oc or cfg["opencode_cmd"])
    chain = F.build_chain(cfg["model_patterns"], models, cfg["explicit_chain"], cfg["per_pattern"])
    print(json.dumps({"login": me, "worker": p, "opencode": oc, "models_found": len(models), "chain": chain, "task_authors": cfg.get("task_authors"), "review_prs": cfg.get("review_prs", True), "early_pr": cfg.get("early_pr", True), "require_report": cfg.get("require_report", True)}, indent=2))
    if not chain: print("WARNING: empty model chain - run `opencode auth login`, then edit model_patterns in agent/config.json")


def init_repo(cfg, token):
    gh = GH(cfg["repo"], token)
    for name, color in LABELS.items():
        try: gh.post("/labels", {"name": name, "color": color})
        except Exception: pass
    if not gh.get("/issues", labels="roster", state="open", per_page=1):
        gh.post("/issues", {"title": "Worker roster", "labels": ["roster"], "body": "One comment per worker, edited in place by each agent daemon. Do not edit."})
    print("labels and roster ready")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true"); ap.add_argument("--init-repo", action="store_true"); ap.add_argument("--once", action="store_true")
    a = ap.parse_args()
    cfg = load_config()
    token = os.environ.get(cfg["token_env"])
    if not token: sys.exit(f"set environment variable {cfg['token_env']} to your fine-grained GitHub token")
    if a.check: return check(cfg, token)
    if a.init_repo: return init_repo(cfg, token)
    gh = GH(cfg["repo"], token)
    p = make_profile(cfg, gh.req("GET", "https://api.github.com/user")["login"])
    roster = Roster(gh, p); roster.beat("idle")
    authors = cfg.get("task_authors") or []
    log("worker", p["id"], "online; polling every", cfg["poll_seconds"], "s; accepting tasks from:", ", ".join(authors) or "ANY trusted author")
    log("testing other workers' PRs when idle:", "yes" if cfg.get("review_prs", True) else "no", "| early draft PR for tasks:", "yes" if cfg.get("early_pr", True) else "no", "| report required:", "yes" if cfg.get("require_report", True) else "no")
    last, idle_logged = time.time(), False
    while True:
        try:
            if time.time() - last > cfg["heartbeat_minutes"] * 60: roster.beat("idle"); last = time.time()
            issues = gh.get("/issues", labels="agent-task", state="open", per_page=50)
            apply_resets(gh, issues, authors)
            issue = R.pick(p, issues, authors)
            if issue and try_claim(gh, p, issue):
                handle(cfg, gh, token, p, issue, roster); last = time.time(); idle_logged = False
            elif not issue and cfg.get("review_prs", True):
                if review_one(cfg, gh, token, p, roster): last = time.time(); idle_logged = False
                elif not idle_logged:
                    log("idle: no task to claim and no PR waiting for a test run; checking every", cfg["poll_seconds"], "s")
                    idle_logged = True
        except Exception as e:
            log("loop error:", S.clean(str(e), [token])[:200])
        if a.once: return
        time.sleep(cfg["poll_seconds"])


if __name__ == "__main__":
    main()
