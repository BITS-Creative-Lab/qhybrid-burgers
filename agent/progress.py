"""Live progress for a running task: one console line and GitHub comments, refreshed every tick.

Called from proc_runner while the agent runs. Never raises: a failure here must not affect the task.
The issue number and worker id come from the work folder name (issue-<n>-<worker>). The token is read from the
daemon's own environment (the agent process never sees it) and is scrubbed from everything that is posted.
Every tick it also pulls the latest main into the checkout (see sync.py) and checks for overlapping open PRs.
When that overlap set changes, a note is appended to TASK.md (never committed) so the agent can see it.
Once the task has changed files, earlypr.py pushes the branch and opens a draft PR; progress is then posted
on that PR as well as on the issue.
A folder named review-<pr>-<worker> is a test run on another worker's PR: its live comment on that PR is edited here.
"""
import json, os, re, subprocess, time

HERE = os.path.dirname(os.path.abspath(__file__))
ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
OVERLAP_EVERY = 300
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
    txt = ANSI.sub("", txt).replace("`" * 3, "'" * 3)
    if token:
        txt = txt.replace(token, "***")
    lines = [l for l in txt.splitlines() if l.strip()]
    return "\n".join(lines[-8:])[-700:]


def tick(cwd, logpath, elapsed):
    try:
        _tick(cwd, logpath, elapsed)
    except Exception as e:
        print(time.strftime("%H:%M:%S"), "[progress] skipped:", str(e)[:150], flush=True)


def _note_overlap(cwd, ov):
    """Append a note to TASK.md when the set of overlapping PRs changes. Never raises."""
    try:
        key = ("ov_note", cwd)
        sig = json.dumps({str(k): v for k, v in sorted(ov.items())})
        prev = _state.get(key, "{}")
        if sig == prev:
            return
        _state[key] = sig
        stamp = time.strftime("%H:%M:%S UTC", time.gmtime())
        if ov:
            text = (f"\n\n## UPDATE {stamp}: other open PRs touch files you have changed: "
                    + "; ".join(f"PR #{k}: {', '.join(v[:8])}" for k, v in sorted(ov.items()))
                    + ".\nDo not rewrite or reformat those files. Keep your edits to them small, and re-read them before you edit again.\n")
        else:
            text = f"\n\n## UPDATE {stamp}: no other open PR touches your files any more.\n"
        with open(os.path.join(cwd, "TASK.md"), "a", encoding="utf-8") as f:
            f.write(text)
    except Exception:
        pass


def _sync_and_overlap(cwd, token, cfg, n, worker):
    """Returns (sync text, overlap text). Never raises."""
    try:
        import sync
        res = sync.merge_main(cwd, token)
        ev = ("ev", cwd)
        if res["status"] not in ("current", "fetch-failed"):
            if res["status"] != "deferred" or _state.get(("last", cwd)) != sync.describe(res):
                sync.write_notice(cwd, res)
            _state[("last", cwd)] = sync.describe(res)
            _state[ev] = sync.describe(res) + " at " + time.strftime("%H:%M:%S UTC", time.gmtime())
        text = _state.get(ev, sync.describe(res))
        if res["status"] == "fetch-failed":
            text = sync.describe(res)
        if token and time.time() - _state.get(("ov_t", cwd), 0) > OVERLAP_EVERY:
            from ghapi import GH
            _state[("ov", cwd)] = sync.overlaps(GH(cfg["repo"], token), sync.branch_files(cwd),
                                                f"task/{n}-{worker}", sync.base_branch(cwd))
            _state[("ov_t", cwd)] = time.time()
            _note_overlap(cwd, _state[("ov", cwd)])
        ov = _state.get(("ov", cwd), {})
        otext = "; ".join(f"PR #{k}: {', '.join(v[:5])}" for k, v in ov.items())
        return text, otext
    except Exception as e:
        return "sync check skipped: " + str(e)[:100], ""


def _early(cwd, token, cfg, n, worker):
    """Push the branch and open or refresh the draft PR (throttled inside earlypr). Never raises."""
    if not token or not cfg.get("early_pr", True):
        return {}
    try:
        import earlypr, safety, sync
        from ghapi import GH
        first = open(os.path.join(cwd, "TASK.md"), encoding="utf-8").readline()
        title = re.sub(r"^#\s*Task\s*#\d+:\s*", "", first).strip() or f"issue {n}"
        audit = lambda wd, names: safety.audit(wd, names, [token])
        return dict(earlypr.sync_pr(cwd, token, GH(cfg["repo"], token), n, worker, title, sync.base_branch(cwd), audit))
    except Exception as e:
        return {"err": str(e)[:100]}


def _tick_review(n, worker, wd, logpath, elapsed):
    cfg = _cfg()
    token = os.environ.get(cfg["token_env"])
    tail = _tail(logpath, token)
    mins = round(elapsed / 60, 1)
    last = tail.splitlines()[-1][:110] if tail else "(no output yet)"
    print(time.strftime("%H:%M:%S"), f"[review] PR #{n} {worker}: running tests, {mins} min | {last}", flush=True)
    cid = _state.get(("review_cid", wd))
    if token and cid:
        from ghapi import GH
        GH(cfg["repo"], token).patch(f"/issues/comments/{cid}", {"body":
            f"**Test run in progress** by `{worker}`: {mins} min. Updated {time.strftime('%H:%M:%S UTC', time.gmtime())}.\n\n"
            "This comment turns into the PASS/FAIL result when the run ends.\n\nLast output:\n"
            + "`" * 3 + "\n" + (tail or "(none)") + "\n" + "`" * 3})


def _tick(cwd, logpath, elapsed):
    base = os.path.basename(os.path.normpath(cwd))
    r = re.match(r"review-(\d+)-(.+)$", base)
    if r:
        return _tick_review(int(r.group(1)), r.group(2), cwd, logpath, elapsed)
    m = re.match(r"issue-(\d+)-(.+)$", base)
    if not m:
        return
    n, worker = int(m.group(1)), m.group(2)
    cfg = _cfg()
    token = os.environ.get(cfg["token_env"])
    sync_text, overlap_text = _sync_and_overlap(cwd, token, cfg, n, worker)
    ep = _early(cwd, token, cfg, n, worker)
    try:
        import sync
        files = sync.branch_files(cwd)
    except Exception:
        files = []
    if ep.get("pr"):
        early_text = f"draft PR #{ep['pr']}"
    elif ep.get("off"):
        early_text = "no early PR: " + ep["off"]
    elif ep.get("err"):
        early_text = "early PR retry pending: " + ep["err"]
    else:
        early_text = "no early PR yet (no changes pushed)"
    tail = _tail(logpath, token)
    mins = round(elapsed / 60, 1)
    last = tail.splitlines()[-1][:110] if tail else "(no output yet)"
    print(time.strftime("%H:%M:%S"), f"[progress] issue #{n} {worker}: {mins}/{cfg['max_task_minutes']} min, "
          f"{len(files)} changed file(s) | main: {sync_text} | {early_text} | {last}", flush=True)
    if overlap_text:
        print(time.strftime("%H:%M:%S"), "[progress] WARNING overlaps open PR(s):", overlap_text, flush=True)
    if not token:
        return
    from ghapi import GH
    gh = GH(cfg["repo"], token)
    body = (f"**Live progress** from `{worker}`: {mins} of {cfg['max_task_minutes']} min, "
            f"{len(files)} changed file(s). Updated {time.strftime('%H:%M:%S UTC', time.gmtime())}.\n\n"
            f"Main: {sync_text}.\n"
            + (f"Draft PR: #{ep['pr']}.\n" if ep.get("pr") else f"Early PR: {early_text}.\n")
            + (f"Overlap warning, other open PRs touch the same files: {overlap_text}.\n" if overlap_text else "")
            + "\n"
            + ("Files:\n" + "\n".join(f"- `{l}`" for l in files[:15]) + "\n\n" if files else "No files changed yet.\n\n")
            + "Last output:\n" + "`" * 3 + "\n" + (tail or "(none)") + "\n" + "`" * 3)
    targets = [((n, cwd), f"/issues/{n}/comments")]
    if ep.get("pr"):
        targets.append((("pr", n, cwd), f"/issues/{ep['pr']}/comments"))
    for key, path in targets:
        cid, prev = _state.get(key, (None, 0))
        if cid and elapsed >= prev:
            gh.patch(f"/issues/comments/{cid}", {"body": body})
        else:
            cid = gh.post(path, {"body": body})["id"]
        _state[key] = (cid, elapsed)
