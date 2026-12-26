"""Open a draft PR early and keep its branch pushed, so other workers and the owner can see a task's files and progress.

Stdlib only. sync_pr() never raises; problems are stored in the state dict under "err" (retry next time) or "off"
(give up for this task). The wrapper's own commit-time safety audit still runs at the end; this module runs the
same audit before every early commit and pushes only to the task's own branch, never with force.
"""
import base64, subprocess, time

PUSH_EVERY = 300
READY = "mutation($id:ID!){markPullRequestReadyForReview(input:{pullRequestId:$id}){pullRequest{isDraft}}}"
_s = {}


def _run(cwd, token, *args, timeout=120):
    cmd = ["git"]
    if token:
        hdr = base64.b64encode(f"x-access-token:{token}".encode()).decode()
        cmd += ["-c", f"http.extraheader=AUTHORIZATION: basic {hdr}"]
    r = subprocess.run(cmd + list(args), cwd=cwd, capture_output=True, text=True, encoding="utf-8",
                       errors="replace", timeout=timeout)
    if token:
        r.stdout, r.stderr = r.stdout.replace(token, "***"), r.stderr.replace(token, "***")
    return r


def state(cwd):
    return _s.get(cwd, {})


def forget(cwd):
    _s.pop(cwd, None)


def sync_pr(cwd, token, gh, n, worker, title, base, audit, now=None):
    """Commit and push the task's work so far (at most every PUSH_EVERY seconds); open the draft PR the first time.

    While there is nothing to push yet, the throttle is not started, so the first changes are pushed on the next tick.
    """
    st = _s.setdefault(cwd, {})
    now = time.time() if now is None else now
    if st.get("off") or now - st.get("t", -1e9) < PUSH_EVERY:
        return st
    st["t"] = now
    try:
        worked = _sync(cwd, token, gh, n, worker, title, base, audit, st) is not False
    except Exception as e:
        st["err"] = str(e)[:150]
        worked = True
    if not worked:
        st.pop("t", None)
    return st


def _sync(cwd, token, gh, n, worker, title, base, audit, st):
    branch = f"task/{n}-{worker}"
    if _run(cwd, None, "status", "--porcelain", "--untracked-files=all").stdout.strip():
        _run(cwd, None, "add", "-A")
        names = [x for x in _run(cwd, None, "-c", "core.quotepath=off", "diff", "--cached", "--name-only", "-z").stdout.split("\0") if x]
        problems = audit(cwd, names) if names else []
        if problems:
            _run(cwd, None, "reset", "-q")
            st["err"] = "not pushed early, safety audit: " + "; ".join(problems)[:120]
            return
        if names:
            c = _run(cwd, None, "commit", "-m", f"WIP task #{n} [{worker}]")
            if c.returncode:
                st["err"] = "commit failed: " + (c.stderr or c.stdout).strip()[-100:]
                return
    ahead = int(_run(cwd, None, "rev-list", "--count", f"origin/{base}..HEAD").stdout.strip() or 0)
    if not ahead:
        return False
    if not st.get("pr") and _run(cwd, token, "ls-remote", "--heads", "origin", branch).stdout.strip():
        st["off"] = "branch name already exists on the remote"
        return
    p = _run(cwd, token, "push", "origin", branch)
    if p.returncode:
        st["err"] = "push failed: " + p.stderr.strip()[-100:]
        return
    st.pop("err", None)
    if not st.get("pr"):
        pr = gh.post("/pulls", {"title": f"Task #{n}: {title}", "head": branch, "base": base, "draft": True,
                                "body": f"Refs #{n}. Work in progress by `{worker}`. Draft until the task finishes; "
                                        "live progress is posted below and on the issue. Do not merge."})
        st.update(pr=pr["number"], node=pr.get("node_id"), url=pr["html_url"])


def finish(gh, st, title, body):
    """Update the early PR and mark it ready for review. Returns True if it is no longer a draft."""
    gh.patch(f"/pulls/{st['pr']}", {"title": title, "body": body})
    if not st.get("node"):
        return False
    try:
        r = gh.req("POST", "https://api.github.com/graphql", {"query": READY, "variables": {"id": st["node"]}})
        return not r.get("errors")
    except Exception:
        return False


def report(gh, n, worker, text):
    """Comment on this task's early PR (for example when the task fails). Returns the PR number or None."""
    for cwd, st in list(_s.items()):
        if cwd.replace("\\", "/").rstrip("/").endswith(f"/issue-{n}-{worker}") and st.get("pr"):
            try:
                gh.post(f"/issues/{st['pr']}/comments", {"body": text})
            except Exception:
                pass
            return st["pr"]
    return None
