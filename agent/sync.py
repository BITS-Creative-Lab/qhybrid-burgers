"""Keep a running task in step with main, and flag anything that could collide with another agent's work.

Stdlib only. merge_main() never raises; every outcome is a dict with a "status".
"""
import base64, os, subprocess, time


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


def base_branch(cwd):
    try:
        return open(os.path.join(cwd, ".git", "council_base"), encoding="utf-8").read().strip() or "main"
    except OSError:
        return "main"


def local_files(cwd):
    out = []
    for line in _run(cwd, None, "status", "--porcelain", "--untracked-files=all").stdout.splitlines():
        if len(line) > 3:
            out.append(line[3:].split(" -> ")[-1].strip('"'))
    return out


def branch_files(cwd):
    """Every file this task has changed so far: committed since main plus uncommitted."""
    ref = f"origin/{base_branch(cwd)}"
    done = _run(cwd, None, "diff", "--name-only", f"{ref}...HEAD").stdout.split()
    return sorted(set(done) | set(local_files(cwd)))


def merge_main(cwd, token):
    """Bring the latest main into the task checkout. Fast-forward when possible, else a merge commit.

    Uncommitted work is never touched: if it overlaps the incoming changes git refuses and the result is
    "deferred" (retried on the next tick). Real conflicts are aborted and reported as "conflict".
    """
    try:
        base = base_branch(cwd)
        ref = f"origin/{base}"
        f = _run(cwd, token, "fetch", "origin", base)
        if f.returncode:
            return {"status": "fetch-failed", "detail": f.stderr.strip()[-200:]}
        behind = int(_run(cwd, None, "rev-list", "--count", f"HEAD..{ref}").stdout.strip() or 0)
        if not behind:
            return {"status": "current"}
        info = {
            "behind": behind,
            "old": _run(cwd, None, "rev-parse", "--short", "HEAD").stdout.strip(),
            "new": _run(cwd, None, "rev-parse", "--short", ref).stdout.strip(),
            "changed": _run(cwd, None, "diff", "--name-only", f"HEAD...{ref}").stdout.split(),
            "titles": _run(cwd, None, "log", "--format=%s", "-n", "5", f"HEAD..{ref}").stdout.splitlines(),
        }
        mine = set(branch_files(cwd))
        info["also_edited"] = sorted(mine & set(info["changed"]))
        if _run(cwd, None, "merge", "--ff-only", ref).returncode == 0:
            return {**info, "status": "fast-forwarded"}
        m = _run(cwd, None, "merge", "--no-edit", ref)
        if m.returncode == 0:
            return {**info, "status": "merged"}
        conflicts = _run(cwd, None, "diff", "--name-only", "--diff-filter=U").stdout.split()
        _run(cwd, None, "merge", "--abort")
        if conflicts:
            return {**info, "status": "conflict", "files": conflicts}
        return {**info, "status": "deferred", "detail": (m.stderr or m.stdout).strip()[-200:]}
    except Exception as e:
        return {"status": "fetch-failed", "detail": str(e)[:200]}


def describe(res):
    s = res.get("status")
    if s == "current":
        return "up to date with main"
    if s == "fetch-failed":
        return "could not reach main: " + res.get("detail", "")
    head = f"{res.get('behind', '?')} new commit(s) on main ({res.get('old')}..{res.get('new')})"
    if s in ("fast-forwarded", "merged"):
        msg = f"pulled {head}"
    elif s == "deferred":
        msg = f"{head} not pulled yet, your uncommitted changes overlap; will retry"
    else:
        msg = f"{head} CONFLICT in: {', '.join(res.get('files', []))}"
    if res.get("also_edited"):
        msg += f"; main also changed files you edited: {', '.join(res['also_edited'][:8])}"
    if any(c.startswith("agent/") for c in res.get("changed", [])):
        msg += "; agent/ changed on main, restart this worker when idle"
    return msg


def write_notice(cwd, res):
    """Leave a note in TASK.md (never committed) so an agent that re-reads it sees main changed."""
    try:
        with open(os.path.join(cwd, "TASK.md"), "a", encoding="utf-8") as f:
            f.write(f"\n\n## UPDATE {time.strftime('%H:%M:%S UTC', time.gmtime())}: {describe(res)}\n"
                    + "".join(f"- main: {t}\n" for t in res.get("titles", []))
                    + ("Re-read any file listed above before you edit it again.\n" if res.get("changed") else ""))
    except OSError:
        pass


def overlaps(gh, files, own_branch, base, limit=30):
    """Open PRs against the same base that touch any of these files. {pr_number: [files]}"""
    mine, out = set(files), {}
    if not mine:
        return out
    for pr in gh.get("/pulls", state="open", per_page=limit):
        if pr["head"]["ref"] == own_branch or pr["base"]["ref"] != base:
            continue
        names = {x["filename"] for x in gh.get(f"/pulls/{pr['number']}/files", per_page=100)}
        hit = sorted(mine & names)
        if hit:
            out[pr["number"]] = hit
    return out
