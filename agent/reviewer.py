"""Cross-worker review helpers (pure, no network).

An idle worker runs the test suite on open PRs written by OTHER workers and posts one verdict comment:
    PASS <worker> <sha7> tests: ran N, passed N, skipped N, failed N
    FAIL <worker> <sha7> ...
Verdicts only count when posted by a trusted account (owner/member/collaborator). They are advice for the
human reviewer; nothing here merges anything.
"""
import datetime as dt, re

TRUSTED = {"OWNER", "MEMBER", "COLLABORATOR"}
PROTECTED = ("agent/", ".github/")
VERDICT = re.compile(r"^(PASS|FAIL) (\S+) ([0-9a-f]{7,40})(?:\s|$)")


def parse_verdicts(comments):
    out = []
    for c in comments:
        if c.get("author_association") not in TRUSTED:
            continue
        m = VERDICT.match(c.get("body") or "")
        if m:
            out.append({"verdict": m.group(1), "worker": m.group(2), "sha": m.group(3), "id": c.get("id", 0)})
    return out


def own_branch(ref, worker_id):
    """True for task/<n>-<worker> and its retry names task/<n>-<worker>-r<time>."""
    return re.fullmatch(r"task/\d+-" + re.escape(worker_id) + r"(-r\d+)?", ref) is not None


def recent(pr, days, now=None):
    now = now or dt.datetime.now(dt.timezone.utc)
    try:
        t = dt.datetime.fromisoformat(pr["created_at"].replace("Z", "+00:00"))
    except Exception:
        return False
    return now - t <= dt.timedelta(days=days)


def same_commit(a, b):
    return bool(a) and bool(b) and (a.startswith(b) or b.startswith(a))


def already_reviewed(verdicts, worker_id, sha):
    return any(v["worker"] == worker_id and same_commit(sha, v["sha"]) for v in verdicts)


def needs_review(pr, files, worker_id, verdicts, max_age_days=7, now=None):
    head, base = pr.get("head") or {}, pr.get("base") or {}
    ref, sha = head.get("ref", ""), head.get("sha", "")
    if pr.get("state") != "open" or pr.get("draft") or not sha:
        return False
    if pr.get("author_association") not in TRUSTED:
        return False
    if not ref.startswith("task/") or own_branch(ref, worker_id):
        return False
    if (head.get("repo") or {}).get("full_name") != (base.get("repo") or {}).get("full_name"):
        return False
    if any(f.startswith(PROTECTED) for f in files):
        return False
    if not recent(pr, max_age_days, now):
        return False
    return not already_reviewed(verdicts, worker_id, sha)


def tally(verdicts, sha):
    """Latest verdict per worker for this commit: {worker: 'PASS' | 'FAIL'}."""
    latest = {}
    for v in sorted(verdicts, key=lambda v: v["id"]):
        if same_commit(sha, v["sha"]):
            latest[v["worker"]] = v["verdict"]
    return latest


def parse_test_output(rc, out):
    out = out or ""

    def num(pat):
        m = re.search(pat, out)
        return int(m.group(1)) if m else 0

    ran = num(r"Ran (\d+) tests?")
    skipped = num(r"skipped=(\d+)")
    failed = num(r"failures=(\d+)") + num(r"errors=(\d+)")
    return {"ok": rc == 0 and ran > 0, "ran": ran, "skipped": skipped, "failed": failed}


def verdict_body(worker_id, sha, rc, out):
    r = parse_test_output(rc, out)
    passed = max(r["ran"] - r["failed"] - r["skipped"], 0)
    line = (f"{'PASS' if r['ok'] else 'FAIL'} {worker_id} {sha[:7]} tests: ran {r['ran']}, passed {passed}, "
            f"skipped {r['skipped']}, failed {r['failed']}")
    if not r["ok"]:
        tail = "\n".join((out or "").strip().splitlines()[-12:])[-1200:].replace("`" * 3, "'" * 3)
        line += f"\nexit code {rc}\n" + "`" * 3 + f"\n{tail}\n" + "`" * 3
    return line + "\n\nAutomated cross-worker test run (`python -m unittest discover tests`). Not a code review; a human merges."
