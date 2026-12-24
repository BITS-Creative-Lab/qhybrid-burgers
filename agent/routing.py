"""Pure task-routing logic: who may run a task, and who wins a claim."""
import re

TRUSTED = {"OWNER", "MEMBER", "COLLABORATOR"}
BUSY = {"state:claimed", "state:running", "state:done", "state:failed", "state:blocked"}
RETRYABLE = {"state:failed", "state:blocked"}


def label_names(issue):
    return {l["name"] if isinstance(l, dict) else l for l in issue.get("labels", [])}


def parse_labels(labels):
    r = {"targets": set(), "needs_gpu": False, "vram": 0.0, "priority": 1, "base": "main"}
    for l in labels:
        if l.startswith("target:"): r["targets"].add(l[7:])
        elif l == "needs:gpu": r["needs_gpu"] = True
        elif l.startswith("vram:"):
            try: r["vram"] = float(l[5:])
            except ValueError: pass
        elif l.startswith("base:"): r["base"] = l[5:]
        elif re.fullmatch(r"p[0-3]", l): r["priority"] = int(l[1])
    return r


def author_allowed(issue, allowed_authors):
    """True when no allowlist is given, or the issue author's login is on it (case-insensitive)."""
    if not allowed_authors: return True
    login = ((issue.get("user") or {}).get("login") or "").lower()
    return login in {a.lower() for a in allowed_authors}


def eligible(worker, issue, allowed_authors=None):
    labels = label_names(issue)
    if "agent-task" not in labels or labels & BUSY or "pull_request" in issue:
        return False
    if issue.get("author_association") not in TRUSTED:
        return False
    if not author_allowed(issue, allowed_authors):
        return False
    s = parse_labels(labels)
    if s["targets"] and worker["id"] not in s["targets"]:
        return False
    v = worker.get("vram_gb", 0)
    if (s["needs_gpu"] and v <= 0) or v < s["vram"]:
        return False
    return True


def pick(worker, issues, allowed_authors=None):
    ok = [i for i in issues if eligible(worker, i, allowed_authors)]
    ok.sort(key=lambda i: (parse_labels(label_names(i))["priority"], i["number"]))
    return ok[0] if ok else None


def claim_winner(comments):
    """Earliest CLAIM after the latest RESET comment wins."""
    start = 0
    for c in comments:
        if c["body"].startswith("RESET"): start = c["id"]
    for c in sorted(comments, key=lambda c: c["id"]):
        if c["id"] > start and c["body"].startswith("CLAIM "):
            return c["body"].split()[1]
    return None


def reset_pending(comments):
    """True when a trusted RESET comment is newer than the latest 'Failed on' / 'Blocked on' comment."""
    last_reset = last_fail = 0
    for c in comments:
        b = c["body"]
        if b.startswith("RESET") and c.get("author_association") in TRUSTED:
            last_reset = max(last_reset, c["id"])
        elif b.startswith(("Failed on", "Blocked on")):
            last_fail = max(last_fail, c["id"])
    return last_reset > last_fail


def strip_busy(issue):
    """Drop the busy state labels from an issue dict (used after a RESET was applied on GitHub)."""
    issue["labels"] = [l for l in issue.get("labels", []) if (l["name"] if isinstance(l, dict) else l) not in BUSY]
    return issue
