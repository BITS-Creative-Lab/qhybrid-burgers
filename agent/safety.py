"""Output cleaning and pre-commit audit for council workers. Stdlib only."""
import os, re

ANSI = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
SECRET = re.compile(r"gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|(?<![A-Za-z0-9])sk-[A-Za-z0-9_-]{20,}"
                    r"|AKIA[0-9A-Z]{16}|-----BEGIN [A-Z ]*PRIVATE KEY-----")
PROTECTED = ("agent/", ".github/")
MAX_BYTES = 5 * 1024 * 1024
SCAN_BYTES = 1024 * 1024


def clean(text, secrets=()):
    """Strip ANSI colour codes and redact known secrets and token-shaped strings."""
    t = ANSI.sub("", text or "")
    for s in secrets:
        if s and len(s) >= 8:
            t = t.replace(s, "[REDACTED]")
    return SECRET.sub("[REDACTED]", t)


def audit(root, paths, secrets=()):
    """Return a list of problems with the files an agent wants to commit (empty list = ok)."""
    problems = []
    for p in paths:
        norm = p.replace("\\", "/")
        if norm.startswith(PROTECTED):
            problems.append(f"{norm}: protected path")
            continue
        f = os.path.join(root, p)
        if not os.path.isfile(f):
            continue
        size = os.path.getsize(f)
        if size > MAX_BYTES:
            problems.append(f"{norm}: {size // 1024} KB exceeds size limit")
            continue
        with open(f, "rb") as fh:
            data = fh.read(SCAN_BYTES).decode("utf-8", "replace")
        if SECRET.search(data) or any(s and len(s) >= 8 and s in data for s in secrets):
            problems.append(f"{norm}: looks like a secret")
    return problems
