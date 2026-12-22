"""Hourly watchdog (runs on a GitHub-hosted runner): flags offline workers and collaborators with no worker."""
import datetime as dt, json, os, re, sys
sys.path.insert(0, os.path.dirname(__file__))
from ghapi import GH

STALE_MIN = 45


def parse_hb(body):
    m = re.search(r"<!--worker:(\{.*?\})-->", body or "", re.S)
    return json.loads(m.group(1)) if m else None


def stale_workers(beats, now, minutes=STALE_MIN):
    out = []
    for b in beats:
        ts = dt.datetime.fromisoformat(b["ts"])
        if b.get("status") != "offline" and (now - ts).total_seconds() > minutes * 60:
            out.append(b["id"])
    return out


def pending_users(collaborators, beats):
    have = {b.get("login") for b in beats}
    return sorted(c for c in collaborators if c not in have)


def main():
    gh = GH(os.environ["GITHUB_REPOSITORY"], os.environ["GITHUB_TOKEN"])
    roster = gh.get("/issues", labels="roster", state="open", per_page=1)
    if not roster:
        print("no roster issue"); return
    n = roster[0]["number"]
    comments = gh.get(f"/issues/{n}/comments", per_page=100)
    beats = [b for b in (parse_hb(c["body"]) for c in comments) if b]
    now = dt.datetime.now(dt.timezone.utc)
    for wid in stale_workers(beats, now):
        title = f"Worker offline: {wid}"
        if not [i for i in gh.get("/issues", labels="worker-offline", state="open", per_page=50) if i["title"] == title]:
            gh.post("/issues", {"title": title, "labels": ["worker-offline"], "body": "No heartbeat for over 45 minutes."})
    try:
        collab = [c["login"] for c in gh.get("/collaborators", per_page=100)]
    except Exception as e:
        print("collaborator list unavailable:", e); return
    pend = pending_users(collab, beats)
    body = "<!--pending-->\n**Collaborators without a worker yet:** " + (", ".join(pend) or "none")
    mine = [c for c in comments if c["body"].startswith("<!--pending-->")]
    if mine: gh.patch(f"/issues/comments/{mine[0]['id']}", {"body": body})
    else: gh.post(f"/issues/{n}/comments", {"body": body})


if __name__ == "__main__":
    main()
