"""Checks on a finished agent run (pure, no network).

A task only counts as done when the agent wrote its report (AGENTS.md rule 8). An agent that stops early,
for example after a rejected tool call, leaves no report; that must not be reported as success.
"""
import re

REPORT = re.compile(r"^results/REPORT_[^/]+\.md$")
REJECTED = ("auto-rejecting", "rejected permission", "permission requested")

NUDGE = ("You stopped before the task was finished: no results/REPORT_<task>_<worker>.md exists yet. "
         "Re-read TASK.md and AGENTS.md. Work only inside this folder and use relative paths; never type an absolute "
         "path and never leave this folder. If a tool call was rejected, do not repeat it with a different path: "
         "choose another way or skip that step. Then finish the task. If a step cannot be done, still write the "
         "report and state exactly which step failed and why.")


def has_report(changed_files):
    return any(REPORT.match(f.replace("\\", "/")) for f in changed_files)


def permission_trouble(output):
    out = (output or "").lower()
    return any(k in out for k in REJECTED)


def failure_message(output):
    msg = ("The agent finished without writing results/REPORT_<task>_<worker>.md (AGENTS.md rule 8), "
           "so the task is not marked done.")
    if permission_trouble(output):
        msg += " Tool calls were rejected by a permission check, usually because the agent used a path outside its work folder."
    return msg
