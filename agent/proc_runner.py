"""Run the agent with its output in a temp file (not a pipe) and kill every process it started.

Why: on Windows, subprocess.communicate() on a PIPE blocks until ALL holders of the pipe close it. A helper
process (npx/node tool server) that outlives the agent kept the worker waiting. A file cannot block, and the
descendants recorded while the agent runs are killed when it exits or times out, even if the parent is gone.

Orphans: a helper whose parent exits before the next poll is no longer a descendant. Every run therefore gets a
unique AGENT_RUN_ID environment marker, and after the run any process still carrying it is killed.
"""
import os, subprocess, tempfile, time, uuid
import psutil

POLL_SECONDS = 0.5
MAX_OUTPUT_BYTES = 400_000


def _descendants(pid):
    try:
        return psutil.Process(pid).children(recursive=True)
    except Exception:
        return []


def _kill_all(procs):
    for p in procs:
        try:
            p.kill()
        except Exception:
            pass


def _sweep(marker):
    """Kill any process still carrying this run's marker, even if its parent already exited."""
    for p in psutil.process_iter():
        try:
            if p.pid != os.getpid() and p.environ().get("AGENT_RUN_ID") == marker:
                p.kill()
        except Exception:
            pass


def run_agent(cmd, cwd, env, timeout, popen_kw, kill_tree):
    """Return (returncode, output). returncode is 124 on timeout."""
    fd, path = tempfile.mkstemp(prefix="agent-out-", suffix=".log")
    seen, timed_out, rc = {}, False, None
    marker = uuid.uuid4().hex
    env = {**(env or os.environ), "AGENT_RUN_ID": marker}
    try:
        with os.fdopen(fd, "wb") as f:
            proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=f,
                                    stderr=subprocess.STDOUT, **popen_kw)
            deadline = time.time() + timeout
            try:
                while proc.poll() is None:
                    for c in _descendants(proc.pid):
                        seen[c.pid] = c
                    if time.time() > deadline:
                        timed_out = True
                        kill_tree(proc)
                        break
                    time.sleep(POLL_SECONDS)
            finally:
                for c in _descendants(proc.pid):
                    seen[c.pid] = c
                _kill_all(seen.values())
                if proc.poll() is None:
                    try: proc.kill()
                    except Exception: pass
                try: proc.wait(timeout=15)
                except Exception: pass
            rc = proc.returncode
            _sweep(marker)
        with open(path, "rb") as r:
            data = r.read()
        out = data[-MAX_OUTPUT_BYTES:].decode("utf-8", errors="replace")
    finally:
        try: os.remove(path)
        except OSError: pass
    if timed_out:
        return 124, "TIMEOUT " + out[-500:]
    return rc, out
