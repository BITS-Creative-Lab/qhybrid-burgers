"""Model chain, rate-limit detection, cooldowns and failover for `opencode run`."""
import fnmatch, re, subprocess, time

RATE = re.compile(r"\b429\b|rate[ -]?limit|too many requests|quota|overloaded|resource[ _]exhausted|"
                  r"insufficient[ _](quota|credits?)|free[- ]tier|usage limit", re.I)

UNAVAILABLE = re.compile(r"not found for account|model[ _-]?not[ _-]?found|ProviderModelNotFound|"
                         r"error:\s*not found|function cannot be invoked|\bdegraded\b|"
                         r"no longer available|model (is )?(unavailable|deprecated|retired)|"
                         r"temporarily unavailable|service unavailable|\b503\b", re.I)


class TaskError(Exception): pass
class Blocked(Exception): pass


def is_rate_limited(output):
    return bool(RATE.search((output or "")[-3000:]))


def is_model_unavailable(output):
    """The provider cannot serve this model right now (404 / degraded / retired). Try the next model."""
    return bool(UNAVAILABLE.search((output or "")[-3000:]))


def available_models(opencode):
    try:
        r = subprocess.run([opencode, "models"], capture_output=True, text=True, timeout=60)
        return [l.strip() for l in r.stdout.splitlines() if "/" in l and " " not in l.strip()]
    except Exception:
        return []


def build_chain(patterns, available, explicit=(), per_pattern=3):
    if explicit:
        return list(explicit)
    chain = []
    for pat in patterns:
        hits = [m for m in available if fnmatch.fnmatch(m, pat) and m not in chain]
        chain += hits[:per_pattern]
    return chain


def run_with_failover(chain, run, cooldowns, cool_s=900, max_wait_s=1800, now=time.time, sleep=time.sleep):
    """run(model, attempt) -> (exit_code, output). Returns dict; raises TaskError or Blocked."""
    if not chain:
        raise Blocked("no models available; run `opencode auth login` and check `opencode models`")
    used, attempt = [], 0
    while True:
        ready = [m for m in chain if cooldowns.get(m, 0) <= now()]
        if not ready:
            wait = min(cooldowns[m] for m in chain) - now()
            if wait > max_wait_s:
                raise Blocked(f"all models rate-limited or unavailable; next free in {int(wait)}s")
            sleep(max(wait, 1))
            continue
        m = ready[0]
        used.append(m)
        code, out = run(m, attempt)
        attempt += 1
        if code == 0:
            return {"model": m, "used": used, "output": out}
        if is_rate_limited(out) or is_model_unavailable(out):
            cooldowns[m] = now() + cool_s
            continue
        raise TaskError(f"{m} failed (exit {code}): {(out or '')[-1500:]}")
