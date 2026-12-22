"""Minimal GitHub REST client (stdlib only)."""
import json, urllib.error, urllib.parse, urllib.request


class GH:
    def __init__(self, repo, token):
        self.repo, self.token = repo, token

    def req(self, method, path, body=None, **params):
        url = path if path.startswith("http") else f"https://api.github.com/repos/{self.repo}{path}"
        if params:
            url += ("&" if "?" in url else "?") + urllib.parse.urlencode(params)
        data = json.dumps(body).encode() if body is not None else None
        r = urllib.request.Request(url, data=data, method=method, headers={
            "Authorization": f"Bearer {self.token}", "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28", "User-Agent": "council-agent"})
        try:
            with urllib.request.urlopen(r, timeout=30) as f:
                t = f.read().decode()
                return json.loads(t) if t else {}
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"{method} {path} -> HTTP {e.code}: {e.read().decode()[:300]}")

    def get(self, path, **p): return self.req("GET", path, **p)
    def post(self, path, body): return self.req("POST", path, body)
    def patch(self, path, body): return self.req("PATCH", path, body)
