"""Unit tests for the council agent logic (no network, no opencode needed)."""
import datetime as dt, os, sys, unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "agent"))
import routing as R
import failover as F
import watchdog as W


def issue(n, labels, assoc="OWNER", **kw):
    return {"number": n, "labels": [{"name": l} for l in labels], "author_association": assoc, **kw}


W4060 = {"id": "prady-4060", "vram_gb": 8.0}
CPU = {"id": "cpu-box", "vram_gb": 0}


class Routing(unittest.TestCase):
    def test_basic_and_state(self):
        self.assertTrue(R.eligible(W4060, issue(1, ["agent-task"])))
        self.assertFalse(R.eligible(W4060, issue(1, ["agent-task", "state:running"])))
        self.assertFalse(R.eligible(W4060, issue(1, ["bug"])))

    def test_untrusted_author_and_pr_rejected(self):
        self.assertFalse(R.eligible(W4060, issue(1, ["agent-task"], assoc="NONE")))
        self.assertFalse(R.eligible(W4060, issue(1, ["agent-task"], pull_request={})))

    def test_gpu_vram_target(self):
        self.assertFalse(R.eligible(CPU, issue(1, ["agent-task", "needs:gpu"])))
        self.assertFalse(R.eligible(W4060, issue(1, ["agent-task", "vram:16"])))
        self.assertTrue(R.eligible(W4060, issue(1, ["agent-task", "vram:8"])))
        self.assertFalse(R.eligible(W4060, issue(1, ["agent-task", "target:other"])))
        self.assertTrue(R.eligible(W4060, issue(1, ["agent-task", "target:prady-4060"])))

    def test_pick_priority_then_number(self):
        a, b, c = issue(5, ["agent-task", "p2"]), issue(7, ["agent-task", "p0"]), issue(6, ["agent-task", "p0"])
        self.assertEqual(R.pick(W4060, [a, b, c])["number"], 6)
        self.assertIsNone(R.pick(CPU, [issue(1, ["agent-task", "needs:gpu"])]))

    def test_base_label(self):
        self.assertEqual(R.parse_labels({"base:exp-scaffold-1"})["base"], "exp-scaffold-1")
        self.assertEqual(R.parse_labels(set())["base"], "main")


class Claims(unittest.TestCase):
    def test_earliest_wins(self):
        cs = [{"id": 5, "body": "CLAIM b x"}, {"id": 3, "body": "CLAIM a y"}, {"id": 4, "body": "hello"}]
        self.assertEqual(R.claim_winner(cs), "a")

    def test_reset_clears_old_claims(self):
        cs = [{"id": 1, "body": "CLAIM a x"}, {"id": 2, "body": "RESET"}, {"id": 3, "body": "CLAIM b y"}]
        self.assertEqual(R.claim_winner(cs), "b")
        self.assertIsNone(R.claim_winner([{"id": 1, "body": "CLAIM a x"}, {"id": 2, "body": "RESET"}]))


class Failover(unittest.TestCase):
    def test_rate_limit_detection(self):
        self.assertTrue(F.is_rate_limited("Error: 429 Too Many Requests"))
        self.assertTrue(F.is_rate_limited("You exceeded your current quota"))
        self.assertFalse(F.is_rate_limited("AssertionError: expected 3 got 4"))

    def test_chain_patterns(self):
        av = ["opencode/a-free", "nvidia/x", "nvidia/y", "openrouter/m:free", "other/z"]
        self.assertEqual(F.build_chain(["opencode/*free*", "nvidia/*", "openrouter/*:free"], av),
                         ["opencode/a-free", "nvidia/x", "nvidia/y", "openrouter/m:free"])
        self.assertEqual(F.build_chain(["nvidia/*"], av, per_pattern=1), ["nvidia/x"])
        self.assertEqual(F.build_chain(["x"], av, explicit=["q/r"]), ["q/r"])

    def test_switches_model_on_rate_limit_and_continues_session(self):
        calls, cool = [], {}
        def run(m, attempt):
            calls.append((m, attempt))
            return (1, "HTTP 429 rate limit") if m == "a" else (0, "done")
        r = F.run_with_failover(["a", "b"], run, cool, now=lambda: 100.0, sleep=lambda s: None)
        self.assertEqual(r["model"], "b")
        self.assertEqual(calls, [("a", 0), ("b", 1)])
        self.assertGreater(cool["a"], 100.0)

    def test_cooldown_remembered_across_tasks(self):
        cool = {"a": 1000.0}
        r = F.run_with_failover(["a", "b"], lambda m, k: (0, "ok"), cool, now=lambda: 100.0, sleep=lambda s: None)
        self.assertEqual(r["model"], "b")

    def test_blocked_when_all_limited_too_long(self):
        with self.assertRaises(F.Blocked):
            F.run_with_failover(["a"], lambda m, k: (1, "429"), {}, cool_s=99999, max_wait_s=60, now=lambda: 0.0, sleep=lambda s: None)

    def test_waits_for_short_cooldown(self):
        t = [0.0]
        def sleep(s): t[0] += s
        state = {"n": 0}
        def run(m, k):
            state["n"] += 1
            return (1, "rate limit") if state["n"] == 1 else (0, "ok")
        r = F.run_with_failover(["a"], run, {}, cool_s=30, max_wait_s=60, now=lambda: t[0], sleep=sleep)
        self.assertEqual(r["model"], "a")
        self.assertGreaterEqual(t[0], 30)

    def test_real_failure_is_not_retried(self):
        with self.assertRaises(F.TaskError):
            F.run_with_failover(["a", "b"], lambda m, k: (1, "tests failed"), {}, now=lambda: 0.0, sleep=lambda s: None)

    def test_empty_chain_blocks(self):
        with self.assertRaises(F.Blocked):
            F.run_with_failover([], lambda m, k: (0, ""), {})


class Watchdog(unittest.TestCase):
    def test_parse_and_stale(self):
        now = dt.datetime(2026, 12, 22, 12, 0, tzinfo=dt.timezone.utc)
        old = (now - dt.timedelta(minutes=90)).isoformat()
        new = (now - dt.timedelta(minutes=5)).isoformat()
        b1 = W.parse_hb('<!--worker:{"id": "a", "ts": "%s", "status": "idle"}-->\nx' % old)
        b2 = W.parse_hb('<!--worker:{"id": "b", "ts": "%s", "status": "busy"}-->' % new)
        self.assertEqual(W.stale_workers([b1, b2], now), ["a"])
        self.assertIsNone(W.parse_hb("no marker"))

    def test_pending_users(self):
        self.assertEqual(W.pending_users(["x", "y", "z"], [{"login": "y"}]), ["x", "z"])


if __name__ == "__main__":
    unittest.main()
