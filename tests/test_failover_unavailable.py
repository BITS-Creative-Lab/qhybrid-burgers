import os, sys, unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "agent"))
import failover as F

NEMOTRON_404 = ("> build - nvidia/nemotron-3-ultra-550b-a55b\n\nError: [Nvidia] Function 'abc': "
                "Not found for account 'xyz'\n")
ERROR_NOT_FOUND = '> build\nError: Not Found:\n{"status":404,"title":"Not Found"}'
GLM_RATE = "Error: [Decart] z-ai/glm-5.3:free is temporarily rate-limited upstream."


class Unavailable(unittest.TestCase):
    def test_detects_dead_model_errors(self):
        self.assertTrue(F.is_model_unavailable(NEMOTRON_404))
        self.assertTrue(F.is_model_unavailable(ERROR_NOT_FOUND))
        self.assertTrue(F.is_model_unavailable("HTTP 400 DEGRADED function cannot be invoked"))

    def test_ordinary_failure_is_not_unavailable(self):
        self.assertFalse(F.is_model_unavailable("Traceback: KeyError 'x'\nTask failed: tests did not pass"))
        self.assertFalse(F.is_model_unavailable(""))
        self.assertFalse(F.is_model_unavailable(None))

    def test_rate_limit_still_detected(self):
        self.assertTrue(F.is_rate_limited(GLM_RATE))

    def test_dead_model_fails_over_to_next(self):
        calls = []

        def run(m, attempt):
            calls.append(m)
            return (1, NEMOTRON_404) if m == "a" else (0, "ok")

        res = F.run_with_failover(["a", "b"], run, {}, now=lambda: 0, sleep=lambda s: None)
        self.assertEqual(calls, ["a", "b"])
        self.assertEqual(res["model"], "b")
        self.assertEqual(res["used"], ["a", "b"])

    def test_dead_then_rate_limited_then_ok(self):
        outs = {"a": (1, NEMOTRON_404), "b": (1, GLM_RATE), "c": (0, "ok")}
        res = F.run_with_failover(["a", "b", "c"], lambda m, i: outs[m], {}, now=lambda: 0, sleep=lambda s: None)
        self.assertEqual(res["model"], "c")

    def test_real_failure_still_ends_task(self):
        with self.assertRaises(F.TaskError):
            F.run_with_failover(["a", "b"], lambda m, i: (1, "SyntaxError in generated file"), {},
                                now=lambda: 0, sleep=lambda s: None)

    def test_all_dead_is_blocked_not_failed(self):
        with self.assertRaises(F.Blocked):
            F.run_with_failover(["a", "b"], lambda m, i: (1, NEMOTRON_404), {},
                                cool_s=99999, max_wait_s=10, now=lambda: 0, sleep=lambda s: None)


if __name__ == "__main__":
    unittest.main()
