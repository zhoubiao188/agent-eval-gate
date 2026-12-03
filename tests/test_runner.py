import tempfile
import time
import unittest
from pathlib import Path

from agenteval.adapter import CallableAdapter, InfrastructureError
from agenteval.models import AgentRun, EvalCase, Expected
from agenteval.runner import Runner, load_artifact, save_artifact


def make_case(case_id: str, timeout_s: float = 1.0) -> EvalCase:
    return EvalCase(
        id=case_id,
        input="hello",
        expected=Expected(output_contains=("ok",)),
        timeout_s=timeout_s,
    )


def ok_agent(case: EvalCase) -> AgentRun:
    return AgentRun(output="ok", tokens_in=10, tokens_out=2, cost_usd=0.0001)


class RunnerTests(unittest.TestCase):
    def test_repeat_and_artifact_shape(self):
        runner = Runner(CallableAdapter("fake", ok_agent), repeat=3, max_workers=2)
        artifact = runner.run([make_case("a"), make_case("b")])
        self.assertEqual(artifact["schema_version"], 1)
        self.assertEqual(artifact["agent"], "fake")
        self.assertEqual(len(artifact["records"]), 6)
        self.assertEqual(artifact["summary"]["cases"], 2)
        self.assertEqual(artifact["summary"]["pass_rate"], 1.0)
        self.assertEqual(artifact["summary"]["pass_at_k"]["pass@3"], 1.0)
        self.assertTrue(all(r["latency_ms"] >= 0 for r in artifact["records"]))

    def test_records_are_in_stable_order(self):
        runner = Runner(CallableAdapter("fake", ok_agent), repeat=2, max_workers=4)
        artifact = runner.run([make_case(c) for c in ("a", "b", "c")])
        order = [(r["case_id"], r["run_index"]) for r in artifact["records"]]
        self.assertEqual(
            order,
            [("a", 0), ("a", 1), ("b", 0), ("b", 1), ("c", 0), ("c", 1)],
        )

    def test_timeout_is_recorded_and_does_not_stop_suite(self):
        def slow(case: EvalCase) -> AgentRun:
            if case.id == "slow":
                time.sleep(0.3)
            return ok_agent(case)

        runner = Runner(CallableAdapter("fake", slow), repeat=1, max_workers=2)
        start = time.perf_counter()
        artifact = runner.run([make_case("slow", timeout_s=0.05), make_case("fast")])
        elapsed = time.perf_counter() - start
        records = {r["case_id"]: r for r in artifact["records"]}
        self.assertEqual(records["fast"]["passed"], True)
        self.assertEqual(records["slow"]["passed"], False)
        self.assertIn("timeout", records["slow"]["error"])
        self.assertLess(elapsed, 1.0)

    def test_agent_exception_is_recorded(self):
        def boom(case: EvalCase) -> AgentRun:
            raise ValueError("kaboom")

        artifact = Runner(CallableAdapter("fake", boom)).run([make_case("a")])
        record = artifact["records"][0]
        self.assertFalse(record["passed"])
        self.assertIn("ValueError: kaboom", record["error"])
        self.assertEqual(record["checks"][0]["name"], "agent_error")

    def test_infrastructure_error_is_retried(self):
        calls = {"n": 0}

        def flaky(case: EvalCase) -> AgentRun:
            calls["n"] += 1
            if calls["n"] < 3:
                raise InfrastructureError("rate limited")
            return ok_agent(case)

        artifact = Runner(
            CallableAdapter("fake", flaky), retries=2, retry_backoff_s=0
        ).run([make_case("a")])
        record = artifact["records"][0]
        self.assertTrue(record["passed"])
        self.assertEqual(record["attempts"], 3)

    def test_infrastructure_error_exhausted(self):
        def always(case: EvalCase) -> AgentRun:
            raise InfrastructureError("still down")

        artifact = Runner(
            CallableAdapter("fake", always), retries=1, retry_backoff_s=0
        ).run([make_case("a")])
        record = artifact["records"][0]
        self.assertFalse(record["passed"])
        self.assertIn("InfrastructureError", record["error"])
        self.assertEqual(record["attempts"], 1)

    def test_agent_reported_error(self):
        def errored(case: EvalCase) -> AgentRun:
            return AgentRun(output="", error="model returned empty")

        artifact = Runner(CallableAdapter("fake", errored)).run([make_case("a")])
        record = artifact["records"][0]
        self.assertFalse(record["passed"])
        self.assertEqual(record["checks"][0]["name"], "agent_error")

    def test_artifact_roundtrip(self):
        artifact = Runner(CallableAdapter("fake", ok_agent)).run([make_case("a")])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nested" / "run.json"
            save_artifact(path, artifact)
            loaded = load_artifact(path)
        self.assertEqual(loaded["run_id"], artifact["run_id"])
        self.assertEqual(loaded["summary"]["pass_rate"], 1.0)

    def test_artifact_schema_mismatch(self):
        artifact = Runner(CallableAdapter("fake", ok_agent)).run([make_case("a")])
        artifact["schema_version"] = 99
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "run.json"
            save_artifact(path, artifact)
            with self.assertRaisesRegex(ValueError, "unsupported artifact schema"):
                load_artifact(path)

    def test_invalid_constructor_args(self):
        with self.assertRaises(ValueError):
            Runner(CallableAdapter("fake", ok_agent), repeat=0)
        with self.assertRaises(ValueError):
            Runner(CallableAdapter("fake", ok_agent), max_workers=0)
        with self.assertRaises(ValueError):
            Runner(CallableAdapter("fake", ok_agent), retries=-1)


if __name__ == "__main__":
    unittest.main()
