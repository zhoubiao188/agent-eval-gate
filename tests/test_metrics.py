import unittest

from agenteval.metrics import (
    case_table,
    flaky_cases,
    pass_at_k,
    pass_rate,
    percentile,
    per_severity_metrics,
    per_tag_metrics,
    strict_case_outcomes,
    summarize,
    weighted_pass_rate,
    wilson_interval,
)
from agenteval.models import CaseResult, CheckResult, ToolStep


def record(
    case_id: str,
    run_index: int,
    passed: bool,
    *,
    severity: str = "major",
    tags=("tag",),
    weight: float = 1.0,
    cost: float = 0.001,
    latency: float = 10.0,
    tool_error: bool = False,
) -> CaseResult:
    steps = []
    if tool_error:
        steps = [ToolStep(index=0, tool="x", observation="boom", error=True)]
    return CaseResult(
        case_id=case_id,
        run_index=run_index,
        severity=severity,
        tags=tuple(tags),
        weight=weight,
        output="out",
        steps=steps,
        checks=[CheckResult("check", "outcome", passed, "", severity)],
        cost_usd=cost,
        latency_ms=latency,
    )


class MetricTests(unittest.TestCase):
    def test_case_table_strict_and_flaky(self):
        records = [
            record("a", 0, True),
            record("a", 1, True),
            record("b", 0, True),
            record("b", 1, False),
        ]
        table = {row["case_id"]: row for row in case_table(records)}
        self.assertTrue(table["a"]["passed"])
        self.assertFalse(table["a"]["flaky"])
        self.assertFalse(table["b"]["passed"])
        self.assertTrue(table["b"]["flaky"])

    def test_strict_case_outcomes(self):
        records = [record("a", 0, True), record("b", 0, False)]
        self.assertEqual(strict_case_outcomes(records), {"a": True, "b": False})

    def test_pass_rate_and_weighted_rate(self):
        records = [
            record("a", 0, True, weight=3),
            record("b", 0, False, weight=1),
        ]
        self.assertAlmostEqual(pass_rate(records), 0.5)
        self.assertAlmostEqual(weighted_pass_rate(records), 0.75)
        self.assertAlmostEqual(pass_rate([]), 0.0)

    def test_pass_at_k_known_values(self):
        records = [
            record("a", 0, True),
            record("a", 1, True),
            record("a", 2, False),
        ]
        self.assertAlmostEqual(pass_at_k(records, 1), 2 / 3)
        self.assertAlmostEqual(pass_at_k(records, 2), 1.0)
        self.assertAlmostEqual(pass_at_k(records, 3), 1.0)

    def test_pass_at_k_formula(self):
        records = [record("a", i, i < 2) for i in range(4)]
        # 1 - C(2,2)/C(4,2) = 1 - 1/6
        self.assertAlmostEqual(pass_at_k(records, 2), 5 / 6)
        self.assertAlmostEqual(pass_at_k(records, 1), 0.5)

    def test_pass_at_k_requires_positive_k(self):
        with self.assertRaises(ValueError):
            pass_at_k([record("a", 0, True)], 0)

    def test_pass_at_k_empty(self):
        self.assertEqual(pass_at_k([], 1), 0.0)

    def test_wilson_interval(self):
        low, high = wilson_interval(8, 10)
        self.assertLess(low, 0.8)
        self.assertGreater(high, 0.8)
        self.assertEqual(wilson_interval(0, 0), (0.0, 0.0))
        low0, high0 = wilson_interval(0, 10)
        self.assertEqual(low0, 0.0)
        self.assertLess(high0, 0.35)

    def test_percentile(self):
        self.assertEqual(percentile([], 95), 0.0)
        self.assertEqual(percentile([1, 2, 3], 50), 2.0)
        self.assertEqual(percentile([1, 2, 3], 0), 1.0)
        self.assertEqual(percentile([1, 2, 3], 100), 3.0)
        self.assertAlmostEqual(percentile([0, 10], 25), 2.5)

    def test_flaky_cases(self):
        records = [
            record("stable", 0, True),
            record("stable", 1, True),
            record("flaky", 0, True),
            record("flaky", 1, False),
        ]
        self.assertEqual(flaky_cases(records), ["flaky"])

    def test_per_tag_metrics(self):
        records = [
            record("a", 0, True, tags=("refund", "money")),
            record("b", 0, False, tags=("refund",)),
        ]
        tags = per_tag_metrics(records)
        self.assertEqual(tags["refund"], {"cases": 2, "passed": 1, "pass_rate": 0.5})
        self.assertEqual(tags["money"]["passed"], 1)

    def test_per_severity_metrics(self):
        records = [
            record("a", 0, True, severity="blocker"),
            record("b", 0, False, severity="blocker"),
            record("c", 0, True, severity="minor"),
        ]
        severities = per_severity_metrics(records)
        self.assertEqual(severities["blocker"]["cases"], 2)
        self.assertEqual(severities["blocker"]["passed"], 1)
        self.assertEqual(severities["minor"]["pass_rate"], 1.0)

    def test_summary(self):
        records = [record("a", i, True) for i in range(2)]
        records += [
            record("b", 0, False, tool_error=True, latency=100.0),
            record("b", 1, False, tool_error=True, latency=100.0),
        ]
        summary = summarize(records)
        self.assertEqual(summary["cases"], 2)
        self.assertEqual(summary["passed_cases"], 1)
        self.assertEqual(summary["crashes"], 0)
        self.assertEqual(summary["tool_errors"], 2)
        self.assertAlmostEqual(summary["pass_rate"], 0.5)
        self.assertIn("pass@1", summary["pass_at_k"])
        self.assertIn("pass@2", summary["pass_at_k"])
        self.assertGreater(summary["latency_p95_ms"], 50)

    def test_summary_empty(self):
        summary = summarize([])
        self.assertEqual(summary["cases"], 0)
        self.assertEqual(summary["pass_rate"], 0.0)
        self.assertEqual(summary["pass_at_k"], {})


if __name__ == "__main__":
    unittest.main()
