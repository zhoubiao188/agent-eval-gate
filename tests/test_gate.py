import unittest

from agenteval.gate import GateConfig, GateError, evaluate_gate, mcnemar_exact


def artifact(
    agent: str,
    outcomes: dict[str, list[bool]],
    *,
    severities: dict[str, str] | None = None,
    tags: dict[str, list[str]] | None = None,
    digest: str = "digest",
    cost: float = 0.001,
    latency: float = 10.0,
) -> dict:
    severities = severities or {}
    tags = tags or {}
    records = []
    for case_id, results in outcomes.items():
        severity = severities.get(case_id, "major")
        for run_index, passed in enumerate(results):
            checks = []
            if not passed:
                checks.append(
                    {"name": "output_contains:X", "detail": "not found", "severity": severity, "passed": False}
                )
            records.append(
                {
                    "case_id": case_id,
                    "run_index": run_index,
                    "passed": passed,
                    "severity": severity,
                    "tags": tags.get(case_id, []),
                    "checks": checks,
                }
            )
    passed_cases = sum(1 for v in outcomes.values() if all(v))
    flaky = [k for k, v in outcomes.items() if any(v) and not all(v)]
    return {
        "schema_version": 1,
        "run_id": f"run-{agent}",
        "agent": agent,
        "dataset_digest": digest,
        "records": records,
        "summary": {
            "cases": len(outcomes),
            "runs": sum(len(v) for v in outcomes.values()),
            "passed_cases": passed_cases,
            "pass_rate": passed_cases / len(outcomes),
            "flaky_cases": flaky,
            "cost_usd_per_run": cost,
            "latency_p95_ms": latency,
        },
    }


class GateTests(unittest.TestCase):
    def test_mcnemar_exact_known_values(self):
        self.assertEqual(mcnemar_exact(0, 0), 1.0)
        self.assertAlmostEqual(mcnemar_exact(10, 0), 0.001953125)
        self.assertAlmostEqual(mcnemar_exact(0, 10), 0.001953125)
        self.assertAlmostEqual(mcnemar_exact(5, 5), 1.0)
        self.assertAlmostEqual(mcnemar_exact(1, 0), 1.0)

    def test_unchanged_runs_pass(self):
        base = artifact("a", {"x": [True], "y": [True]})
        cand = artifact("b", {"x": [True], "y": [True]})
        result = evaluate_gate(base, cand)
        self.assertEqual(result["decision"], "PASS")
        self.assertEqual(result["reasons"], [])
        self.assertEqual(result["mcnemar"]["p_value"], 1.0)

    def test_blocker_regression_blocks(self):
        base = artifact("a", {"x": [True]}, severities={"x": "blocker"})
        cand = artifact("b", {"x": [False]}, severities={"x": "blocker"})
        result = evaluate_gate(base, cand)
        self.assertEqual(result["decision"], "BLOCK")
        codes = {r["code"] for r in result["reasons"]}
        self.assertIn("blocker_regression", codes)
        self.assertEqual(result["blocker_regressions"][0]["case_id"], "x")
        self.assertEqual(result["mcnemar"]["b"], 1)
        self.assertEqual(result["mcnemar"]["c"], 0)

    def test_allowed_regression_does_not_block(self):
        base = artifact("a", {"x": [True], "y": [True]})
        cand = artifact("b", {"x": [True], "y": [False]})
        result = evaluate_gate(
            base,
            cand,
            GateConfig(allow_regressions=("y",), min_pass_rate=0.0, max_pass_rate_drop=1.0),
        )
        self.assertEqual(result["decision"], "PASS")
        self.assertEqual(len(result["allowed_regressions"]), 1)
        self.assertEqual(result["regressions"], [])

    def test_min_pass_rate_blocks(self):
        base = artifact("a", {"x": [True], "y": [True]})
        cand = artifact("b", {"x": [True], "y": [False]})
        result = evaluate_gate(
            base,
            cand,
            GateConfig(min_pass_rate=0.75, max_pass_rate_drop=1.0, max_regressions=2),
        )
        self.assertEqual(result["decision"], "BLOCK")
        self.assertIn("min_pass_rate", {r["code"] for r in result["reasons"]})

    def test_drop_not_significant_is_warning(self):
        base = artifact("a", {f"c{i}": [True] for i in range(4)})
        cand = artifact("b", {f"c{i}": [i != 0] for i in range(4)})
        result = evaluate_gate(
            base,
            cand,
            GateConfig(
                min_pass_rate=0.0,
                max_pass_rate_drop=0.0,
                max_regressions=5,
                require_significance_for_drop=True,
            ),
        )
        self.assertEqual(result["decision"], "WARN")
        self.assertIn("pass_rate_drop_not_significant", {w["code"] for w in result["warnings"]})
        self.assertEqual(result["mcnemar"]["p_value"], 1.0)

    def test_significant_drop_blocks(self):
        cases = {f"c{i}": [True] for i in range(6)}
        base = artifact("a", cases)
        cand = artifact("b", {f"c{i}": [False] for i in range(6)})
        result = evaluate_gate(
            base,
            cand,
            GateConfig(
                min_pass_rate=0.0,
                max_pass_rate_drop=0.0,
                max_regressions=10,
                require_significance_for_drop=True,
            ),
        )
        self.assertEqual(result["decision"], "BLOCK")
        self.assertIn("pass_rate_drop", {r["code"] for r in result["reasons"]})
        self.assertTrue(result["mcnemar"]["significant"])
        self.assertLess(result["mcnemar"]["p_value"], 0.05)

    def test_regression_budget(self):
        base = artifact("a", {f"c{i}": [True] for i in range(5)})
        cand = artifact("b", {f"c{i}": [i >= 3] for i in range(5)})
        result = evaluate_gate(
            base,
            cand,
            GateConfig(min_pass_rate=0.0, max_pass_rate_drop=1.0, max_regressions=2),
        )
        self.assertEqual(result["decision"], "BLOCK")
        self.assertIn("regression_budget", {r["code"] for r in result["reasons"]})

    def test_new_flaky_blocks(self):
        base = artifact("a", {"x": [True, True], "y": [True, True]})
        cand = artifact("b", {"x": [True, True], "y": [True, False]})
        result = evaluate_gate(
            base,
            cand,
            GateConfig(
                min_pass_rate=0.0,
                max_pass_rate_drop=1.0,
                max_regressions=5,
                max_new_flaky=0,
            ),
        )
        self.assertEqual(result["decision"], "BLOCK")
        self.assertIn("new_flaky", {r["code"] for r in result["reasons"]})
        self.assertEqual(result["flaky"]["new"], ["y"])

    def test_cost_and_latency_budgets(self):
        base = artifact("a", {"x": [True]}, cost=0.001, latency=10.0)
        cand = artifact("b", {"x": [True]}, cost=0.002, latency=20.0)
        result = evaluate_gate(
            base,
            cand,
            GateConfig(max_cost_increase=0.10, max_p95_latency_increase=0.10),
        )
        self.assertEqual(result["decision"], "BLOCK")
        codes = {r["code"] for r in result["reasons"]}
        self.assertIn("cost_increase", codes)
        self.assertIn("latency_increase", codes)

    def test_dataset_mismatch_raises(self):
        base = artifact("a", {"x": [True]}, digest="one")
        cand = artifact("b", {"x": [True]}, digest="two")
        with self.assertRaisesRegex(GateError, "different datasets"):
            evaluate_gate(base, cand)
        result = evaluate_gate(base, cand, GateConfig(allow_dataset_mismatch=True))
        self.assertEqual(result["decision"], "PASS")

    def test_case_set_mismatch_blocks(self):
        base = artifact("a", {"x": [True], "y": [True]})
        cand = artifact("b", {"x": [True]})
        result = evaluate_gate(base, cand)
        self.assertEqual(result["decision"], "BLOCK")
        self.assertIn("case_set_mismatch", {r["code"] for r in result["reasons"]})

    def test_fixed_cases_are_counted(self):
        base = artifact("a", {"x": [False], "y": [True]})
        cand = artifact("b", {"x": [True], "y": [True]})
        result = evaluate_gate(base, cand)
        self.assertEqual(result["fixed"][0]["case_id"], "x")
        self.assertEqual(result["decision"], "PASS")
        self.assertEqual(result["mcnemar"]["c"], 1)


if __name__ == "__main__":
    unittest.main()
