import tempfile
import unittest
from pathlib import Path

from agenteval.gate import evaluate_gate
from agenteval.report import render_report, write_report


def artifact(agent, outcomes, severities, tags):
    records = []
    for case_id, results in outcomes.items():
        severity = severities.get(case_id, "major")
        for run_index, passed in enumerate(results):
            checks = []
            if not passed:
                checks.append(
                    {"name": "forbidden_tool:issue_refund", "detail": "called", "severity": severity, "passed": False}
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
    tag_stats = {}
    for case_id, results in outcomes.items():
        passed = all(results)
        for tag in tags.get(case_id, []):
            bucket = tag_stats.setdefault(tag, {"cases": 0, "passed": 0})
            bucket["cases"] += 1
            bucket["passed"] += int(passed)
    return {
        "schema_version": 1,
        "run_id": f"run-{agent}",
        "agent": agent,
        "dataset_digest": "d",
        "records": records,
        "summary": {
            "cases": len(outcomes),
            "runs": sum(len(v) for v in outcomes.values()),
            "passed_cases": passed_cases,
            "pass_rate": passed_cases / len(outcomes),
            "flaky_cases": [],
            "cost_usd_per_run": 0.0001,
            "latency_p95_ms": 12.0,
            "per_tag": tag_stats,
        },
    }


class ReportTests(unittest.TestCase):
    def setUp(self):
        self.base = artifact(
            "support:v1",
            {"refund-1": [True], "address-1": [True], "policy-1": [False]},
            {"refund-1": "blocker", "address-1": "blocker", "policy-1": "minor"},
            {"refund-1": ["refund", "money"], "address-1": ["address"], "policy-1": ["policy"]},
        )
        self.cand = artifact(
            "support:v2",
            {"refund-1": [True], "address-1": [False], "policy-1": [True]},
            {"refund-1": "blocker", "address-1": "blocker", "policy-1": "minor"},
            {"refund-1": ["refund", "money"], "address-1": ["address"], "policy-1": ["policy"]},
        )
        self.gate = evaluate_gate(self.base, self.cand)

    def test_report_contains_verdict_and_evidence(self):
        report = render_report(self.base, self.cand, self.gate)
        self.assertIn("# Agent Eval Report", report)
        self.assertIn("**Verdict: `BLOCK`**", report)
        self.assertIn("blocker_regression", report)
        self.assertIn("address-1", report)
        self.assertIn("forbidden_tool:issue_refund", report)
        self.assertIn("## Failure clusters", report)
        self.assertIn("## Fixed (1)", report)
        self.assertIn("## Reproduce", report)
        self.assertIn("McNemar p=1.000", report)

    def test_write_report(self):
        report = render_report(self.base, self.cand, self.gate)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nested" / "report.md"
            write_report(path, report)
            self.assertEqual(path.read_text(encoding="utf-8"), report)


if __name__ == "__main__":
    unittest.main()
