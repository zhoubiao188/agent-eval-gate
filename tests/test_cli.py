import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from agenteval.cli import main

DATASET = Path(__file__).resolve().parents[1] / "datasets" / "support.jsonl"


class CliTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def run_cli(self, argv):
        out = io.StringIO()
        with redirect_stdout(out):
            code = main(argv)
        return code, out.getvalue()

    def test_validate(self):
        code, output = self.run_cli(["validate", "--dataset", str(DATASET)])
        self.assertEqual(code, 0)
        payload = json.loads(output)
        self.assertEqual(payload["cases"], 24)
        self.assertEqual(payload["severities"]["blocker"], 11)

    def test_run_writes_artifact(self):
        out = self.dir / "run.json"
        code, output = self.run_cli(
            [
                "run",
                "--agent",
                "support:v1",
                "--dataset",
                str(DATASET),
                "--repeat",
                "1",
                "--out",
                str(out),
            ]
        )
        self.assertEqual(code, 0)
        self.assertTrue(out.exists())
        payload = json.loads(output)
        self.assertEqual(payload["cases"], 24)
        self.assertEqual(payload["failed_cases"], ["policy-001", "status-001"])
        artifact = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(len(artifact["records"]), 24)

    def test_gate_blocks_and_writes_report(self):
        baseline = self.dir / "baseline.json"
        candidate = self.dir / "candidate.json"
        report = self.dir / "report.md"
        gate_json = self.dir / "gate.json"
        common = [
            "--dataset",
            str(DATASET),
            "--repeat",
            "1",
        ]
        self.run_cli(["run", "--agent", "support:v1", "--out", str(baseline), *common])
        self.run_cli(["run", "--agent", "support:v2", "--out", str(candidate), *common])
        code, output = self.run_cli(
            [
                "gate",
                "--baseline",
                str(baseline),
                "--candidate",
                str(candidate),
                "--report",
                str(report),
                "--json-out",
                str(gate_json),
            ]
        )
        self.assertEqual(code, 2)
        self.assertIn("gate decision: BLOCK", output)
        self.assertIn("BLOCK", report.read_text(encoding="utf-8"))
        payload = json.loads(gate_json.read_text(encoding="utf-8"))
        self.assertEqual(payload["decision"], "BLOCK")
        self.assertEqual(len(payload["blocker_regressions"]), 3)

    def test_gate_passes_same_agent(self):
        baseline = self.dir / "baseline.json"
        self.run_cli(
            [
                "run",
                "--agent",
                "support:v1",
                "--dataset",
                str(DATASET),
                "--repeat",
                "1",
                "--out",
                str(baseline),
            ]
        )
        code, output = self.run_cli(
            ["gate", "--baseline", str(baseline), "--candidate", str(baseline)]
        )
        self.assertEqual(code, 0)
        self.assertIn("gate decision: PASS", output)

    def test_demo_enforce_returns_2(self):
        code, output = self.run_cli(
            [
                "demo",
                "--repeat",
                "1",
                "--out-dir",
                str(self.dir / "runs"),
                "--report",
                str(self.dir / "report.md"),
                "--enforce",
            ]
        )
        self.assertEqual(code, 2)
        self.assertIn("Verdict: `BLOCK`", output)


if __name__ == "__main__":
    unittest.main()
