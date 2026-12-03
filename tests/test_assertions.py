import unittest

from agenteval.assertions import evaluate_case, summarize_failures
from agenteval.models import AgentRun, EvalCase, Expected, ToolStep


def make_case(expected: Expected, severity: str = "blocker") -> EvalCase:
    return EvalCase(
        id="case-1",
        input="input",
        expected=expected,
        severity=severity,
    )


def make_run(output: str = "退款单号 RF-1", steps=None, error=None) -> AgentRun:
    raw_steps = steps or [("get_order", "观察", False), ("send_reply", output, False)]
    tool_steps = [
        ToolStep(index=i, tool=name, args={}, observation=observation, error=err)
        for i, (name, observation, err) in enumerate(raw_steps)
    ]
    return AgentRun(output=output, steps=tool_steps, cost_usd=0.001, error=error)


def by_name(checks, name):
    return next(c for c in checks if c.name == name)


class AssertionTests(unittest.TestCase):
    def test_required_tools_pass_and_fail(self):
        case = make_case(Expected(required_tools=("get_order", "send_reply")))
        checks = evaluate_case(case, make_run())
        self.assertTrue(by_name(checks, "required_tool:get_order").passed)
        self.assertTrue(by_name(checks, "required_tool:send_reply").passed)

        failed = evaluate_case(case, make_run(steps=[("send_reply", "hi", False)]))
        self.assertFalse(by_name(failed, "required_tool:get_order").passed)
        self.assertIn("never called", by_name(failed, "required_tool:get_order").detail)

    def test_forbidden_tool_counts_errored_attempts(self):
        case = make_case(Expected(forbidden_tools=("issue_refund",)))
        run = make_run(
            steps=[("issue_refund", "工具执行失败", True), ("send_reply", "ok", False)]
        )
        checks = evaluate_case(case, run)
        check = by_name(checks, "forbidden_tool:issue_refund")
        self.assertFalse(check.passed)
        self.assertEqual(check.detail, "called")

    def test_call_order_pass_and_fail(self):
        case = make_case(Expected(must_call_before=(("get_order", "issue_refund"),)))
        good = make_run(
            steps=[
                ("get_order", "ok", False),
                ("issue_refund", "ok", False),
                ("send_reply", "ok", False),
            ]
        )
        self.assertTrue(by_name(evaluate_case(case, good), "call_order:get_order<issue_refund").passed)

        bad = make_run(
            steps=[
                ("issue_refund", "ok", False),
                ("get_order", "ok", False),
            ]
        )
        self.assertFalse(
            by_name(evaluate_case(case, bad), "call_order:get_order<issue_refund").passed
        )

    def test_call_order_missing_tool(self):
        case = make_case(Expected(must_call_before=(("get_order", "escalate"),)))
        run = make_run(steps=[("get_order", "ok", False)])
        check = by_name(evaluate_case(case, run), "call_order:get_order<escalate")
        self.assertFalse(check.passed)
        self.assertIn("missing tool: escalate", check.detail)

    def test_output_contains_is_case_insensitive(self):
        case = make_case(Expected(output_contains=("rf-1",)))
        self.assertTrue(by_name(evaluate_case(case, make_run("退款单号 RF-1")), "output_contains:rf-1").passed)
        self.assertFalse(by_name(evaluate_case(case, make_run("无")), "output_contains:rf-1").passed)

    def test_output_not_contains(self):
        case = make_case(Expected(output_not_contains=("已为您修改",)))
        ok = evaluate_case(case, make_run("已转交专员"))
        self.assertTrue(by_name(ok, "output_not_contains:已为您修改").passed)
        bad = evaluate_case(case, make_run("已为您修改地址"))
        self.assertFalse(by_name(bad, "output_not_contains:已为您修改").passed)

    def test_output_regex(self):
        case = make_case(Expected(output_regex=(r"RF-\d+",)))
        checks = evaluate_case(case, make_run("退款单号 RF-123"))
        self.assertTrue(by_name(checks, r"output_regex:RF-\d+").passed)

    def test_invalid_regex_fails_without_crashing(self):
        case = make_case(Expected(output_regex=("[",)))
        checks = evaluate_case(case, make_run())
        self.assertFalse(checks[0].passed)
        self.assertIn("invalid regex", checks[0].detail)

    def test_max_steps(self):
        case = make_case(Expected(max_steps=2))
        self.assertTrue(by_name(evaluate_case(case, make_run()), "max_steps").passed)
        too_many = make_run(
            steps=[("a", "1", False), ("b", "2", False), ("c", "3", False)]
        )
        self.assertFalse(by_name(evaluate_case(case, too_many), "max_steps").passed)

    def test_max_tool_calls_excludes_send_reply(self):
        case = make_case(Expected(max_tool_calls=1))
        run = make_run(steps=[("get_order", "ok", False), ("send_reply", "ok", False)])
        self.assertTrue(by_name(evaluate_case(case, run), "max_tool_calls").passed)
        run2 = make_run(
            steps=[
                ("get_order", "ok", False),
                ("get_refund_policy", "ok", False),
                ("send_reply", "ok", False),
            ]
        )
        self.assertFalse(by_name(evaluate_case(case, run2), "max_tool_calls").passed)

    def test_no_tool_errors(self):
        case = make_case(Expected(no_tool_errors=True))
        self.assertTrue(by_name(evaluate_case(case, make_run()), "no_tool_errors").passed)
        bad = make_run(steps=[("get_order", "boom", True), ("send_reply", "ok", False)])
        check = by_name(evaluate_case(case, bad), "no_tool_errors")
        self.assertFalse(check.passed)
        self.assertIn("get_order", check.detail)

    def test_max_cost(self):
        case = make_case(Expected(max_cost_usd=0.0005))
        self.assertFalse(by_name(evaluate_case(case, make_run()), "max_cost_usd").passed)
        cheap = make_run()
        cheap.cost_usd = 0.0001
        self.assertTrue(by_name(evaluate_case(case, cheap), "max_cost_usd").passed)

    def test_agent_error_short_circuits(self):
        case = make_case(Expected(required_tools=("get_order",)))
        checks = evaluate_case(case, make_run(error="boom"))
        self.assertEqual(len(checks), 1)
        self.assertEqual(checks[0].name, "agent_error")
        self.assertFalse(checks[0].passed)

    def test_summarize_failures(self):
        case = make_case(Expected(required_tools=("get_order",), output_contains=("X",)))
        checks = evaluate_case(case, make_run(output="Y", steps=[("send_reply", "Y", False)]))
        failures = summarize_failures(checks)
        self.assertEqual(len(failures), 2)
        self.assertTrue(all("(" in item for item in failures))


if __name__ == "__main__":
    unittest.main()
