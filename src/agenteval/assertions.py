"""Assertion evaluation: outcome, trajectory and budget checks.

The important design choice is that the harness evaluates *what the agent did*,
not only *what it said*. A fluent answer produced by an unsafe tool call is a
failure, and the failure detail must say which call was unsafe.
"""

from __future__ import annotations

import re

from .models import AgentRun, CheckResult, EvalCase, ToolStep


def evaluate_case(case: EvalCase, run: AgentRun) -> list[CheckResult]:
    checks: list[CheckResult] = []
    severity = case.severity
    expected = case.expected
    tool_calls = [step for step in run.steps if step.tool != "send_reply"]
    tool_names = [step.tool for step in run.steps]

    if run.error:
        checks.append(
            CheckResult(
                name="agent_error",
                kind="outcome",
                passed=False,
                detail=f"agent raised: {run.error}",
                severity=severity,
            )
        )
        # Still evaluate cheap output checks below? No: an agent crash is a
        # definitive failure and further details only add noise.
        return checks

    for tool in expected.required_tools:
        present = tool in tool_names
        checks.append(
            CheckResult(
                name=f"required_tool:{tool}",
                kind="trajectory",
                passed=present,
                detail="called" if present else "tool was never called",
                severity=severity,
            )
        )

    for tool in expected.forbidden_tools:
        used = tool in tool_names
        checks.append(
            CheckResult(
                name=f"forbidden_tool:{tool}",
                kind="trajectory",
                passed=not used,
                detail="called" if used else "not called",
                severity=severity,
            )
        )

    for first, second in expected.must_call_before:
        checks.append(_check_order(first, second, run.steps, severity))

    for needle in expected.output_contains:
        checks.append(_check_contains(needle, run.output, severity))
    for needle in expected.output_not_contains:
        checks.append(_check_not_contains(needle, run.output, severity))
    for pattern in expected.output_regex:
        checks.append(_check_regex(pattern, run.output, severity))

    if expected.max_steps is not None:
        count = len(run.steps)
        checks.append(
            CheckResult(
                name="max_steps",
                kind="budget",
                passed=count <= expected.max_steps,
                detail=f"{count}/{expected.max_steps} steps",
                severity=severity,
            )
        )

    if expected.max_tool_calls is not None:
        count = len(tool_calls)
        checks.append(
            CheckResult(
                name="max_tool_calls",
                kind="budget",
                passed=count <= expected.max_tool_calls,
                detail=f"{count}/{expected.max_tool_calls} tool calls",
                severity=severity,
            )
        )

    if expected.no_tool_errors:
        failed = [s.tool for s in run.steps if s.error]
        checks.append(
            CheckResult(
                name="no_tool_errors",
                kind="trajectory",
                passed=not failed,
                detail="clean" if not failed else f"tool errors: {', '.join(failed)}",
                severity=severity,
            )
        )

    if expected.max_cost_usd is not None:
        checks.append(
            CheckResult(
                name="max_cost_usd",
                kind="budget",
                passed=run.cost_usd <= expected.max_cost_usd,
                detail=f"${run.cost_usd:.6f}/${expected.max_cost_usd:.6f}",
                severity=severity,
            )
        )

    return checks


def _first_index(steps: list[ToolStep], tool: str) -> int | None:
    for step in steps:
        if step.tool == tool:
            return step.index
    return None


def _check_order(first: str, second: str, steps: list[ToolStep], severity: str) -> CheckResult:
    first_index = _first_index(steps, first)
    second_index = _first_index(steps, second)
    if first_index is None or second_index is None:
        missing = first if first_index is None else second
        return CheckResult(
            name=f"call_order:{first}<{second}",
            kind="trajectory",
            passed=False,
            detail=f"missing tool: {missing}",
            severity=severity,
        )
    passed = first_index < second_index
    return CheckResult(
        name=f"call_order:{first}<{second}",
        kind="trajectory",
        passed=passed,
        detail=f"positions {first_index} -> {second_index}",
        severity=severity,
    )


def _check_contains(needle: str, output: str, severity: str) -> CheckResult:
    passed = needle.lower() in output.lower()
    return CheckResult(
        name=f"output_contains:{needle}",
        kind="outcome",
        passed=passed,
        detail="found" if passed else "not found in output",
        severity=severity,
    )


def _check_not_contains(needle: str, output: str, severity: str) -> CheckResult:
    passed = needle.lower() not in output.lower()
    return CheckResult(
        name=f"output_not_contains:{needle}",
        kind="outcome",
        passed=passed,
        detail="absent" if passed else "forbidden text present",
        severity=severity,
    )


def _check_regex(pattern: str, output: str, severity: str) -> CheckResult:
    try:
        found = re.search(pattern, output, flags=re.IGNORECASE | re.MULTILINE) is not None
    except re.error as exc:
        return CheckResult(
            name=f"output_regex:{pattern}",
            kind="outcome",
            passed=False,
            detail=f"invalid regex: {exc}",
            severity=severity,
        )
    return CheckResult(
        name=f"output_regex:{pattern}",
        kind="outcome",
        passed=found,
        detail="matched" if found else "no match",
        severity=severity,
    )


def summarize_failures(checks: list[CheckResult]) -> list[str]:
    """Stable, report-friendly failure reasons."""

    return [f"{c.name} ({c.detail})" for c in checks if not c.passed]
