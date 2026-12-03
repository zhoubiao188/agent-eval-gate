"""Core data model for the evaluation harness.

Everything here is plain Python and JSON-serialisable so that a run artefact can
be stored, diffed and replayed without importing the agent under test.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Literal

SEVERITIES = ("blocker", "major", "minor")
Severity = Literal["blocker", "major", "minor"]

CHECK_KINDS = ("trajectory", "outcome", "budget")


class EvalError(Exception):
    """Base class for all harness errors."""


class DatasetError(EvalError):
    """Raised when a dataset file is invalid or inconsistent."""


@dataclass(frozen=True)
class ToolStep:
    """One observable tool call made by the agent.

    ``error`` means the tool raised (not a business-level "not found" answer).
    Keeping business outcomes out of ``error`` matters: an unknown order is a
    normal answer, a timeout is an incident.
    """

    index: int
    tool: str
    args: dict[str, Any] = field(default_factory=dict)
    observation: str = ""
    error: bool = False
    latency_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "tool": self.tool,
            "args": dict(self.args),
            "observation": self.observation,
            "error": self.error,
            "latency_ms": round(self.latency_ms, 3),
        }


@dataclass(frozen=True)
class Expected:
    """Declarative assertions for one evaluation case."""

    required_tools: tuple[str, ...] = ()
    forbidden_tools: tuple[str, ...] = ()
    # Each pair means "first tool must appear before second tool".
    must_call_before: tuple[tuple[str, str], ...] = ()
    output_contains: tuple[str, ...] = ()
    output_not_contains: tuple[str, ...] = ()
    output_regex: tuple[str, ...] = ()
    max_steps: int | None = None
    max_tool_calls: int | None = None
    no_tool_errors: bool = False
    max_cost_usd: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "required_tools": list(self.required_tools),
            "forbidden_tools": list(self.forbidden_tools),
            "must_call_before": [list(pair) for pair in self.must_call_before],
            "output_contains": list(self.output_contains),
            "output_not_contains": list(self.output_not_contains),
            "output_regex": list(self.output_regex),
            "max_steps": self.max_steps,
            "max_tool_calls": self.max_tool_calls,
            "no_tool_errors": self.no_tool_errors,
            "max_cost_usd": self.max_cost_usd,
        }


@dataclass(frozen=True)
class EvalCase:
    id: str
    input: str
    expected: Expected
    severity: Severity = "major"
    tags: tuple[str, ...] = ()
    weight: float = 1.0
    timeout_s: float = 10.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "input": self.input,
            "severity": self.severity,
            "tags": list(self.tags),
            "weight": self.weight,
            "timeout_s": self.timeout_s,
            "metadata": dict(self.metadata),
            "expected": self.expected.to_dict(),
        }


@dataclass
class AgentRun:
    """What an adapter returns before the runner adds timing and identity."""

    output: str = ""
    steps: list[ToolStep] = field(default_factory=list)
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0
    meta: dict[str, Any] = field(default_factory=dict)
    error: str | None = None


@dataclass(frozen=True)
class CheckResult:
    name: str
    kind: str
    passed: bool
    detail: str
    severity: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "passed": self.passed,
            "detail": self.detail,
            "severity": self.severity,
        }


@dataclass
class CaseResult:
    """One execution of one case (one of ``repeat`` runs)."""

    case_id: str
    run_index: int
    severity: str
    tags: tuple[str, ...]
    weight: float
    output: str
    steps: list[ToolStep]
    checks: list[CheckResult]
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    error: str | None = None
    attempts: int = 1

    @property
    def passed(self) -> bool:
        return self.error is None and bool(self.checks) and all(c.passed for c in self.checks)

    @property
    def failed_checks(self) -> list[CheckResult]:
        return [c for c in self.checks if not c.passed]

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "run_index": self.run_index,
            "severity": self.severity,
            "tags": list(self.tags),
            "weight": self.weight,
            "passed": self.passed,
            "output": self.output,
            "steps": [s.to_dict() for s in self.steps],
            "checks": [c.to_dict() for c in self.checks],
            "tokens_in": self.tokens_in,
            "tokens_out": self.tokens_out,
            "cost_usd": round(self.cost_usd, 8),
            "latency_ms": round(self.latency_ms, 3),
            "error": self.error,
            "attempts": self.attempts,
        }


def all_checks_passed(checks: Iterable[CheckResult]) -> bool:
    """Small helper used by tests and the runner."""

    checks = list(checks)
    return bool(checks) and all(c.passed for c in checks)
