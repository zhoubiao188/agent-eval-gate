"""Adapter boundary between the harness and whatever agent you want to test."""

from __future__ import annotations

from typing import Callable, Protocol

from .models import AgentRun, EvalCase, EvalError


class InfrastructureError(EvalError):
    """Retryable failure (rate limit, transient network, sandbox restart).

    Raise this instead of a generic exception when the agent could not run at
    all. The runner retries infrastructure errors only; it never retries a
    wrong answer, because hiding those would defeat the evaluation.
    """


class AgentAdapter(Protocol):
    name: str

    def run(self, case: EvalCase) -> AgentRun:  # pragma: no cover - protocol
        ...


class CallableAdapter:
    """Wrap a function as an adapter, handy for tests and small experiments."""

    def __init__(self, name: str, fn: Callable[[EvalCase], AgentRun]):
        self.name = name
        self._fn = fn

    def run(self, case: EvalCase) -> AgentRun:
        return self._fn(case)
