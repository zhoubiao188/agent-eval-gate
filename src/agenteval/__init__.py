"""agent-eval-gate: a zero-dependency regression harness for tool-using agents."""

__version__ = "0.1.0"

from .demo_agent import SupportAgent
from .gate import GateConfig, evaluate_gate
from .models import AgentRun, EvalCase, Expected, ToolStep
from .runner import Runner

__all__ = [
    "AgentRun",
    "EvalCase",
    "Expected",
    "GateConfig",
    "Runner",
    "SupportAgent",
    "ToolStep",
    "evaluate_gate",
    "__version__",
]
