"""Execution engine.

Design points that are easy to get wrong in a homemade eval runner:

1. One case timing out must not kill the suite.
2. Only infrastructure errors are retried; wrong answers are recorded as-is.
3. Every run is persisted, including the tool trace, so a gate decision can be
   audited months later.
4. The order of the artefact is stable even when execution is concurrent.
"""

from __future__ import annotations

import json
import time
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from .adapter import AgentAdapter, InfrastructureError
from .assertions import evaluate_case
from .dataset import dataset_digest
from .metrics import summarize
from .models import AgentRun, CaseResult, CheckResult, EvalCase

SCHEMA_VERSION = 1


class Runner:
    def __init__(
        self,
        agent: AgentAdapter,
        repeat: int = 1,
        max_workers: int = 4,
        retries: int = 1,
        retry_backoff_s: float = 0.05,
    ):
        if repeat < 1:
            raise ValueError("repeat must be >= 1")
        if max_workers < 1:
            raise ValueError("max_workers must be >= 1")
        if retries < 0:
            raise ValueError("retries must be >= 0")
        self.agent = agent
        self.repeat = repeat
        self.max_workers = max_workers
        self.retries = retries
        self.retry_backoff_s = retry_backoff_s

    def run(
        self,
        cases: Sequence[EvalCase],
        dataset_path: str = "",
        run_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        started = datetime.now(timezone.utc)
        started_perf = time.perf_counter()

        submissions: list[tuple[EvalCase, int, Future[tuple[AgentRun, float, int]]]] = []
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            for case in cases:
                for run_index in range(self.repeat):
                    future = executor.submit(self._execute_with_retry, case)
                    submissions.append((case, run_index, future))

            records: list[CaseResult] = []
            for case, run_index, future in submissions:
                try:
                    agent_run, latency_ms, attempts = future.result(timeout=case.timeout_s)
                except FutureTimeoutError:
                    records.append(
                        _failure_record(
                            case,
                            run_index,
                            f"timeout after {case.timeout_s:g}s",
                            name="timeout",
                            latency_ms=case.timeout_s * 1000,
                        )
                    )
                    continue
                except Exception as exc:  # defensive: adapters should not leak
                    records.append(
                        _failure_record(
                            case,
                            run_index,
                            f"{type(exc).__name__}: {exc}",
                            name="agent_error",
                        )
                    )
                    continue

                checks = evaluate_case(case, agent_run)
                records.append(
                    CaseResult(
                        case_id=case.id,
                        run_index=run_index,
                        severity=case.severity,
                        tags=case.tags,
                        weight=case.weight,
                        output=agent_run.output,
                        steps=agent_run.steps,
                        checks=checks,
                        tokens_in=agent_run.tokens_in,
                        tokens_out=agent_run.tokens_out,
                        cost_usd=agent_run.cost_usd,
                        latency_ms=latency_ms,
                        error=agent_run.error,
                        attempts=attempts,
                    )
                )

        finished = datetime.now(timezone.utc)
        artifact: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "run_id": run_id or f"run-{uuid.uuid4().hex[:12]}",
            "agent": self.agent.name,
            "dataset": str(dataset_path),
            "dataset_digest": dataset_digest(cases),
            "repeat": self.repeat,
            "started_at": started.isoformat(),
            "finished_at": finished.isoformat(),
            "duration_ms": round((time.perf_counter() - started_perf) * 1000, 3),
            "summary": summarize(records),
            "records": [record.to_dict() for record in records],
            "metadata": dict(metadata or {}),
        }
        return artifact

    def _execute_with_retry(self, case: EvalCase) -> tuple[AgentRun, float, int]:
        attempts = 0
        while True:
            attempts += 1
            started = time.perf_counter()
            try:
                run = self.agent.run(case)
                latency_ms = (time.perf_counter() - started) * 1000
                return run, latency_ms, attempts
            except InfrastructureError:
                if attempts > self.retries:
                    raise
                time.sleep(self.retry_backoff_s)


def _failure_record(
    case: EvalCase,
    run_index: int,
    detail: str,
    name: str,
    latency_ms: float = 0.0,
) -> CaseResult:
    return CaseResult(
        case_id=case.id,
        run_index=run_index,
        severity=case.severity,
        tags=case.tags,
        weight=case.weight,
        output="",
        steps=[],
        checks=[
            CheckResult(
                name=name,
                kind="outcome",
                passed=False,
                detail=detail,
                severity=case.severity,
            )
        ],
        latency_ms=latency_ms,
        error=detail,
    )


def save_artifact(path: str | Path, artifact: dict[str, Any]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(artifact, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def load_artifact(path: str | Path) -> dict[str, Any]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            f"unsupported artifact schema {data.get('schema_version')!r}; expected {SCHEMA_VERSION}"
        )
    if "records" not in data or "summary" not in data:
        raise ValueError("artifact is missing 'records' or 'summary'")
    return data
