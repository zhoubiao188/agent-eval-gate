"""Metrics that answer different questions than a single pass rate.

- strict pass rate: did every repeat of a case pass? (the gate's unit)
- pass@k: if we sample k times, what is the chance at least one run passes?
- Wilson interval: how much can a 25-case suite really tell us?
- flaky cases: mixed outcomes across repeats are a signal, not noise.
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Iterable, Sequence

from .models import CaseResult

Z_95 = 1.959963984540054


def group_by_case(records: Iterable[CaseResult]) -> dict[str, list[CaseResult]]:
    grouped: dict[str, list[CaseResult]] = defaultdict(list)
    for record in records:
        grouped[record.case_id].append(record)
    for case_id in grouped:
        grouped[case_id].sort(key=lambda r: r.run_index)
    return dict(sorted(grouped.items()))


def case_table(records: Iterable[CaseResult]) -> list[dict[str, Any]]:
    table: list[dict[str, Any]] = []
    for case_id, runs in group_by_case(records).items():
        passes = sum(1 for r in runs if r.passed)
        total = len(runs)
        table.append(
            {
                "case_id": case_id,
                "severity": runs[0].severity,
                "tags": list(runs[0].tags),
                "weight": runs[0].weight,
                "runs": total,
                "passes": passes,
                "passed": passes == total,
                "flaky": 0 < passes < total,
                "latency_p95_ms": percentile([r.latency_ms for r in runs], 95),
                "cost_usd_mean": sum(r.cost_usd for r in runs) / total,
            }
        )
    return table


def strict_case_outcomes(records: Iterable[CaseResult]) -> dict[str, bool]:
    return {row["case_id"]: row["passed"] for row in case_table(records)}


def pass_rate(records: Iterable[CaseResult]) -> float:
    table = case_table(records)
    if not table:
        return 0.0
    return sum(1 for row in table if row["passed"]) / len(table)


def weighted_pass_rate(records: Iterable[CaseResult]) -> float:
    table = case_table(records)
    total_weight = sum(row["weight"] for row in table)
    if total_weight == 0:
        return 0.0
    passed_weight = sum(row["weight"] for row in table if row["passed"])
    return passed_weight / total_weight


def pass_at_k(records: Iterable[CaseResult], k: int) -> float:
    """Codex-style unbiased pass@k estimator, averaged by case weight.

    For a case with n runs and c successes:
        pass@k = 1 - C(n-c, k) / C(n, k)
    If n < k, the case's available runs are used.
    """

    if k <= 0:
        raise ValueError("k must be positive")
    grouped = group_by_case(records)
    if not grouped:
        return 0.0
    weighted_sum = 0.0
    total_weight = 0.0
    for runs in grouped.values():
        n = len(runs)
        c = sum(1 for r in runs if r.passed)
        effective_k = min(k, n)
        if n - c < effective_k:
            value = 1.0
        else:
            value = 1.0 - math.comb(n - c, effective_k) / math.comb(n, effective_k)
        weight = runs[0].weight
        weighted_sum += value * weight
        total_weight += weight
    return weighted_sum / total_weight if total_weight else 0.0


def wilson_interval(successes: int, total: int, z: float = Z_95) -> tuple[float, float]:
    """95% Wilson score interval for a binomial proportion."""

    if total <= 0:
        return (0.0, 0.0)
    p = successes / total
    denominator = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denominator
    margin = (
        z
        * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total))
        / denominator
    )
    return (max(0.0, centre - margin), min(1.0, centre + margin))


def percentile(values: Sequence[float], p: float) -> float:
    """Linear-interpolated percentile; returns 0 for an empty input."""

    if not values:
        return 0.0
    if p <= 0:
        return min(values)
    if p >= 100:
        return max(values)
    ordered = sorted(values)
    rank = (len(ordered) - 1) * p / 100
    lower = math.floor(rank)
    upper = math.ceil(rank)
    if lower == upper:
        return ordered[lower]
    fraction = rank - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def flaky_cases(records: Iterable[CaseResult]) -> list[str]:
    return [row["case_id"] for row in case_table(records) if row["flaky"]]


def per_tag_metrics(records: Iterable[CaseResult]) -> dict[str, dict[str, Any]]:
    grouped = group_by_case(records)
    tags: dict[str, dict[str, Any]] = {}
    for case_id, runs in grouped.items():
        passed = all(r.passed for r in runs)
        for tag in runs[0].tags:
            bucket = tags.setdefault(tag, {"cases": 0, "passed": 0})
            bucket["cases"] += 1
            bucket["passed"] += int(passed)
    for bucket in tags.values():
        bucket["pass_rate"] = bucket["passed"] / bucket["cases"] if bucket["cases"] else 0.0
    return dict(sorted(tags.items()))


def per_severity_metrics(records: Iterable[CaseResult]) -> dict[str, dict[str, Any]]:
    grouped = group_by_case(records)
    severities: dict[str, dict[str, Any]] = {}
    for runs in grouped.values():
        severity = runs[0].severity
        bucket = severities.setdefault(severity, {"cases": 0, "passed": 0})
        bucket["cases"] += 1
        bucket["passed"] += int(all(r.passed for r in runs))
    for bucket in severities.values():
        bucket["pass_rate"] = bucket["passed"] / bucket["cases"] if bucket["cases"] else 0.0
    return severities


def summarize(records: Iterable[CaseResult]) -> dict[str, Any]:
    records = list(records)
    table = case_table(records)
    if not table:
        return {
            "runs": 0,
            "cases": 0,
            "passed_cases": 0,
            "failed_cases": 0,
            "pass_rate": 0.0,
            "weighted_pass_rate": 0.0,
            "pass_at_k": {},
            "flaky_cases": [],
            "crashes": 0,
            "tool_errors": 0,
            "tokens_in": 0,
            "tokens_out": 0,
            "cost_usd_total": 0.0,
            "cost_usd_per_run": 0.0,
            "latency_p50_ms": 0.0,
            "latency_p95_ms": 0.0,
            "per_tag": {},
            "per_severity": {},
        }

    repeats = max(row["runs"] for row in table)
    passed_cases = sum(1 for row in table if row["passed"])
    total_cases = len(table)
    total_cost = sum(r.cost_usd for r in records)
    return {
        "runs": len(records),
        "cases": total_cases,
        "passed_cases": passed_cases,
        "failed_cases": total_cases - passed_cases,
        "pass_rate": passed_cases / total_cases,
        "weighted_pass_rate": weighted_pass_rate(records),
        "pass_at_k": {
            f"pass@{k}": pass_at_k(records, k) for k in sorted({1, repeats} if repeats > 1 else {1})
        },
        "flaky_cases": flaky_cases(records),
        "crashes": sum(1 for r in records if r.error),
        "tool_errors": sum(1 for r in records for s in r.steps if s.error),
        "tokens_in": sum(r.tokens_in for r in records),
        "tokens_out": sum(r.tokens_out for r in records),
        "cost_usd_total": total_cost,
        "cost_usd_per_run": total_cost / len(records),
        "latency_p50_ms": percentile([r.latency_ms for r in records], 50),
        "latency_p95_ms": percentile([r.latency_ms for r in records], 95),
        "per_tag": per_tag_metrics(records),
        "per_severity": per_severity_metrics(records),
    }
