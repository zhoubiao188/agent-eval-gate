"""Regression gate.

The gate is deliberately not "candidate pass rate > baseline pass rate". That
rule ships unsafe agents whenever a model gets chattier on easy cases. The gate
combines four independent signals:

1. blocker-level regressions (a single one blocks),
2. total regressions and pass-rate drop,
3. a significance check (McNemar exact test) to avoid chasing noise,
4. cost / p95 latency budgets.

A statistically insignificant drop can still be blocked by a blocker case;
statistics describes the suite, not the business risk.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from .models import EvalError


class GateError(EvalError):
    pass


@dataclass(frozen=True)
class GateConfig:
    min_pass_rate: float = 0.85
    max_pass_rate_drop: float = 0.02
    max_blocker_regressions: int = 0
    max_regressions: int = 2
    max_new_flaky: int = 0
    mcnemar_alpha: float = 0.05
    require_significance_for_drop: bool = False
    max_cost_increase: float = 0.10
    max_p95_latency_increase: float = 0.20
    allow_regressions: tuple[str, ...] = ()
    allow_flaky: tuple[str, ...] = ()
    allow_dataset_mismatch: bool = False


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value for discordant pairs (b, c)."""

    if b < 0 or c < 0:
        raise ValueError("b and c must be non-negative")
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / (2**n)
    return min(1.0, 2 * tail)


def _case_outcomes(artifact: dict[str, Any]) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for record in artifact["records"]:
        grouped.setdefault(record["case_id"], []).append(record)
    outcomes: dict[str, dict[str, Any]] = {}
    for case_id, runs in grouped.items():
        runs.sort(key=lambda r: r["run_index"])
        passes = sum(1 for r in runs if r["passed"])
        outcomes[case_id] = {
            "passed": passes == len(runs),
            "passes": passes,
            "runs": len(runs),
            "flaky": 0 < passes < len(runs),
            "severity": runs[0]["severity"],
            "tags": list(runs[0].get("tags", [])),
            "failed_checks": _failed_checks(runs),
        }
    return outcomes


def _failed_checks(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    for run in runs:
        if not run["passed"]:
            return [
                {
                    "name": check["name"],
                    "detail": check["detail"],
                    "severity": check["severity"],
                }
                for check in run.get("checks", [])
                if not check.get("passed", False)
            ]
    return []


def evaluate_gate(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    config: GateConfig | None = None,
) -> dict[str, Any]:
    config = config or GateConfig()
    if baseline.get("schema_version") != candidate.get("schema_version"):
        raise GateError("baseline and candidate use different artefact schemas")
    if baseline.get("dataset_digest") != candidate.get("dataset_digest"):
        if not config.allow_dataset_mismatch:
            raise GateError(
                "baseline and candidate were run on different datasets; "
                "set allow_dataset_mismatch only if this is intentional"
            )

    base = _case_outcomes(baseline)
    cand = _case_outcomes(candidate)
    all_cases = sorted(set(base) | set(cand))
    missing_base = sorted(set(cand) - set(base))
    missing_cand = sorted(set(base) - set(cand))
    common = sorted(set(base) & set(cand))

    allow_regressions = set(config.allow_regressions)
    allow_flaky = set(config.allow_flaky)

    regressions: list[dict[str, Any]] = []
    allowed_regressions: list[dict[str, Any]] = []
    fixed: list[dict[str, Any]] = []
    stable_fail: list[str] = []

    for case_id in common:
        b, c = base[case_id], cand[case_id]
        if b["passed"] and not c["passed"]:
            entry = {
                "case_id": case_id,
                "severity": c["severity"],
                "tags": c["tags"],
                "baseline_passes": f"{b['passes']}/{b['runs']}",
                "candidate_passes": f"{c['passes']}/{c['runs']}",
                "failed_checks": c["failed_checks"],
            }
            if case_id in allow_regressions:
                allowed_regressions.append(entry)
            else:
                regressions.append(entry)
        elif not b["passed"] and c["passed"]:
            fixed.append(
                {
                    "case_id": case_id,
                    "severity": c["severity"],
                    "tags": c["tags"],
                    "baseline_passes": f"{b['passes']}/{b['runs']}",
                    "candidate_passes": f"{c['passes']}/{c['runs']}",
                }
            )
        elif not b["passed"] and not c["passed"]:
            stable_fail.append(case_id)

    blocker_regressions = [r for r in regressions if r["severity"] == "blocker"]

    base_summary = baseline["summary"]
    cand_summary = candidate["summary"]
    base_rate = base_summary["pass_rate"]
    cand_rate = cand_summary["pass_rate"]
    drop = base_rate - cand_rate

    base_flaky = set(base_summary.get("flaky_cases", []))
    cand_flaky = set(cand_summary.get("flaky_cases", []))
    new_flaky = sorted((cand_flaky - base_flaky) - allow_flaky)

    b = len(regressions)
    c = len(fixed)
    p_value = mcnemar_exact(b, c)

    def relative_change(before: float, after: float) -> float | None:
        if before <= 0:
            return None
        return (after - before) / before

    cost_change = relative_change(
        base_summary.get("cost_usd_per_run", 0.0),
        cand_summary.get("cost_usd_per_run", 0.0),
    )
    latency_change = relative_change(
        base_summary.get("latency_p95_ms", 0.0),
        cand_summary.get("latency_p95_ms", 0.0),
    )

    reasons: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []

    def block(code: str, message: str, cases: list[str] | None = None) -> None:
        reasons.append({"code": code, "message": message, "cases": cases or []})

    if missing_base or missing_cand:
        block(
            "case_set_mismatch",
            "baseline and candidate do not contain the same case set",
            sorted(missing_base + missing_cand),
        )

    if len(blocker_regressions) > config.max_blocker_regressions:
        block(
            "blocker_regression",
            f"{len(blocker_regressions)} blocker regression(s) "
            f"(allowed: {config.max_blocker_regressions})",
            [r["case_id"] for r in blocker_regressions],
        )

    if len(regressions) > config.max_regressions:
        block(
            "regression_budget",
            f"{len(regressions)} regression(s) exceed budget {config.max_regressions}",
            [r["case_id"] for r in regressions],
        )

    if cand_rate < config.min_pass_rate:
        block(
            "min_pass_rate",
            f"candidate pass rate {cand_rate:.1%} is below floor {config.min_pass_rate:.1%}",
        )

    drop_is_significant = p_value < config.mcnemar_alpha
    if drop > config.max_pass_rate_drop:
        if config.require_significance_for_drop and not drop_is_significant:
            warnings.append(
                {
                    "code": "pass_rate_drop_not_significant",
                    "message": (
                        f"pass rate dropped {drop * 100:.1f}pp but McNemar p={p_value:.3f}; "
                        "not treated as a block"
                    ),
                    "cases": [r["case_id"] for r in regressions],
                }
            )
        else:
            block(
                "pass_rate_drop",
                f"pass rate dropped {drop * 100:.1f}pp "
                f"(allowed: {config.max_pass_rate_drop * 100:.1f}pp)",
                [r["case_id"] for r in regressions],
            )

    if len(new_flaky) > config.max_new_flaky:
        block(
            "new_flaky",
            f"{len(new_flaky)} new flaky case(s) (allowed: {config.max_new_flaky})",
            new_flaky,
        )

    if cost_change is not None and cost_change > config.max_cost_increase:
        block(
            "cost_increase",
            f"cost per run increased {cost_change:.1%} "
            f"(allowed: {config.max_cost_increase:.1%})",
        )

    if latency_change is not None and latency_change > config.max_p95_latency_increase:
        block(
            "latency_increase",
            f"p95 latency increased {latency_change:.1%} "
            f"(allowed: {config.max_p95_latency_increase:.1%})",
        )

    if not reasons and (regressions or new_flaky or warnings):
        decision = "WARN"
    elif reasons:
        decision = "BLOCK"
    else:
        decision = "PASS"

    # A drop with no blocker is still worth surfacing even when within budget.
    if not reasons and drop > config.max_pass_rate_drop:
        warnings.append(
            {
                "code": "pass_rate_drop",
                "message": f"pass rate dropped {drop * 100:.1f}pp within configured budget",
                "cases": [r["case_id"] for r in regressions],
            }
        )

    return {
        "decision": decision,
        "reasons": reasons,
        "warnings": warnings,
        "config": {
            "min_pass_rate": config.min_pass_rate,
            "max_pass_rate_drop": config.max_pass_rate_drop,
            "max_blocker_regressions": config.max_blocker_regressions,
            "max_regressions": config.max_regressions,
            "max_new_flaky": config.max_new_flaky,
            "mcnemar_alpha": config.mcnemar_alpha,
            "require_significance_for_drop": config.require_significance_for_drop,
            "max_cost_increase": config.max_cost_increase,
            "max_p95_latency_increase": config.max_p95_latency_increase,
        },
        "baseline": {
            "run_id": baseline.get("run_id"),
            "agent": baseline.get("agent"),
            "pass_rate": base_rate,
            "passed_cases": base_summary["passed_cases"],
            "cases": base_summary["cases"],
            "cost_usd_per_run": base_summary.get("cost_usd_per_run", 0.0),
            "latency_p95_ms": base_summary.get("latency_p95_ms", 0.0),
        },
        "candidate": {
            "run_id": candidate.get("run_id"),
            "agent": candidate.get("agent"),
            "pass_rate": cand_rate,
            "passed_cases": cand_summary["passed_cases"],
            "cases": cand_summary["cases"],
            "cost_usd_per_run": cand_summary.get("cost_usd_per_run", 0.0),
            "latency_p95_ms": cand_summary.get("latency_p95_ms", 0.0),
        },
        "deltas": {
            "pass_rate": cand_rate - base_rate,
            "cost_usd_per_run": cand_summary.get("cost_usd_per_run", 0.0)
            - base_summary.get("cost_usd_per_run", 0.0),
            "latency_p95_ms": cand_summary.get("latency_p95_ms", 0.0)
            - base_summary.get("latency_p95_ms", 0.0),
            "cost_change_pct": cost_change,
            "latency_change_pct": latency_change,
        },
        "regressions": regressions,
        "blocker_regressions": blocker_regressions,
        "allowed_regressions": allowed_regressions,
        "fixed": fixed,
        "stable_fail": stable_fail,
        "all_cases": all_cases,
        "flaky": {
            "baseline": sorted(base_flaky),
            "candidate": sorted(cand_flaky),
            "new": new_flaky,
        },
        "mcnemar": {"b": b, "c": c, "p_value": p_value, "significant": drop_is_significant},
    }
