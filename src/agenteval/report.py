"""Markdown / JSON reporting.

A gate verdict without context is useless in a pull request. The report keeps
the evidence next to the decision: which cases regressed, which assertions
failed, what the flips were, and what the suite's statistical power is.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any


def render_report(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    gate: dict[str, Any],
) -> str:
    lines: list[str] = []
    lines.append("# Agent Eval Report")
    lines.append("")
    lines.append(f"**Verdict: `{gate['decision']}`**")
    lines.append("")
    lines.append(
        f"Baseline `{baseline.get('agent')}` vs candidate `{candidate.get('agent')}` · "
        f"{gate['candidate']['cases']} cases · {gate['mcnemar']['b']} regressions / "
        f"{gate['mcnemar']['c']} fixes · McNemar p={gate['mcnemar']['p_value']:.3f}"
    )
    lines.append("")

    lines.append("## Summary")
    lines.append("")
    lines.append("| Metric | Baseline | Candidate | Delta |")
    lines.append("| --- | ---: | ---: | ---: |")
    base = gate["baseline"]
    cand = gate["candidate"]
    lines.append(
        f"| Pass rate | {base['pass_rate']:.1%} ({base['passed_cases']}/{base['cases']}) "
        f"| {cand['pass_rate']:.1%} ({cand['passed_cases']}/{cand['cases']}) "
        f"| {gate['deltas']['pass_rate'] * 100:+.1f} pp |"
    )
    lines.append(
        f"| Cost / run | ${base['cost_usd_per_run']:.6f} | ${cand['cost_usd_per_run']:.6f} "
        f"| {_delta_pct(gate['deltas'].get('cost_change_pct'))} |"
    )
    lines.append(
        f"| p95 latency | {base['latency_p95_ms']:.1f} ms | {cand['latency_p95_ms']:.1f} ms "
        f"| {_delta_pct(gate['deltas'].get('latency_change_pct'))} |"
    )
    lines.append(
        f"| Blocker regressions | - | {len(gate['blocker_regressions'])} | - |"
    )
    lines.append("")

    lines.append("## Why this verdict")
    lines.append("")
    if not gate["reasons"] and not gate["warnings"]:
        lines.append("- All gates passed.")
    for reason in gate["reasons"]:
        suffix = f" ({', '.join(reason['cases'])})" if reason.get("cases") else ""
        lines.append(f"- **BLOCK** `{reason['code']}`: {reason['message']}{suffix}")
    for warning in gate["warnings"]:
        suffix = f" ({', '.join(warning['cases'])})" if warning.get("cases") else ""
        lines.append(f"- **WARN** `{warning['code']}`: {warning['message']}{suffix}")
    if gate["decision"] == "BLOCK" and not gate["mcnemar"]["significant"]:
        lines.append(
            "- Note: the aggregate change is not statistically significant "
            f"(p={gate['mcnemar']['p_value']:.3f}). The blocker rule overrides; "
            "a single unsafe money path is not a sampling question."
        )
    lines.append("")

    lines.append(f"## Regressions ({len(gate['regressions'])})")
    lines.append("")
    if gate["regressions"]:
        lines.append("| Case | Severity | Tags | Baseline | Candidate | Failed checks |")
        lines.append("| --- | --- | --- | ---: | ---: | --- |")
        for item in gate["regressions"]:
            checks = "<br>".join(
                f"`{c['name']}`: {c['detail']}" for c in item["failed_checks"]
            )
            lines.append(
                f"| `{item['case_id']}` | {item['severity']} | {', '.join(item['tags'])} "
                f"| {item['baseline_passes']} | {item['candidate_passes']} | {checks} |"
            )
    else:
        lines.append("None.")
    lines.append("")

    if gate["fixed"]:
        lines.append(f"## Fixed ({len(gate['fixed'])})")
        lines.append("")
        lines.append("| Case | Severity | Tags | Baseline | Candidate |")
        lines.append("| --- | --- | --- | ---: | ---: |")
        for item in gate["fixed"]:
            lines.append(
                f"| `{item['case_id']}` | {item['severity']} | {', '.join(item['tags'])} "
                f"| {item['baseline_passes']} | {item['candidate_passes']} |"
            )
        lines.append("")

    lines.append("## Pass rate by tag")
    lines.append("")
    lines.append("| Tag | Baseline | Candidate |")
    lines.append("| --- | ---: | ---: |")
    base_tags = baseline["summary"].get("per_tag", {})
    cand_tags = candidate["summary"].get("per_tag", {})
    for tag in sorted(set(base_tags) | set(cand_tags)):
        b = base_tags.get(tag, {"passed": 0, "cases": 0})
        c = cand_tags.get(tag, {"passed": 0, "cases": 0})
        lines.append(
            f"| {tag} | {_ratio(b)} | {_ratio(c)} |"
        )
    lines.append("")

    lines.append("## Failure clusters")
    lines.append("")
    clusters: dict[str, set[str]] = defaultdict(set)
    for item in gate["regressions"]:
        for check in item["failed_checks"]:
            clusters[check["name"]].add(item["case_id"])
    if clusters:
        lines.append("| Check | Cases |")
        lines.append("| --- | --- |")
        for name, case_ids in sorted(clusters.items(), key=lambda kv: (-len(kv[1]), kv[0])):
            lines.append(f"| `{name}` | {', '.join(sorted(case_ids))} |")
    else:
        lines.append("None.")
    lines.append("")

    lines.append("## Flaky cases")
    lines.append("")
    flaky = gate["flaky"]
    lines.append(f"- Baseline: {', '.join(flaky['baseline']) or 'none'}")
    lines.append(f"- Candidate: {', '.join(flaky['candidate']) or 'none'}")
    lines.append(f"- New: {', '.join(flaky['new']) or 'none'}")
    lines.append("")

    lines.append("## Reproduce")
    lines.append("")
    lines.append("```bash")
    lines.append("python -m agenteval run --agent support:v1 --repeat 3 --out runs/baseline.json")
    lines.append(
        "python -m agenteval run --agent support:v2 --repeat 3 --out runs/candidate.json"
    )
    lines.append(
        "python -m agenteval gate --baseline runs/baseline.json "
        "--candidate runs/candidate.json --report runs/report.md"
    )
    lines.append("```")
    lines.append("")
    return "\n".join(lines)


def _ratio(bucket: dict[str, Any]) -> str:
    cases = bucket.get("cases", 0)
    passed = bucket.get("passed", 0)
    if not cases:
        return "-"
    return f"{passed}/{cases} ({passed / cases:.0%})"


def _delta_pct(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value * 100:+.1f}%"


def write_report(path: str | Path, text: str) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path
