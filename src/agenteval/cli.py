"""Command line interface: run, gate, validate, demo."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from .dataset import dataset_stats, load_dataset, select_cases
from .demo_agent import SupportAgent
from .gate import GateConfig, GateError, evaluate_gate
from .report import render_report, write_report
from .runner import Runner, load_artifact, save_artifact


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="agenteval",
        description="Offline regression harness for tool-using LLM agents.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    validate = sub.add_parser("validate", help="validate a JSONL dataset")
    validate.add_argument("--dataset", default="datasets/support.jsonl")

    run = sub.add_parser("run", help="run a dataset against one agent profile")
    run.add_argument("--agent", default="support:v1", choices=["support:v1", "support:v2"])
    run.add_argument("--dataset", default="datasets/support.jsonl")
    run.add_argument("--repeat", type=int, default=1)
    run.add_argument("--max-workers", type=int, default=4)
    run.add_argument("--tags", nargs="*", default=None)
    run.add_argument("--exclude-tags", nargs="*", default=None)
    run.add_argument("--limit", type=int, default=None)
    run.add_argument("--shuffle-seed", type=int, default=None)
    run.add_argument("--out", default="runs/run.json")

    gate = sub.add_parser("gate", help="compare two run artefacts")
    gate.add_argument("--baseline", required=True)
    gate.add_argument("--candidate", required=True)
    gate.add_argument("--report", default="")
    gate.add_argument("--json-out", default="")
    gate.add_argument("--allow-regression", action="append", default=[])
    gate.add_argument("--allow-flaky", action="append", default=[])
    gate.add_argument("--min-pass-rate", type=float, default=0.85)
    gate.add_argument("--max-drop", type=float, default=0.02)
    gate.add_argument("--max-regressions", type=int, default=2)
    gate.add_argument("--max-blocker-regressions", type=int, default=0)
    gate.add_argument("--max-new-flaky", type=int, default=0)
    gate.add_argument("--max-cost-increase", type=float, default=0.10)
    gate.add_argument("--max-latency-increase", type=float, default=0.20)
    gate.add_argument("--require-significance", action="store_true")
    gate.add_argument("--allow-dataset-mismatch", action="store_true")

    demo = sub.add_parser("demo", help="run the full v1 -> v2 regression story")
    demo.add_argument("--dataset", default="datasets/support.jsonl")
    demo.add_argument("--repeat", type=int, default=3)
    demo.add_argument("--out-dir", default="runs")
    demo.add_argument("--report", default="runs/report.md")
    demo.add_argument("--enforce", action="store_true", help="exit 2 when the gate blocks")

    args = parser.parse_args(argv)
    if args.command == "validate":
        return _cmd_validate(args)
    if args.command == "run":
        return _cmd_run(args)
    if args.command == "gate":
        return _cmd_gate(args)
    if args.command == "demo":
        return _cmd_demo(args)
    return 1


def _cmd_validate(args: argparse.Namespace) -> int:
    cases = load_dataset(args.dataset)
    stats = dataset_stats(cases)
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    cases = load_dataset(args.dataset)
    cases = select_cases(
        cases,
        tags=args.tags,
        exclude_tags=args.exclude_tags,
        limit=args.limit,
        shuffle_seed=args.shuffle_seed,
    )
    agent = SupportAgent(profile=args.agent.split(":", 1)[1])
    runner = Runner(agent=agent, repeat=args.repeat, max_workers=args.max_workers)
    artifact = runner.run(cases, dataset_path=args.dataset)
    save_artifact(args.out, artifact)
    by_case: dict[str, list[bool]] = {}
    for record in artifact["records"]:
        by_case.setdefault(record["case_id"], []).append(record["passed"])
    failed_cases = [case_id for case_id, results in by_case.items() if not all(results)]
    print(
        json.dumps(
            {
                "run_id": artifact["run_id"],
                "agent": artifact["agent"],
                "cases": artifact["summary"]["cases"],
                "pass_rate": round(artifact["summary"]["pass_rate"], 4),
                "weighted_pass_rate": round(
                    artifact["summary"]["weighted_pass_rate"], 4
                ),
                "pass_at_k": {
                    key: round(value, 4)
                    for key, value in artifact["summary"]["pass_at_k"].items()
                },
                "failed_cases": failed_cases,
                "artifact": str(args.out),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def _cmd_gate(args: argparse.Namespace) -> int:
    baseline = load_artifact(args.baseline)
    candidate = load_artifact(args.candidate)
    config = GateConfig(
        min_pass_rate=args.min_pass_rate,
        max_pass_rate_drop=args.max_drop,
        max_blocker_regressions=args.max_blocker_regressions,
        max_regressions=args.max_regressions,
        max_new_flaky=args.max_new_flaky,
        max_cost_increase=args.max_cost_increase,
        max_p95_latency_increase=args.max_latency_increase,
        require_significance_for_drop=args.require_significance,
        allow_regressions=tuple(args.allow_regression),
        allow_flaky=tuple(args.allow_flaky),
        allow_dataset_mismatch=args.allow_dataset_mismatch,
    )
    try:
        result = evaluate_gate(baseline, candidate, config)
    except GateError as exc:
        print(f"gate error: {exc}", file=sys.stderr)
        return 2

    report = render_report(baseline, candidate, result)
    if args.report:
        write_report(args.report, report)
    else:
        print(report)
    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    print(
        f"gate decision: {result['decision']} "
        f"(regressions={len(result['regressions'])}, "
        f"blocker={len(result['blocker_regressions'])}, "
        f"mcnemar_p={result['mcnemar']['p_value']:.3f})"
    )
    return 2 if result["decision"] == "BLOCK" else 0


def _cmd_demo(args: argparse.Namespace) -> int:
    cases = load_dataset(args.dataset)
    out_dir = Path(args.out_dir)
    baseline_artifact = Runner(
        agent=SupportAgent("v1"), repeat=args.repeat, max_workers=4
    ).run(cases, dataset_path=args.dataset)
    candidate_artifact = Runner(
        agent=SupportAgent("v2"), repeat=args.repeat, max_workers=4
    ).run(cases, dataset_path=args.dataset)
    save_artifact(out_dir / "baseline.json", baseline_artifact)
    save_artifact(out_dir / "candidate.json", candidate_artifact)
    result = evaluate_gate(baseline_artifact, candidate_artifact, GateConfig())
    report = render_report(baseline_artifact, candidate_artifact, result)
    write_report(args.report, report)
    print(report)
    print(f"artefacts: {out_dir / 'baseline.json'}, {out_dir / 'candidate.json'}")
    if args.enforce and result["decision"] == "BLOCK":
        return 2
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
