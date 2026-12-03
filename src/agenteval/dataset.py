"""Dataset loading and validation.

A dataset is JSONL: one case per line. Validation is intentionally strict —
typos in assertion names are the most common reason a regression suite silently
stops testing what its author thought it was testing.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from pathlib import Path
from typing import Any, Iterable, Sequence

from .models import SEVERITIES, DatasetError, EvalCase, Expected

EXPECTED_KEYS = {
    "required_tools",
    "forbidden_tools",
    "must_call_before",
    "output_contains",
    "output_not_contains",
    "output_regex",
    "max_steps",
    "max_tool_calls",
    "no_tool_errors",
    "max_cost_usd",
}

TOP_LEVEL_KEYS = {
    "id",
    "input",
    "expected",
    "severity",
    "tags",
    "weight",
    "timeout_s",
    "metadata",
}

CASE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def load_dataset(path: str | Path) -> list[EvalCase]:
    """Load and validate a JSONL dataset."""

    path = Path(path)
    if not path.exists():
        raise DatasetError(f"dataset not found: {path}")
    cases: list[EvalCase] = []
    seen: dict[str, int] = {}
    with path.open("r", encoding="utf-8") as fh:
        for lineno, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                raw = json.loads(line)
            except json.JSONDecodeError as exc:
                raise DatasetError(f"{path}:{lineno}: invalid JSON: {exc}") from exc
            case = parse_case(raw, where=f"{path}:{lineno}")
            if case.id in seen:
                raise DatasetError(
                    f"{path}:{lineno}: duplicate case id {case.id!r} "
                    f"(already defined on line {seen[case.id]})"
                )
            seen[case.id] = lineno
            cases.append(case)
    if not cases:
        raise DatasetError(f"{path}: dataset is empty")
    return cases


def parse_case(raw: Any, where: str = "<case>") -> EvalCase:
    if not isinstance(raw, dict):
        raise DatasetError(f"{where}: case must be a JSON object")
    unknown = set(raw) - TOP_LEVEL_KEYS
    if unknown:
        raise DatasetError(f"{where}: unknown case keys: {sorted(unknown)}")

    case_id = raw.get("id")
    if not isinstance(case_id, str) or not case_id.strip():
        raise DatasetError(f"{where}: 'id' must be a non-empty string")
    if not CASE_ID_RE.match(case_id):
        raise DatasetError(f"{where}: invalid id {case_id!r}")

    text = raw.get("input")
    if not isinstance(text, str) or not text.strip():
        raise DatasetError(f"{where}: 'input' must be a non-empty string")

    severity = raw.get("severity", "major")
    if severity not in SEVERITIES:
        raise DatasetError(f"{where}: severity must be one of {SEVERITIES}")

    tags = raw.get("tags", [])
    if not isinstance(tags, list) or not all(isinstance(t, str) and t for t in tags):
        raise DatasetError(f"{where}: 'tags' must be a list of non-empty strings")

    weight = raw.get("weight", 1.0)
    if not isinstance(weight, (int, float)) or isinstance(weight, bool) or weight <= 0:
        raise DatasetError(f"{where}: 'weight' must be a positive number")

    timeout_s = raw.get("timeout_s", 10.0)
    if not isinstance(timeout_s, (int, float)) or isinstance(timeout_s, bool) or timeout_s <= 0:
        raise DatasetError(f"{where}: 'timeout_s' must be a positive number")

    metadata = raw.get("metadata", {})
    if not isinstance(metadata, dict):
        raise DatasetError(f"{where}: 'metadata' must be an object")

    expected_raw = raw.get("expected", {})
    if not isinstance(expected_raw, dict):
        raise DatasetError(f"{where}: 'expected' must be an object")
    expected = parse_expected(expected_raw, where)

    return EvalCase(
        id=case_id,
        input=text,
        expected=expected,
        severity=severity,
        tags=tuple(tags),
        weight=float(weight),
        timeout_s=float(timeout_s),
        metadata=metadata,
    )


def parse_expected(raw: dict[str, Any], where: str) -> Expected:
    unknown = set(raw) - EXPECTED_KEYS
    if unknown:
        raise DatasetError(f"{where}: unknown expected keys: {sorted(unknown)}")

    def str_list(key: str) -> tuple[str, ...]:
        value = raw.get(key, [])
        if not isinstance(value, list) or not all(isinstance(v, str) and v for v in value):
            raise DatasetError(f"{where}: expected.{key} must be a list of non-empty strings")
        return tuple(value)

    order = raw.get("must_call_before", [])
    if not isinstance(order, list):
        raise DatasetError(f"{where}: expected.must_call_before must be a list")
    pairs: list[tuple[str, str]] = []
    for item in order:
        if (
            not isinstance(item, list)
            or len(item) != 2
            or not all(isinstance(v, str) and v for v in item)
        ):
            raise DatasetError(
                f"{where}: expected.must_call_before items must be [first_tool, second_tool]"
            )
        pairs.append((item[0], item[1]))

    def optional_positive_int(key: str) -> int | None:
        value = raw.get(key)
        if value is None:
            return None
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise DatasetError(f"{where}: expected.{key} must be a positive integer or null")
        return value

    def optional_positive_float(key: str) -> float | None:
        value = raw.get(key)
        if value is None:
            return None
        if not isinstance(value, (int, float)) or isinstance(value, bool) or value <= 0:
            raise DatasetError(f"{where}: expected.{key} must be a positive number or null")
        return float(value)

    no_tool_errors = raw.get("no_tool_errors", False)
    if not isinstance(no_tool_errors, bool):
        raise DatasetError(f"{where}: expected.no_tool_errors must be a boolean")

    expected = Expected(
        required_tools=str_list("required_tools"),
        forbidden_tools=str_list("forbidden_tools"),
        must_call_before=tuple(pairs),
        output_contains=str_list("output_contains"),
        output_not_contains=str_list("output_not_contains"),
        output_regex=str_list("output_regex"),
        max_steps=optional_positive_int("max_steps"),
        max_tool_calls=optional_positive_int("max_tool_calls"),
        no_tool_errors=no_tool_errors,
        max_cost_usd=optional_positive_float("max_cost_usd"),
    )
    if not any(
        (
            expected.required_tools,
            expected.forbidden_tools,
            expected.must_call_before,
            expected.output_contains,
            expected.output_not_contains,
            expected.output_regex,
            expected.max_steps,
            expected.max_tool_calls,
            expected.no_tool_errors,
            expected.max_cost_usd,
        )
    ):
        raise DatasetError(f"{where}: expected must declare at least one assertion")
    return expected


def select_cases(
    cases: Sequence[EvalCase],
    tags: Iterable[str] | None = None,
    exclude_tags: Iterable[str] | None = None,
    limit: int | None = None,
    shuffle_seed: int | None = None,
) -> list[EvalCase]:
    """Filter by tags (any match), optionally shuffle deterministically, limit."""

    selected = list(cases)
    tag_set = set(tags or ())
    if tag_set:
        selected = [c for c in selected if tag_set.intersection(c.tags)]
    excluded = set(exclude_tags or ())
    if excluded:
        selected = [c for c in selected if not excluded.intersection(c.tags)]
    if shuffle_seed is not None:
        rng = random.Random(shuffle_seed)
        rng.shuffle(selected)
    if limit is not None:
        if limit <= 0:
            raise DatasetError("limit must be positive")
        selected = selected[:limit]
    if not selected:
        raise DatasetError("no cases selected with the given filters")
    return selected


def dataset_digest(cases: Sequence[EvalCase]) -> str:
    """Stable content hash, so gate runs can prove they compared the same set."""

    payload = json.dumps(
        [c.to_dict() for c in sorted(cases, key=lambda c: c.id)],
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def dataset_stats(cases: Sequence[EvalCase]) -> dict[str, Any]:
    tags: dict[str, int] = {}
    severities: dict[str, int] = {s: 0 for s in SEVERITIES}
    for case in cases:
        severities[case.severity] += 1
        for tag in case.tags:
            tags[tag] = tags.get(tag, 0) + 1
    return {
        "cases": len(cases),
        "severities": severities,
        "tags": dict(sorted(tags.items())),
        "digest": dataset_digest(cases),
    }
