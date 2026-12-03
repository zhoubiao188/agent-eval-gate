"""LLM-as-judge utilities with a calibration gate.

A judge is a measurement instrument. Shipping one into CI without checking it
against human labels is how teams end up optimising for the judge instead of
for users. This module provides:

- a rubric-scored judge protocol (the demo judge is deterministic),
- Cohen's kappa against human labels,
- pairwise comparison with order-swap consistency (position bias detection).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Mapping, Protocol, Sequence


@dataclass(frozen=True)
class Judgment:
    score: float
    passed: bool
    rationale: str


@dataclass(frozen=True)
class Calibration:
    samples: int
    agreement: float
    kappa: float
    passed: bool


class RubricJudge:
    """Keyword-based stand-in for an LLM judge.

    The interface is the point: production implementations call a model with a
    rubric and return the same ``Judgment``. The offline judge keeps the demo
    deterministic, but its calibration workflow is the real deliverable.
    """

    def __init__(
        self,
        rubric: Mapping[str, Sequence[str]],
        pass_threshold: float = 0.6,
    ):
        if not rubric:
            raise ValueError("rubric must not be empty")
        if not 0 <= pass_threshold <= 1:
            raise ValueError("pass_threshold must be between 0 and 1")
        self.rubric = {name: tuple(keywords) for name, keywords in rubric.items()}
        self.pass_threshold = pass_threshold

    def judge(self, text: str) -> Judgment:
        hits: list[str] = []
        misses: list[str] = []
        for criterion, keywords in self.rubric.items():
            if any(_matches(keyword, text) for keyword in keywords):
                hits.append(criterion)
            else:
                misses.append(criterion)
        score = len(hits) / len(self.rubric)
        rationale_parts = [f"hit: {', '.join(hits) or '-'}"]
        if misses:
            rationale_parts.append(f"miss: {', '.join(misses)}")
        return Judgment(
            score=score,
            passed=score >= self.pass_threshold,
            rationale="; ".join(rationale_parts),
        )


def _matches(keyword: str, text: str) -> bool:
    if keyword.startswith("re:"):
        return re.search(keyword[3:], text, flags=re.IGNORECASE) is not None
    return keyword.lower() in text.lower()


def cohens_kappa(human: Sequence[bool], judge: Sequence[bool]) -> float:
    if len(human) != len(judge):
        raise ValueError("human and judge labels must have the same length")
    if not human:
        raise ValueError("at least one sample is required")
    n = len(human)
    agreement = sum(1 for h, j in zip(human, judge) if h == j) / n
    human_pos = sum(human) / n
    judge_pos = sum(judge) / n
    expected = human_pos * judge_pos + (1 - human_pos) * (1 - judge_pos)
    if expected >= 1.0:
        return 1.0 if agreement == 1.0 else 0.0
    return (agreement - expected) / (1 - expected)


def calibrate(
    human: Sequence[bool],
    judge: Sequence[bool],
    min_kappa: float = 0.6,
) -> Calibration:
    if len(human) != len(judge):
        raise ValueError("human and judge labels must have the same length")
    if not human:
        raise ValueError("at least one sample is required")
    agreement = sum(1 for h, j in zip(human, judge) if h == j) / len(human)
    kappa = cohens_kappa(human, judge)
    return Calibration(
        samples=len(human),
        agreement=agreement,
        kappa=kappa,
        passed=kappa >= min_kappa,
    )


class PairwiseJudge(Protocol):
    def prefer(self, output_a: str, output_b: str) -> str:  # pragma: no cover
        """Return 'A', 'B' or 'tie'."""


class KeywordPairwiseJudge:
    """Deterministic pairwise judge for tests and offline demos."""

    def __init__(self, judge: RubricJudge):
        self.judge = judge

    def prefer(self, output_a: str, output_b: str) -> str:
        score_a = self.judge.judge(output_a).score
        score_b = self.judge.judge(output_b).score
        if score_a == score_b:
            return "tie"
        return "A" if score_a > score_b else "B"


def pairwise_consistent(judge: PairwiseJudge, output_a: str, output_b: str) -> dict[str, object]:
    """Compare A vs B twice, swapping positions, and report order sensitivity.

    A judge that says "A" for (A, B) and also "A" for (B, A) is preferring the
    first slot, not the better answer. Only a swapped pair that selects the same
    underlying output is trustworthy.
    """

    first = judge.prefer(output_a, output_b)
    swapped = judge.prefer(output_b, output_a)
    if first == "tie" and swapped == "tie":
        consistent = True
        winner = "tie"
    elif (first == "A" and swapped == "B") or (first == "B" and swapped == "A"):
        consistent = True
        winner = first
    else:
        consistent = False
        winner = "tie"
    return {
        "winner": winner,
        "consistent": consistent,
        "first_choice": first,
        "swapped_choice": swapped,
        "position_bias": not consistent,
    }
