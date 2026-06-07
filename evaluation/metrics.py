"""Small deterministic metric helpers for rubric scores."""

from __future__ import annotations

from typing import Any, Mapping

from evaluation.rubrics import RubricDimension


def clamp_score(value: float) -> int:
    return max(1, min(10, int(round(value))))


def weighted_average(scores: Mapping[str, Any], rubric: Mapping[str, RubricDimension]) -> float:
    total_weight = 0.0
    weighted = 0.0
    for name, dim in rubric.items():
        if name not in scores:
            continue
        weighted += float(scores[name]) * dim.weight
        total_weight += dim.weight
    if total_weight == 0:
        return 0.0
    return round(weighted / total_weight, 2)


def candidate_decision(overall_score: float) -> str:
    if overall_score >= 7.2:
        return "keep"
    if overall_score >= 5.8:
        return "watch"
    return "drop"
