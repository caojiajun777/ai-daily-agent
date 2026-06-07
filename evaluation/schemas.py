"""Pydantic schemas for rubric-based evaluation artifacts."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


Decision = Literal["keep", "watch", "drop"]


class NewsItem(BaseModel):
    """One candidate AI news item before editorial selection."""

    item_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    url: str = ""
    source: str = ""
    source_type: str = "unknown"
    published_at: str = ""
    summary: str = ""
    content_type: str = "tech_media"
    source_reliability: Literal["low", "medium", "high"] = "medium"
    target_audience: List[str] = Field(default_factory=list)
    tags: List[str] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)


class GeneratedReport(BaseModel):
    """A generated daily report to be evaluated."""

    report_id: str = Field(min_length=1)
    title: str = ""
    date: str = ""
    content: str = Field(min_length=1)
    source_item_ids: List[str] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)


class CandidateScoreSet(BaseModel):
    impact: int = Field(ge=1, le=10)
    novelty: int = Field(ge=1, le=10)
    urgency: int = Field(ge=1, le=10)
    audience_relevance: int = Field(ge=1, le=10)
    technical_depth: int = Field(ge=1, le=10)
    source_reliability: int = Field(ge=1, le=10)
    coverage_value: int = Field(ge=1, le=10)


class ReportScoreSet(BaseModel):
    factuality: int = Field(ge=1, le=10)
    information_density: int = Field(ge=1, le=10)
    structure: int = Field(ge=1, le=10)
    readability: int = Field(ge=1, le=10)
    actionability: int = Field(ge=1, le=10)
    platform_fit: int = Field(ge=1, le=10)
    risk_control: int = Field(ge=1, le=10)


class TrajectoryScoreSet(BaseModel):
    task_completion: int = Field(ge=1, le=10)
    decision_traceability: int = Field(ge=1, le=10)
    evidence_usage: int = Field(ge=1, le=10)
    ranking_consistency: int = Field(ge=1, le=10)
    self_correction: int = Field(ge=1, le=10)


class CandidateEvaluationResult(BaseModel):
    item_id: str
    scores: CandidateScoreSet
    overall_score: float = Field(ge=1, le=10)
    rationale: str
    decision: Decision
    judge_name: str = "rule_based"
    evaluated_at: str = Field(default_factory=utc_now_iso)


class ReportEvaluationResult(BaseModel):
    report_id: str
    scores: ReportScoreSet
    overall_score: float = Field(ge=1, le=10)
    strengths: List[str] = Field(default_factory=list)
    weaknesses: List[str] = Field(default_factory=list)
    revision_suggestions: List[str] = Field(default_factory=list)
    judge_name: str = "rule_based"
    evaluated_at: str = Field(default_factory=utc_now_iso)


class AgentStep(BaseModel):
    step_name: str = Field(min_length=1)
    input: Dict[str, Any] = Field(default_factory=dict)
    output: Dict[str, Any] = Field(default_factory=dict)
    decision: str = ""
    rationale: str = ""
    timestamp: str = Field(default_factory=utc_now_iso)
    model_name: str = ""
    latency_ms: Optional[int] = None
    cost_estimate: Optional[float] = None
    error: Optional[str] = None


class AgentTrajectory(BaseModel):
    trajectory_id: str = Field(min_length=1)
    run_id: str = ""
    task: str = "daily_report_generation"
    raw_item_ids: List[str] = Field(default_factory=list)
    kept_item_ids: List[str] = Field(default_factory=list)
    filtered_item_ids: List[str] = Field(default_factory=list)
    generated_versions: int = Field(default=1, ge=0)
    final_decision: str = ""
    accepted_report_id: str = ""
    steps: List[AgentStep] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)


class TrajectoryEvaluationResult(BaseModel):
    trajectory_id: str
    scores: TrajectoryScoreSet
    overall_score: float = Field(ge=1, le=10)
    failure_modes: List[str] = Field(default_factory=list)
    strengths: List[str] = Field(default_factory=list)
    weaknesses: List[str] = Field(default_factory=list)
    rationale: str = ""
    judge_name: str = "rule_based"
    evaluated_at: str = Field(default_factory=utc_now_iso)


class EvalRunSummary(BaseModel):
    run_id: str
    started_at: str
    finished_at: str
    judge_name: str
    candidate_results: List[CandidateEvaluationResult] = Field(default_factory=list)
    report_results: List[ReportEvaluationResult] = Field(default_factory=list)
    trajectory_results: List[TrajectoryEvaluationResult] = Field(default_factory=list)
    top_candidate_items: List[str] = Field(default_factory=list)
    overall_score: float = Field(ge=0, le=10)
    output_paths: Dict[str, str] = Field(default_factory=dict)
