from __future__ import annotations

import pytest
from pydantic import ValidationError

from evaluation.schemas import (
    AgentStep,
    AgentTrajectory,
    CandidateEvaluationResult,
    CandidateScoreSet,
    NewsItem,
)
from evaluation.trajectory import TrajectoryLogger


def test_news_item_schema_accepts_demo_shape():
    item = NewsItem(
        item_id="n1",
        title="New agent benchmark paper",
        source_reliability="high",
        target_audience=["researcher", "developer"],
    )
    assert item.item_id == "n1"
    assert item.source_reliability == "high"


def test_candidate_scores_are_bounded():
    with pytest.raises(ValidationError):
        CandidateScoreSet(
            impact=11,
            novelty=7,
            urgency=6,
            audience_relevance=8,
            technical_depth=7,
            source_reliability=9,
            coverage_value=8,
        )


def test_candidate_result_uses_keep_watch_drop_decision():
    result = CandidateEvaluationResult(
        item_id="n1",
        scores=CandidateScoreSet(
            impact=8,
            novelty=7,
            urgency=6,
            audience_relevance=8,
            technical_depth=7,
            source_reliability=9,
            coverage_value=8,
        ),
        overall_score=7.6,
        rationale="strong candidate",
        decision="keep",
    )
    assert result.decision == "keep"


def test_trajectory_logger_builds_agent_trajectory():
    logger = TrajectoryLogger("traj-1", run_id="run-1")
    step = logger.log_step(
        "Research",
        input={"sources": ["rss"]},
        output={"raw_item_ids": ["n1"]},
        decision="continue",
        rationale="one candidate found",
    )
    trajectory = logger.to_trajectory(
        raw_item_ids=["n1"],
        kept_item_ids=["n1"],
        generated_versions=1,
        final_decision="accept",
    )
    assert isinstance(step, AgentStep)
    assert isinstance(trajectory, AgentTrajectory)
    assert trajectory.steps[0].rationale == "one candidate found"
