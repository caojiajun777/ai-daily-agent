"""Lightweight trajectory logger for demo and future pipeline integration."""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional

from evaluation.schemas import AgentStep, AgentTrajectory


class TrajectoryLogger:
    """Collects AgentStep records and can persist them as JSON."""

    def __init__(self, trajectory_id: str, *, run_id: str = "", task: str = "daily_report_generation") -> None:
        self.trajectory_id = trajectory_id
        self.run_id = run_id or trajectory_id
        self.task = task
        self._steps: List[AgentStep] = []

    def log_step(
        self,
        step_name: str,
        *,
        input: Optional[Dict[str, Any]] = None,
        output: Optional[Dict[str, Any]] = None,
        decision: str = "",
        rationale: str = "",
        model_name: str = "",
        latency_ms: Optional[int] = None,
        cost_estimate: Optional[float] = None,
        error: Optional[str] = None,
    ) -> AgentStep:
        step = AgentStep(
            step_name=step_name,
            input=input or {},
            output=output or {},
            decision=decision,
            rationale=rationale,
            model_name=model_name,
            latency_ms=latency_ms,
            cost_estimate=cost_estimate,
            error=error,
        )
        self._steps.append(step)
        return step

    def to_trajectory(
        self,
        *,
        raw_item_ids: Optional[List[str]] = None,
        kept_item_ids: Optional[List[str]] = None,
        filtered_item_ids: Optional[List[str]] = None,
        generated_versions: int = 1,
        final_decision: str = "",
        accepted_report_id: str = "",
    ) -> AgentTrajectory:
        return AgentTrajectory(
            trajectory_id=self.trajectory_id,
            run_id=self.run_id,
            task=self.task,
            raw_item_ids=raw_item_ids or [],
            kept_item_ids=kept_item_ids or [],
            filtered_item_ids=filtered_item_ids or [],
            generated_versions=generated_versions,
            final_decision=final_decision,
            accepted_report_id=accepted_report_id,
            steps=list(self._steps),
        )

    def write_json(self, path: str, trajectory: AgentTrajectory) -> str:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(trajectory.model_dump(mode="json"), f, ensure_ascii=False, indent=2)
        return path
