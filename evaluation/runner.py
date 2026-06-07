"""CLI runner for the evaluation layer.

Example:
    python -m evaluation.runner --demo
    python -m evaluation.runner --from-artifacts --run-id 2026-05-30
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

from agent.llm import build_provider

from evaluation.artifact_loader import load_evaluation_artifacts
from evaluation.judge import BaseJudge, LLMJudge, RuleBasedJudge
from evaluation.report_exporter import EvaluationReportExporter
from evaluation.schemas import (
    AgentTrajectory,
    EvalRunSummary,
    GeneratedReport,
    NewsItem,
)


class EvaluationRunner:
    def __init__(
        self,
        *,
        judge: Optional[BaseJudge] = None,
        dataset_root: str = "datasets/eval_cases",
        output_root: str = "outputs/eval_runs",
    ) -> None:
        self.judge = judge or RuleBasedJudge()
        self.dataset_root = Path(dataset_root)
        self.exporter = EvaluationReportExporter(output_root=output_root)

    def run_demo(self) -> EvalRunSummary:
        run_id = f"eval-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}"
        news_items = self._load_news_items()
        reports = self._load_reports()
        trajectories = self._load_trajectories()
        return self._run_objects(
            run_id=run_id,
            news_items=news_items,
            reports=reports,
            trajectories=trajectories,
        )

    def run_from_artifacts(
        self,
        *,
        artifacts_root: str,
        run_id: str,
        max_candidate_items: int = 40,
    ) -> EvalRunSummary:
        loaded = load_evaluation_artifacts(
            artifacts_root=artifacts_root,
            run_id=run_id,
            max_candidate_items=max_candidate_items,
        )
        summary = self._run_objects(
            run_id=f"eval-artifacts-{run_id}-{datetime.now(timezone.utc).strftime('%H%M%S')}",
            news_items=loaded.news_items,
            reports=loaded.reports,
            trajectories=loaded.trajectories,
        )
        output_paths = dict(summary.output_paths)
        output_paths.update({f"source_{k}": v for k, v in loaded.loaded_paths.items()})
        if loaded.missing_paths:
            output_paths["missing_artifacts"] = ";".join(loaded.missing_paths)
        summary = summary.model_copy(update={"output_paths": output_paths})
        self.exporter.export(summary)
        return summary

    def _run_objects(
        self,
        *,
        run_id: str,
        news_items: List[NewsItem],
        reports: List[GeneratedReport],
        trajectories: List[AgentTrajectory],
    ) -> EvalRunSummary:
        started_at = _utc_now()
        candidate_results = sorted(
            [self.judge.evaluate_candidate(item) for item in news_items],
            key=lambda result: result.overall_score,
            reverse=True,
        )
        report_results = [self.judge.evaluate_report(report) for report in reports]
        trajectory_results = [
            self.judge.evaluate_trajectory(trajectory) for trajectory in trajectories
        ]

        component_scores: List[float] = []
        if candidate_results:
            component_scores.append(sum(r.overall_score for r in candidate_results) / len(candidate_results))
        if report_results:
            component_scores.append(sum(r.overall_score for r in report_results) / len(report_results))
        if trajectory_results:
            component_scores.append(sum(r.overall_score for r in trajectory_results) / len(trajectory_results))
        overall = round(sum(component_scores) / len(component_scores), 2) if component_scores else 0.0

        summary = EvalRunSummary(
            run_id=run_id,
            started_at=started_at,
            finished_at=_utc_now(),
            judge_name=self.judge.name,
            candidate_results=candidate_results,
            report_results=report_results,
            trajectory_results=trajectory_results,
            top_candidate_items=[r.item_id for r in candidate_results[:5]],
            overall_score=overall,
        )
        json_path, md_path = self.exporter.export(summary)
        return summary.model_copy(
            update={"output_paths": {"summary_json": json_path, "markdown_report": md_path}}
        )

    def _load_news_items(self) -> List[NewsItem]:
        return [
            NewsItem.model_validate(item)
            for item in _read_json(self.dataset_root / "sample_news_items.json")
        ]

    def _load_reports(self) -> List[GeneratedReport]:
        return [
            GeneratedReport.model_validate(item)
            for item in _read_json(self.dataset_root / "sample_reports.json")
        ]

    def _load_trajectories(self) -> List[AgentTrajectory]:
        return [
            AgentTrajectory.model_validate(item)
            for item in _read_json(self.dataset_root / "sample_trajectories.json")
        ]


def build_judge(args: argparse.Namespace) -> BaseJudge:
    if args.judge == "rule":
        return RuleBasedJudge()
    provider = None
    if args.provider:
        provider = build_provider(args.provider, model=args.model)
    return LLMJudge(provider=provider)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run rubric-based AI daily evaluation.")
    parser.add_argument("--demo", action="store_true", help="run the bundled demo eval cases")
    parser.add_argument("--from-artifacts", action="store_true", help="evaluate a stored pipeline run from artifacts/")
    parser.add_argument("--run-id", default=None, help="date-style artifact id, e.g. 2026-05-30")
    parser.add_argument("--artifacts-root", default="artifacts")
    parser.add_argument("--max-candidate-items", type=int, default=40)
    parser.add_argument("--judge", choices=["rule", "llm"], default="rule")
    parser.add_argument("--provider", default=None, help="optional LLM provider for --judge llm")
    parser.add_argument("--model", default=None, help="optional model id for the LLM provider")
    parser.add_argument("--dataset-root", default="datasets/eval_cases")
    parser.add_argument("--output-root", default="outputs/eval_runs")
    args = parser.parse_args(argv)

    if not args.demo and not args.from_artifacts:
        parser.error("Choose --demo or --from-artifacts.")
    if args.demo and args.from_artifacts:
        parser.error("--demo and --from-artifacts are mutually exclusive.")
    if args.from_artifacts and not args.run_id:
        parser.error("--from-artifacts requires --run-id.")

    runner = EvaluationRunner(
        judge=build_judge(args),
        dataset_root=args.dataset_root,
        output_root=args.output_root,
    )
    if args.from_artifacts:
        summary = runner.run_from_artifacts(
            artifacts_root=args.artifacts_root,
            run_id=args.run_id,
            max_candidate_items=args.max_candidate_items,
        )
    else:
        summary = runner.run_demo()
    print(json.dumps(summary.model_dump(mode="json"), ensure_ascii=False, indent=2))
    return 0


def _read_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


if __name__ == "__main__":
    raise SystemExit(main())
