"""Export evaluation run summaries to JSON and Markdown."""

from __future__ import annotations

import json
import os
from typing import Tuple

from evaluation.schemas import EvalRunSummary


class EvaluationReportExporter:
    def __init__(self, output_root: str = "outputs/eval_runs") -> None:
        self.output_root = output_root

    def export(self, summary: EvalRunSummary) -> Tuple[str, str]:
        run_dir = os.path.join(self.output_root, summary.run_id)
        os.makedirs(run_dir, exist_ok=True)
        json_path = os.path.join(run_dir, "summary.json")
        md_path = os.path.join(run_dir, "evaluation_report.md")

        output_paths = dict(summary.output_paths)
        output_paths.update({"summary_json": json_path, "markdown_report": md_path})
        summary = summary.model_copy(update={"output_paths": output_paths})
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(summary.model_dump(mode="json"), f, ensure_ascii=False, indent=2)
        with open(md_path, "w", encoding="utf-8") as f:
            f.write(render_markdown(summary))
        return json_path, md_path


def render_markdown(summary: EvalRunSummary) -> str:
    lines = [
        "# Evaluation Report",
        "",
        f"- Evaluation Run ID: `{summary.run_id}`",
        f"- Started At: `{summary.started_at}`",
        f"- Finished At: `{summary.finished_at}`",
        f"- Judge: `{summary.judge_name}`",
        f"- Overall Score: **{summary.overall_score:.2f}/10**",
        "",
        "## Overall Result",
        "",
        _overall_sentence(summary.overall_score),
        "",
        "## Top Candidate Items",
        "",
    ]
    ranked = sorted(summary.candidate_results, key=lambda r: r.overall_score, reverse=True)
    for idx, result in enumerate(ranked[:5], start=1):
        lines.append(
            f"{idx}. `{result.item_id}` - {result.overall_score:.2f}/10 "
            f"({result.decision}) - {result.rationale}"
        )
    if not ranked:
        lines.append("No candidate items were evaluated.")

    lines.extend(["", "## Report Quality Score", ""])
    for result in summary.report_results:
        lines.append(f"- `{result.report_id}`: **{result.overall_score:.2f}/10**")
        if result.strengths:
            lines.append(f"  - Strengths: {'; '.join(result.strengths)}")
        if result.weaknesses:
            lines.append(f"  - Weaknesses: {'; '.join(result.weaknesses)}")
        if result.revision_suggestions:
            lines.append(f"  - Revision suggestions: {'; '.join(result.revision_suggestions)}")
    if not summary.report_results:
        lines.append("No generated reports were evaluated.")

    lines.extend(["", "## Trajectory Evaluation", ""])
    for result in summary.trajectory_results:
        lines.append(f"- `{result.trajectory_id}`: **{result.overall_score:.2f}/10**")
        if result.rationale:
            lines.append(f"  - Rationale: {result.rationale}")
        if result.strengths:
            lines.append(f"  - Strengths: {'; '.join(result.strengths)}")
        if result.weaknesses:
            lines.append(f"  - Weaknesses: {'; '.join(result.weaknesses)}")
    if not summary.trajectory_results:
        lines.append("No trajectories were evaluated.")

    failure_modes = [
        mode
        for trajectory in summary.trajectory_results
        for mode in trajectory.failure_modes
    ]
    lines.extend(["", "## Failure Modes", ""])
    if failure_modes:
        for mode in sorted(set(failure_modes)):
            lines.append(f"- {mode}")
    else:
        lines.append("- No major trajectory failure modes detected in this demo run.")

    suggestions = [
        suggestion
        for report in summary.report_results
        for suggestion in report.revision_suggestions
    ]
    lines.extend(["", "## Revision Suggestions", ""])
    if suggestions:
        for suggestion in suggestions:
            lines.append(f"- {suggestion}")
    else:
        lines.append("- No high-priority revision suggestions.")
    lines.append("")
    return "\n".join(lines)


def _overall_sentence(score: float) -> str:
    if score >= 8:
        return "The run is strong enough for portfolio demonstration and shows clear evaluation traceability."
    if score >= 6.5:
        return "The run is usable, with visible evaluation logic and a few areas to improve."
    return "The run needs more evidence, clearer decisions, or stronger report quality before demonstration."
