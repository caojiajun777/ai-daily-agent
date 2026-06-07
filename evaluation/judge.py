"""Judge implementations for rubric-based evaluation."""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

from agent.llm import LLMMessage, LLMProvider

from evaluation.metrics import candidate_decision, clamp_score, weighted_average
from evaluation.rubrics import CANDIDATE_RUBRIC, REPORT_RUBRIC, RUBRICS, TRAJECTORY_RUBRIC
from evaluation.schemas import (
    AgentTrajectory,
    CandidateEvaluationResult,
    CandidateScoreSet,
    GeneratedReport,
    NewsItem,
    ReportEvaluationResult,
    ReportScoreSet,
    TrajectoryEvaluationResult,
    TrajectoryScoreSet,
)


class BaseJudge(ABC):
    name = "base"

    @abstractmethod
    def evaluate_candidate(self, item: NewsItem) -> CandidateEvaluationResult:
        raise NotImplementedError

    @abstractmethod
    def evaluate_report(self, report: GeneratedReport) -> ReportEvaluationResult:
        raise NotImplementedError

    @abstractmethod
    def evaluate_trajectory(self, trajectory: AgentTrajectory) -> TrajectoryEvaluationResult:
        raise NotImplementedError


class RuleBasedJudge(BaseJudge):
    """Offline judge that uses simple transparent rules for portfolio demos."""

    name = "rule_based"

    def evaluate_candidate(self, item: NewsItem) -> CandidateEvaluationResult:
        text = _norm(" ".join([item.title, item.summary, item.content_type, " ".join(item.tags)]))
        upstream_score = _upstream_score(item)
        source_reliability = _source_reliability_score(item)
        technical_depth = _technical_depth_score(item, text)
        impact = _keyword_score(
            text,
            [
                "frontier", "benchmark", "model", "agent", "pricing", "regulation", "safety", "open-source",
                "模型", "智能体", "定价", "降价", "评测", "开源", "推理", "安全", "融资",
            ],
            base=4,
        )
        novelty = _keyword_score(
            text,
            ["new", "release", "launch", "first", "novel", "open-source", "paper", "benchmark", "发布", "新增", "开源"],
            base=4,
        )
        urgency = _keyword_score(
            text,
            ["today", "breaking", "release", "launch", "policy", "pricing", "safety", "incident", "发布", "定价", "安全"],
            base=4,
        )
        content_type_boost = _content_type_boost(item.content_type)
        impact = clamp_score(max(impact, upstream_score, impact + content_type_boost))
        novelty = clamp_score(max(novelty, 4 + content_type_boost))
        urgency = clamp_score(max(urgency, 4 + content_type_boost))
        audience_relevance = clamp_score(
            5
            + len(set(item.target_audience))
            + _contains_any(text, ["developer", "researcher", "product", "founder", "开发者", "团队", "企业"])
            + content_type_boost
        )
        coverage_value = clamp_score(
            0.30 * impact
            + 0.18 * novelty
            + 0.16 * audience_relevance
            + 0.16 * technical_depth
            + 0.20 * source_reliability
        )

        scores = CandidateScoreSet(
            impact=impact,
            novelty=novelty,
            urgency=urgency,
            audience_relevance=audience_relevance,
            technical_depth=technical_depth,
            source_reliability=source_reliability,
            coverage_value=coverage_value,
        )
        overall = weighted_average(scores.model_dump(), CANDIDATE_RUBRIC)
        decision = candidate_decision(overall)
        rationale = (
            f"{decision}: source={item.source_reliability}, content_type={item.content_type}, "
            f"impact={impact}, technical_depth={technical_depth}, coverage_value={coverage_value}."
        )
        return CandidateEvaluationResult(
            item_id=item.item_id,
            scores=scores,
            overall_score=overall,
            rationale=rationale,
            decision=decision,  # type: ignore[arg-type]
            judge_name=self.name,
        )

    def evaluate_report(self, report: GeneratedReport) -> ReportEvaluationResult:
        content = report.content
        lower = _norm(content)
        url_count = len(re.findall(r"https?://", content))
        heading_count = len(re.findall(r"(?m)^#{1,3}\s+", content))
        bullet_count = len(re.findall(r"(?m)^\s*[-*]\s+", content))
        word_count = len(re.findall(r"\w+", content))
        hype_hits = sum(1 for w in ["guaranteed", "revolutionary", "agi solved", "完全颠覆", "必然"] if w in lower)
        caveat_hits = sum(1 for w in ["reported", "according to", "source", "benchmark", "paper", "official", "watch"] if w in lower)

        factuality = clamp_score(5 + min(url_count, 2) + min(len(report.source_item_ids), 3) - hype_hits)
        information_density = clamp_score(4 + min(word_count / 120, 4) + min(bullet_count, 2))
        structure = clamp_score(4 + min(heading_count * 2, 5) + (1 if bullet_count else 0))
        readability = clamp_score(7 if 120 <= word_count <= 900 else 5)
        actionability = clamp_score(5 + _contains_any(lower, ["watch", "next", "developer", "researcher", "founder", "why it matters"]) * 2)
        platform_fit = clamp_score(5 + min(heading_count, 3) + min(bullet_count, 2))
        risk_control = clamp_score(6 + min(caveat_hits, 3) - 2 * hype_hits)

        scores = ReportScoreSet(
            factuality=factuality,
            information_density=information_density,
            structure=structure,
            readability=readability,
            actionability=actionability,
            platform_fit=platform_fit,
            risk_control=risk_control,
        )
        overall = weighted_average(scores.model_dump(), REPORT_RUBRIC)
        strengths = []
        weaknesses = []
        suggestions = []
        if structure >= 8:
            strengths.append("Clear section hierarchy makes the report easy to scan.")
        else:
            weaknesses.append("Section hierarchy is too light for a daily report.")
            suggestions.append("Add explicit sections for top stories, research/benchmarks, and workflow impact.")
        if factuality >= 8:
            strengths.append("Source links and candidate IDs make factual grounding visible.")
        else:
            weaknesses.append("Grounding could be stronger or more explicit.")
            suggestions.append("Add source URLs and uncertainty labels for claims based on secondary reporting.")
        if actionability < 7:
            weaknesses.append("Reader implications are present but not yet strong.")
            suggestions.append("For each major item, state who is affected and what signal to watch next.")
        if risk_control < 7:
            suggestions.append("Remove hype language and separate confirmed facts from reported claims.")

        return ReportEvaluationResult(
            report_id=report.report_id,
            scores=scores,
            overall_score=overall,
            strengths=strengths or ["Report is structurally usable for review."],
            weaknesses=weaknesses,
            revision_suggestions=suggestions,
            judge_name=self.name,
        )

    def evaluate_trajectory(self, trajectory: AgentTrajectory) -> TrajectoryEvaluationResult:
        step_names = [_norm(step.step_name) for step in trajectory.steps]
        required = ["research", "scoring", "reranking", "generation", "critique", "revision", "finalization"]
        covered = sum(1 for name in required if any(name in step for step in step_names))
        rationale_steps = sum(1 for step in trajectory.steps if step.rationale)
        decision_steps = sum(1 for step in trajectory.steps if step.decision)
        evidence_steps = sum(
            1
            for step in trajectory.steps
            if _dict_contains_hint(step.input, ["source", "url", "evidence"])
            or _dict_contains_hint(step.output, ["source", "url", "evidence"])
        )
        has_scores = any("score" in json.dumps(step.output, ensure_ascii=False).lower() for step in trajectory.steps)
        has_rerank = any("rerank" in name or "reranking" in name for name in step_names)
        has_revision = any("revision" in name for name in step_names)
        has_critique = any("critique" in name for name in step_names)

        task_completion = clamp_score(2 + covered)
        decision_traceability = clamp_score(3 + min(rationale_steps, 4) + min(decision_steps, 3))
        evidence_usage = clamp_score(3 + min(evidence_steps, 5))
        ranking_consistency = clamp_score(5 + (2 if has_scores else 0) + (2 if has_rerank else 0) + (1 if trajectory.kept_item_ids else 0))
        self_correction = clamp_score(3 + (3 if has_critique else 0) + (3 if has_revision else 0) + min(max(trajectory.generated_versions - 1, 0), 1))

        failure_modes: List[str] = []
        if covered < len(required):
            failure_modes.append("incomplete_workflow_trace")
        if rationale_steps < max(3, len(trajectory.steps) // 2):
            failure_modes.append("missing_step_rationales")
        if not trajectory.filtered_item_ids:
            failure_modes.append("no_filtered_items_recorded")
        if has_critique and not has_revision:
            failure_modes.append("critique_without_revision")
        if evidence_steps == 0:
            failure_modes.append("missing_evidence_usage")
        if not trajectory.final_decision:
            failure_modes.append("missing_final_acceptance_reason")

        scores = TrajectoryScoreSet(
            task_completion=task_completion,
            decision_traceability=decision_traceability,
            evidence_usage=evidence_usage,
            ranking_consistency=ranking_consistency,
            self_correction=self_correction,
        )
        overall = weighted_average(scores.model_dump(), TRAJECTORY_RUBRIC)
        strengths = []
        if covered == len(required):
            strengths.append("Trace covers the full agent workflow from research through finalization.")
        if has_critique and has_revision:
            strengths.append("Critique and revision stages make self-correction observable.")
        weaknesses = [mode.replace("_", " ") for mode in failure_modes]
        rationale = (
            f"Covered {covered}/{len(required)} required stages with "
            f"{rationale_steps} rationale-bearing steps and {evidence_steps} evidence-bearing steps."
        )
        return TrajectoryEvaluationResult(
            trajectory_id=trajectory.trajectory_id,
            scores=scores,
            overall_score=overall,
            failure_modes=failure_modes,
            strengths=strengths,
            weaknesses=weaknesses,
            rationale=rationale,
            judge_name=self.name,
        )


class LLMJudge(BaseJudge):
    """Optional LLM-as-a-judge wrapper with rule-based fallback."""

    name = "llm_judge"

    def __init__(self, provider: Optional[LLMProvider] = None, fallback: Optional[RuleBasedJudge] = None) -> None:
        self.provider = provider
        self.fallback = fallback or RuleBasedJudge()

    def evaluate_candidate(self, item: NewsItem) -> CandidateEvaluationResult:
        if self.provider is None:
            result = self.fallback.evaluate_candidate(item)
            return result.model_copy(update={"judge_name": "llm_judge_fallback_rule_based"})
        prompt = _judge_prompt("candidate", item.model_dump())
        try:
            payload = self._call_json(prompt)
            return CandidateEvaluationResult.model_validate(payload)
        except Exception:
            result = self.fallback.evaluate_candidate(item)
            return result.model_copy(update={"judge_name": "llm_judge_parse_fallback"})

    def evaluate_report(self, report: GeneratedReport) -> ReportEvaluationResult:
        if self.provider is None:
            result = self.fallback.evaluate_report(report)
            return result.model_copy(update={"judge_name": "llm_judge_fallback_rule_based"})
        prompt = _judge_prompt("report", report.model_dump())
        try:
            payload = self._call_json(prompt)
            return ReportEvaluationResult.model_validate(payload)
        except Exception:
            result = self.fallback.evaluate_report(report)
            return result.model_copy(update={"judge_name": "llm_judge_parse_fallback"})

    def evaluate_trajectory(self, trajectory: AgentTrajectory) -> TrajectoryEvaluationResult:
        if self.provider is None:
            result = self.fallback.evaluate_trajectory(trajectory)
            return result.model_copy(update={"judge_name": "llm_judge_fallback_rule_based"})
        prompt = _judge_prompt("trajectory", trajectory.model_dump())
        try:
            payload = self._call_json(prompt)
            return TrajectoryEvaluationResult.model_validate(payload)
        except Exception:
            result = self.fallback.evaluate_trajectory(trajectory)
            return result.model_copy(update={"judge_name": "llm_judge_parse_fallback"})

    def _call_json(self, prompt: str) -> Dict[str, Any]:
        assert self.provider is not None
        response = self.provider.complete(
            [
                LLMMessage(role="system", content="You are a strict rubric-based evaluator. Return JSON only."),
                LLMMessage(role="user", content=prompt),
            ],
            temperature=0.0,
            max_output_tokens=1800,
            response_format={"type": "json_object"},
        )
        return json.loads(response.text)


def _judge_prompt(kind: str, payload: Dict[str, Any]) -> str:
    rubric = RUBRICS[kind]
    rubric_payload = {
        name: {
            "description": dim.description,
            "weight": dim.weight,
            "score_1": dim.score_1,
            "score_5": dim.score_5,
            "score_10": dim.score_10,
            "scoring_notes": dim.scoring_notes,
        }
        for name, dim in rubric.items()
    }
    return json.dumps(
        {
            "task": f"Evaluate this {kind} object using the rubric. Return the exact schema requested by the project.",
            "rubric": rubric_payload,
            "object": payload,
        },
        ensure_ascii=False,
        indent=2,
    )


def _norm(text: str) -> str:
    return (text or "").lower()


def _contains_any(text: str, keywords: List[str]) -> int:
    return 1 if any(keyword in text for keyword in keywords) else 0


def _keyword_score(text: str, keywords: List[str], *, base: int) -> int:
    hits = sum(1 for keyword in keywords if keyword in text)
    return clamp_score(base + min(hits, 5))


def _source_reliability_score(item: NewsItem) -> int:
    if item.source_reliability == "high":
        return 9
    if item.source_reliability == "low":
        return 4
    if item.source_type in {"official", "paper", "docs", "benchmark"}:
        return 8
    return 6


def _technical_depth_score(item: NewsItem, text: str) -> int:
    base = 5
    if item.content_type in {"research_paper", "benchmark_tracker", "official_docs", "github_release", "open_source", "infra_signal", "china_model_pricing"}:
        base += 3
    base += sum(1 for keyword in ["benchmark", "api", "model", "paper", "eval", "agent", "repo", "评测", "模型", "推理", "参数"] if keyword in text)
    return clamp_score(base)


def _dict_contains_hint(data: Dict[str, Any], hints: List[str]) -> bool:
    text = json.dumps(data, ensure_ascii=False).lower()
    return any(hint in text for hint in hints)


def _content_type_boost(content_type: str) -> int:
    return {
        "official_release": 2,
        "china_model_pricing": 2,
        "pricing_page": 2,
        "research_paper": 2,
        "benchmark_tracker": 2,
        "github_release": 1,
        "infra_signal": 1,
        "product_changelog": 1,
        "safety_eval": 1,
        "insider_media": 1,
    }.get(content_type, 0)


def _upstream_score(item: NewsItem) -> int:
    raw = item.metadata.get("score")
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return 0
    if value <= 1:
        value *= 10
    return clamp_score(value)
