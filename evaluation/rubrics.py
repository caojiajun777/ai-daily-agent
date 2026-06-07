"""Central rubric definitions for the evaluation layer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict


@dataclass(frozen=True)
class RubricDimension:
    name: str
    description: str
    weight: float
    score_1: str
    score_5: str
    score_10: str
    scoring_notes: str


CandidateRubric = Dict[str, RubricDimension]
ReportRubric = Dict[str, RubricDimension]
TrajectoryRubric = Dict[str, RubricDimension]


CANDIDATE_RUBRIC: CandidateRubric = {
    "impact": RubricDimension(
        name="impact",
        description="Expected importance for AI practitioners, researchers, founders, or product teams.",
        weight=0.18,
        score_1="Minor update with little reader consequence.",
        score_5="Useful but narrow update for one audience segment.",
        score_10="Major model, benchmark, policy, pricing, or ecosystem shift.",
        scoring_notes="Prefer concrete capability, cost, workflow, safety, or market impact over brand heat.",
    ),
    "novelty": RubricDimension(
        name="novelty",
        description="How new, rare, or non-obvious the item is.",
        weight=0.13,
        score_1="Common recap, stale duplicate, or marketing repetition.",
        score_5="Incremental but real update.",
        score_10="First-of-kind release, new benchmark finding, or unusual signal.",
        scoring_notes="Do not reward vague launch language unless the item contains a specific new fact.",
    ),
    "urgency": RubricDimension(
        name="urgency",
        description="Time sensitivity and need to cover today.",
        weight=0.11,
        score_1="Evergreen or old context.",
        score_5="Relevant this week but not breaking.",
        score_10="Breaking, deadline-sensitive, or immediately actionable.",
        scoring_notes="Official releases, regulatory deadlines, pricing changes, and security issues tend to score higher.",
    ),
    "audience_relevance": RubricDimension(
        name="audience_relevance",
        description="Fit for the daily report audience.",
        weight=0.16,
        score_1="Only tangentially related to AI daily readers.",
        score_5="Relevant to one niche audience.",
        score_10="Clearly useful to multiple core audiences.",
        scoring_notes="Core audiences: researchers, developers, product teams, founders, infra builders, and market watchers.",
    ),
    "technical_depth": RubricDimension(
        name="technical_depth",
        description="Presence of technical details, methods, benchmarks, APIs, or implementation signal.",
        weight=0.13,
        score_1="Pure PR or opinion without inspectable detail.",
        score_5="Some product or technical specifics.",
        score_10="Rich method, benchmark, API, repo, or system-level detail.",
        scoring_notes="Papers, benchmark trackers, model cards, API docs, and release notes often score higher.",
    ),
    "source_reliability": RubricDimension(
        name="source_reliability",
        description="Trustworthiness of the evidence source.",
        weight=0.16,
        score_1="Anonymous, unsourced, or weak social signal.",
        score_5="Credible secondary source or community signal requiring caveats.",
        score_10="Official source, paper, docs, benchmark, regulator, or primary filing.",
        scoring_notes="Reliability affects how assertively the report can write the item.",
    ),
    "coverage_value": RubricDimension(
        name="coverage_value",
        description="Editorial value after considering overlap, reader action, and portfolio fit.",
        weight=0.13,
        score_1="Should be dropped from the daily.",
        score_5="Maybe useful as context or watchlist.",
        score_10="Strong candidate for top section coverage.",
        scoring_notes="This is the final editorial synthesis dimension, not a simple average.",
    ),
}


REPORT_RUBRIC: ReportRubric = {
    "factuality": RubricDimension(
        "factuality",
        "Whether claims are grounded in supplied items and source links.",
        0.20,
        "Contains unsupported facts or hallucinated links.",
        "Mostly grounded but missing some caveats.",
        "Claims are source-grounded, caveated, and link-consistent.",
        "Penalize invented numbers, unsupported comparisons, and missing uncertainty labels.",
    ),
    "information_density": RubricDimension(
        "information_density",
        "Amount of useful signal per paragraph.",
        0.13,
        "Verbose, generic, or repetitive.",
        "Useful but uneven.",
        "Concise, specific, and high-signal throughout.",
        "Reward concrete model names, benchmark names, API details, and reader implications.",
    ),
    "structure": RubricDimension(
        "structure",
        "Clarity of sections, ordering, and scannability.",
        0.14,
        "Hard to scan or lacks hierarchy.",
        "Basic structure with some weak ordering.",
        "Clear top-down hierarchy and coherent sections.",
        "Daily readers should quickly see what matters most.",
    ),
    "readability": RubricDimension(
        "readability",
        "Plain, readable prose for the target audience.",
        0.12,
        "Awkward, dense, or unclear.",
        "Understandable but uneven.",
        "Smooth, concise, and audience-calibrated.",
        "Avoid empty hype and generic AI commentary.",
    ),
    "actionability": RubricDimension(
        "actionability",
        "Whether the report helps readers decide what to watch or do next.",
        0.13,
        "No reader implication.",
        "Some implications but vague.",
        "Clear next-watch signals and audience-specific impact.",
        "Useful reports say who is affected and what signal to track.",
    ),
    "platform_fit": RubricDimension(
        "platform_fit",
        "Fit for daily report or social publishing.",
        0.10,
        "Too long, too academic, or not formatted for publishing.",
        "Usable after editing.",
        "Ready for daily/social distribution.",
        "Reward concise sections, links, bullets, and clear item boundaries.",
    ),
    "risk_control": RubricDimension(
        "risk_control",
        "Avoidance of exaggeration, hallucination, and misleading certainty.",
        0.18,
        "Overclaims, confuses rumors with facts, or lacks caveats.",
        "Mostly safe with a few weak phrasings.",
        "Careful sourcing, uncertainty handling, and no hype inflation.",
        "Rumors and secondary reporting must be labeled explicitly.",
    ),
}


TRAJECTORY_RUBRIC: TrajectoryRubric = {
    "task_completion": RubricDimension(
        "task_completion",
        "Whether the agent completed the expected daily-report workflow.",
        0.22,
        "Run stops before producing a usable report.",
        "Most stages complete with gaps.",
        "Research, scoring, reranking, generation, critique, revision, and finalization are complete.",
        "Completion is about observable workflow evidence, not only final text.",
    ),
    "decision_traceability": RubricDimension(
        "decision_traceability",
        "Whether filtering, keeping, ranking, and acceptance decisions are explainable.",
        0.22,
        "Decisions are opaque.",
        "Some steps have rationale.",
        "Every major decision has inputs, outputs, and rationale.",
        "Traceability enables post-hoc debugging and human review.",
    ),
    "evidence_usage": RubricDimension(
        "evidence_usage",
        "Whether the trajectory uses source information appropriately.",
        0.18,
        "No visible evidence or source use.",
        "Uses evidence in some stages.",
        "Evidence is carried from candidates through scoring and report generation.",
        "Reward source URLs, evidence snippets, reliability labels, and caveats.",
    ),
    "ranking_consistency": RubricDimension(
        "ranking_consistency",
        "Whether selected/reranked items align with scores and rationales.",
        0.16,
        "Final selection contradicts scores.",
        "Mostly consistent with some unexplained choices.",
        "Reranking and final selection are consistent with scored value.",
        "A good trace explains exceptions, such as diversity or safety constraints.",
    ),
    "self_correction": RubricDimension(
        "self_correction",
        "Whether critique leads to meaningful revision.",
        0.22,
        "No critique or ignored critique.",
        "Critique exists but revision is shallow.",
        "Critique identifies issues and revision resolves them.",
        "This dimension demonstrates agent evaluation beyond one-shot generation.",
    ),
}


RUBRICS = {
    "candidate": CANDIDATE_RUBRIC,
    "report": REPORT_RUBRIC,
    "trajectory": TRAJECTORY_RUBRIC,
}
