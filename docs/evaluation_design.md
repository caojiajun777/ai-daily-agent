# Evaluation Design

## Goal

The evaluation layer turns an AI daily-report agent into a measurable system. It evaluates candidate selection, generated report quality, and the trace of decisions that produced the final report.

## Design Principles

- Keep the layer independent from the production pipeline.
- Use explicit rubrics with weights and score anchors.
- Make the default demo deterministic and runnable without API keys.
- Preserve a path to LLM-as-a-judge without requiring a live model.
- Export both machine-readable JSON and human-readable Markdown.

## Objects Under Evaluation

### Candidate News

Each `NewsItem` is scored across impact, novelty, urgency, audience relevance, technical depth, source reliability, and coverage value. The result includes an overall score, rationale, and keep/watch/drop decision.

### Generated Report

Each `GeneratedReport` is scored across factuality, information density, structure, readability, actionability, platform fit, and risk control. The result includes strengths, weaknesses, and revision suggestions.

### Agent Trajectory

Each `AgentTrajectory` records raw items, kept items, filtered items, generated versions, final decision, and step-level inputs/outputs/rationales. The trajectory evaluation checks task completion, traceability, evidence usage, ranking consistency, self-correction, and failure modes.

## Judge Strategy

`RuleBasedJudge` is intentionally simple and deterministic. It is useful for smoke tests, demos, and portfolio review because every result can be explained.

`LLMJudge` is a wrapper around the existing `agent.llm.LLMProvider` interface. It sends the object plus rubric to a model and validates the JSON result. If no provider is configured or parsing fails, it falls back to the rule-based judge.

## Outputs

Each run writes:

- `summary.json`: full structured result.
- `evaluation_report.md`: concise report with top candidates, report score, trajectory score, failure modes, and revision suggestions.

## Integration Path

The current demo reads static juya-daily-derived samples. The runner can also map real local pipeline artifacts into the same schemas:

- collected/curated artifacts -> `NewsItem`
- draft markdown/json -> `GeneratedReport`
- `agent.harness.trace` JSONL -> `AgentTrajectory`

Run it with:

```bash
python -m evaluation.runner --from-artifacts --run-id 2026-05-30
```

This keeps the evaluation contract stable while the production pipeline evolves.
