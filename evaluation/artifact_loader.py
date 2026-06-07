"""Load real pipeline artifacts into evaluation schemas."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from evaluation.schemas import AgentStep, AgentTrajectory, GeneratedReport, NewsItem


@dataclass
class LoadedEvaluationArtifacts:
    news_items: List[NewsItem] = field(default_factory=list)
    reports: List[GeneratedReport] = field(default_factory=list)
    trajectories: List[AgentTrajectory] = field(default_factory=list)
    loaded_paths: Dict[str, str] = field(default_factory=dict)
    missing_paths: List[str] = field(default_factory=list)


def load_evaluation_artifacts(
    *,
    artifacts_root: str = "artifacts",
    run_id: str,
    max_candidate_items: Optional[int] = None,
) -> LoadedEvaluationArtifacts:
    """Map one stored daily-report run into evaluation objects.

    ``run_id`` is usually a date like ``2026-05-30`` because the existing
    pipeline writes artifacts under date-based filenames.
    """

    root = Path(artifacts_root)
    paths = {
        "collected": root / "collected" / f"{run_id}.json",
        "curated": root / "curated" / f"{run_id}.json",
        "draft_json": root / "drafts" / f"{run_id}.json",
        "draft_md": root / "drafts" / f"{run_id}.md",
        "trace": root / "traces" / f"{run_id}.jsonl",
        "run_report": root / "reports" / f"{run_id}.json",
        "repair_report": root / "reports" / f"repair_{run_id}.json",
    }

    loaded = LoadedEvaluationArtifacts()
    for name, path in paths.items():
        if path.exists():
            loaded.loaded_paths[name] = str(path)
        elif name not in {"repair_report", "draft_md"}:
            loaded.missing_paths.append(str(path))

    collected = _read_json(paths["collected"]) if paths["collected"].exists() else None
    curated = _read_json(paths["curated"]) if paths["curated"].exists() else None
    draft = _read_json(paths["draft_json"]) if paths["draft_json"].exists() else None
    run_report = _read_json(paths["run_report"]) if paths["run_report"].exists() else None
    repair_report = _read_json(paths["repair_report"]) if paths["repair_report"].exists() else None
    trace_records = _read_trace(paths["trace"]) if paths["trace"].exists() else []

    news_items = _load_news_items(collected=collected, curated=curated)
    if max_candidate_items is not None:
        news_items = news_items[: max(0, max_candidate_items)]
    loaded.news_items = news_items

    report = _load_generated_report(
        run_id=run_id,
        draft=draft,
        draft_md_path=paths["draft_md"],
        curated=curated,
    )
    if report is not None:
        loaded.reports = [report]

    trajectory = _load_trajectory(
        run_id=run_id,
        trace_records=trace_records,
        run_report=run_report,
        repair_report=repair_report,
        collected=collected,
        curated=curated,
        draft=draft,
        report=report,
    )
    if trajectory is not None:
        loaded.trajectories = [trajectory]

    return loaded


def _load_news_items(*, collected: Any, curated: Any) -> List[NewsItem]:
    curated_items = _curated_items(curated)
    if curated_items:
        return [_news_item_from_curated(item, index=i) for i, item in enumerate(curated_items)]

    if isinstance(collected, list) and collected:
        return [_news_item_from_raw(item, index=i) for i, item in enumerate(collected)]

    return []


def _news_item_from_raw(item: Dict[str, Any], *, index: int) -> NewsItem:
    url = str(item.get("url") or "")
    source_id = str(item.get("source_id") or item.get("source") or "unknown")
    return NewsItem(
        item_id=_item_id(url=url, fallback=f"{source_id}:{item.get('title', '')}:{index}"),
        title=str(item.get("title") or f"untitled-{index}"),
        url=url,
        source=source_id,
        source_type=str(item.get("source_type") or "unknown"),
        published_at=str(item.get("published_at") or ""),
        summary=str(item.get("summary") or ""),
        content_type=str(item.get("content_type") or "tech_media"),
        source_reliability=_normalize_reliability(item),
        target_audience=_audience_from_item(item),
        tags=list(item.get("tags") or []),
        metadata={
            "source_tier": item.get("source_tier", ""),
            "confidence": item.get("confidence", ""),
            "evidence_type": item.get("evidence_type", ""),
            "section_hint": item.get("section_hint", ""),
            "origin": "collected_artifact",
        },
    )


def _news_item_from_curated(item: Dict[str, Any], *, index: int) -> NewsItem:
    url = str(item.get("source_url") or "")
    source_name = str(item.get("source_name") or "curated")
    return NewsItem(
        item_id=_item_id(url=url, fallback=str(item.get("raw_item_id") or f"curated:{index}")),
        title=str(item.get("title") or f"curated-{index}"),
        url=url,
        source=source_name,
        source_type=str(item.get("evidence_type") or item.get("content_type") or "curated"),
        published_at=str(item.get("published_at") or ""),
        summary=str(item.get("selected_reason") or ""),
        content_type=str(item.get("content_type") or "tech_media"),
        source_reliability=_normalize_reliability(item),
        target_audience=_audience_from_item(item),
        tags=[str(item.get("section") or ""), str(item.get("selected_reason") or "")],
        metadata={
            "raw_item_id": item.get("raw_item_id", ""),
            "score": item.get("score", 0),
            "source_tier": item.get("source_tier", ""),
            "confidence": item.get("confidence", ""),
            "evidence_type": item.get("evidence_type", ""),
            "section_hint": item.get("section_hint", ""),
            "origin": "curated_artifact",
        },
    )


def _load_generated_report(
    *,
    run_id: str,
    draft: Any,
    draft_md_path: Path,
    curated: Any,
) -> Optional[GeneratedReport]:
    if not isinstance(draft, dict) and not draft_md_path.exists():
        return None

    content = ""
    if draft_md_path.exists():
        content = draft_md_path.read_text(encoding="utf-8")
    elif isinstance(draft, dict):
        content = _draft_to_markdown(draft)

    source_item_ids = []
    if isinstance(curated, dict):
        source_item_ids = [
            _item_id(url=str(item.get("source_url") or ""), fallback=str(item.get("raw_item_id") or i))
            for i, item in enumerate(_curated_items(curated))
        ]

    return GeneratedReport(
        report_id=f"report_{run_id}",
        title=str((draft or {}).get("title") or f"AI Daily {run_id}"),
        date=str((draft or {}).get("date") or run_id),
        content=content or json.dumps(draft, ensure_ascii=False, indent=2),
        source_item_ids=source_item_ids,
        metadata={"origin": "pipeline_artifact", "run_id": run_id},
    )


def _load_trajectory(
    *,
    run_id: str,
    trace_records: List[Dict[str, Any]],
    run_report: Any,
    repair_report: Any,
    collected: Any,
    curated: Any,
    draft: Any,
    report: Optional[GeneratedReport],
) -> Optional[AgentTrajectory]:
    if not trace_records and not isinstance(run_report, dict):
        return None

    run_report = run_report if isinstance(run_report, dict) else {}
    trace_run_id = _first_value(trace_records, "run_id") or run_report.get("run_id") or run_id
    raw_ids = [_item_id(url=str(item.get("url") or ""), fallback=f"{item.get('source_id', 'raw')}:{i}") for i, item in enumerate(collected or [])] if isinstance(collected, list) else []
    kept_ids = [
        _item_id(url=str(item.get("source_url") or ""), fallback=str(item.get("raw_item_id") or i))
        for i, item in enumerate(_curated_items(curated))
    ]
    filtered_ids = sorted(set(raw_ids) - set(kept_ids)) if raw_ids else []
    steps = _build_steps(
        run_id=run_id,
        trace_records=trace_records,
        run_report=run_report,
        repair_report=repair_report,
        collected=collected,
        curated=curated,
        draft=draft,
        report=report,
        raw_ids=raw_ids,
        kept_ids=kept_ids,
        filtered_ids=filtered_ids,
    )
    generated_versions = _generated_versions(run_report=run_report, repair_report=repair_report)
    final_decision = _final_decision(run_report)

    return AgentTrajectory(
        trajectory_id=f"trajectory_{run_id}",
        run_id=str(trace_run_id),
        task="daily_report_generation",
        raw_item_ids=raw_ids,
        kept_item_ids=kept_ids,
        filtered_item_ids=filtered_ids,
        generated_versions=generated_versions,
        final_decision=final_decision,
        accepted_report_id=report.report_id if report else "",
        steps=steps,
        metadata={
            "source": "pipeline_artifacts",
            "date_key": run_id,
            "trace_event_count": len(trace_records),
        },
    )


def _build_steps(
    *,
    run_id: str,
    trace_records: List[Dict[str, Any]],
    run_report: Dict[str, Any],
    repair_report: Any,
    collected: Any,
    curated: Any,
    draft: Any,
    report: Optional[GeneratedReport],
    raw_ids: List[str],
    kept_ids: List[str],
    filtered_ids: List[str],
) -> List[AgentStep]:
    stage_meta = _stage_meta(run_report)
    trace_by_event = _events_by_name(trace_records)
    trace_by_stage = _stage_trace_status(trace_records)
    base_ts = _first_ts(trace_records)

    steps = [
        AgentStep(
            step_name="Research",
            input={"artifacts_run_id": run_id, "source": "collected artifact"},
            output={
                "raw_item_count": len(raw_ids),
                "raw_item_ids": raw_ids[:50],
                "source_urls": [item.get("url") for item in (collected or [])[:20]] if isinstance(collected, list) else [],
                "stage": stage_meta.get("collect", {}),
                "trace_status": trace_by_stage.get("collect", {}),
            },
            decision=_stage_decision(stage_meta, trace_by_stage, "collect"),
            rationale="Collected candidate items from configured AI news sources and stored them for evaluation.",
            timestamp=_stage_timestamp(stage_meta, "collect", base_ts),
        ),
        AgentStep(
            step_name="Scoring",
            input={"raw_item_count": len(raw_ids), "curation_artifact_present": bool(curated)},
            output={
                "kept_item_count": len(kept_ids),
                "filtered_item_count": len(filtered_ids),
                "kept_item_ids": kept_ids,
                "selected_reasons": _selected_reasons(curated),
                "stage": stage_meta.get("curate", {}),
                "trace_status": trace_by_stage.get("curate", {}),
            },
            decision=_stage_decision(stage_meta, trace_by_stage, "curate"),
            rationale="Candidate items were scored and reduced to a curated set with selected reasons.",
            timestamp=_stage_timestamp(stage_meta, "curate", base_ts),
        ),
        AgentStep(
            step_name="Reranking",
            input={"candidate_count": len(raw_ids)},
            output={
                "rerank_events": trace_by_event.get("llm_rerank_done", []),
                "rerank_skips": trace_by_event.get("llm_rerank_skip", []),
                "kept_item_ids": kept_ids,
            },
            decision="done" if trace_by_event.get("llm_rerank_done") or kept_ids else "not_observed",
            rationale="Reranking evidence is taken from LLM rerank trace events when present; otherwise final curated order is used.",
            timestamp=_event_timestamp(trace_by_event.get("llm_rerank_done", []), base_ts),
        ),
        AgentStep(
            step_name="Generation",
            input={"kept_item_ids": kept_ids},
            output={
                "report_id": report.report_id if report else "",
                "title": (draft or {}).get("title", "") if isinstance(draft, dict) else "",
                "item_count": _draft_item_count(draft),
                "source_urls": _draft_urls(draft),
                "stage": stage_meta.get("write", {}),
                "trace_status": trace_by_stage.get("write", {}),
            },
            decision=_stage_decision(stage_meta, trace_by_stage, "write"),
            rationale="The writer generated a structured daily report from the curated candidate set.",
            timestamp=_stage_timestamp(stage_meta, "write", base_ts),
        ),
        AgentStep(
            step_name="Critique",
            input={"report_id": report.report_id if report else ""},
            output={
                "critique": stage_meta.get("critique", {}).get("meta", {}),
                "semantic_duplicate_count": run_report.get("semantic_duplicate_count"),
                "semantic_duplicate_ok": run_report.get("semantic_duplicate_ok"),
            },
            decision=_stage_decision(stage_meta, trace_by_stage, "critique"),
            rationale="The generated report was checked by deterministic critique and semantic duplicate gates.",
            timestamp=_stage_timestamp(stage_meta, "critique", base_ts),
        ),
        AgentStep(
            step_name="Revision",
            input={
                "repair_attempted": run_report.get("repair_attempted", bool(repair_report)),
                "pre_repair_semantic_duplicate_count": run_report.get("pre_repair_semantic_duplicate_count"),
            },
            output={
                "repair_succeeded": run_report.get("repair_succeeded", False),
                "repair_reason": run_report.get("repair_reason", ""),
                "repair_report": repair_report if isinstance(repair_report, dict) else {},
                "repair_trace": trace_by_event.get("repair_succeeded", []) + trace_by_event.get("repair_failed", []),
            },
            decision="revised" if run_report.get("repair_succeeded") else "not_needed_or_not_observed",
            rationale="Revision captures the repair loop when critique or semantic duplicate checks require a second draft.",
            timestamp=_event_timestamp(trace_by_event.get("repair_succeeded", []) + trace_by_event.get("repair_failed", []), base_ts),
        ),
        AgentStep(
            step_name="Finalization",
            input={"report_id": report.report_id if report else ""},
            output={
                "is_failed": run_report.get("is_failed"),
                "needs_human_review": run_report.get("needs_human_review"),
                "draft_path": run_report.get("draft_path"),
                "report_path": run_report.get("report_path"),
                "run_end": trace_by_event.get("run_end", []),
            },
            decision=final_decision_for_step(run_report),
            rationale="The run was finalized with persisted report, summary, and trace artifacts.",
            timestamp=_event_timestamp(trace_by_event.get("run_end", []), base_ts),
        ),
    ]
    return steps


def final_decision_for_step(run_report: Dict[str, Any]) -> str:
    if not run_report:
        return "observed_from_trace"
    if run_report.get("is_failed"):
        return "failed"
    if run_report.get("needs_human_review"):
        return "needs_human_review"
    return "accepted"


def _final_decision(run_report: Dict[str, Any]) -> str:
    decision = final_decision_for_step(run_report)
    if decision == "accepted":
        return "accepted because pipeline gates passed and artifacts were persisted"
    if decision == "needs_human_review":
        return "needs human review because one or more gates flagged issues"
    if decision == "failed":
        return "failed because at least one pipeline stage failed"
    return "final state inferred from trace"


def _generated_versions(*, run_report: Dict[str, Any], repair_report: Any) -> int:
    draft_version = str(run_report.get("draft_version") or "")
    if draft_version.lower().startswith("v"):
        try:
            return max(1, int(draft_version[1:]))
        except ValueError:
            pass
    if run_report.get("repair_attempted") or repair_report:
        return 2
    return 1


def _draft_to_markdown(draft: Dict[str, Any]) -> str:
    lines = [f"# {draft.get('title', 'AI Daily')}", ""]
    if draft.get("overview"):
        lines.extend([str(draft["overview"]), ""])
    for section in draft.get("sections", []) or []:
        lines.extend([f"## {section.get('heading', 'Section')}", ""])
        for item in section.get("items", []) or []:
            lines.append(f"### {item.get('title', '')}")
            if item.get("summary"):
                lines.append(str(item["summary"]))
            if item.get("url"):
                lines.append(f"Source: {item['url']}")
            lines.append("")
    return "\n".join(lines)


def _draft_item_count(draft: Any) -> int:
    if not isinstance(draft, dict):
        return 0
    return sum(len(section.get("items", []) or []) for section in draft.get("sections", []) or [])


def _draft_urls(draft: Any) -> List[str]:
    if not isinstance(draft, dict):
        return []
    urls: List[str] = []
    for section in draft.get("sections", []) or []:
        for item in section.get("items", []) or []:
            url = item.get("url")
            if url:
                urls.append(str(url))
    return urls


def _curated_items(curated: Any) -> List[Dict[str, Any]]:
    if isinstance(curated, dict):
        items = curated.get("items", [])
        if isinstance(items, list):
            return [item for item in items if isinstance(item, dict)]
    return []


def _selected_reasons(curated: Any) -> List[str]:
    reasons = []
    for item in _curated_items(curated):
        reason = item.get("selected_reason")
        if reason and reason not in reasons:
            reasons.append(str(reason))
    return reasons[:20]


def _normalize_reliability(item: Dict[str, Any]) -> str:
    value = str(item.get("source_reliability") or item.get("reliability") or "").lower()
    if value in {"high", "medium", "low"}:
        return value
    confidence = str(item.get("confidence") or "").lower()
    if confidence in {"high", "medium", "low"}:
        return confidence
    tier = str(item.get("source_tier") or "").lower()
    if "tier_0" in tier or "tier_1" in tier:
        return "high"
    if "tier_3" in tier:
        return "low"
    return "medium"


def _audience_from_item(item: Dict[str, Any]) -> List[str]:
    text = " ".join(
        str(item.get(key) or "")
        for key in ("audience_hint", "section_hint", "content_type", "section")
    ).lower()
    audiences = []
    for keyword, audience in [
        ("developer", "developer"),
        ("research", "researcher"),
        ("product", "product"),
        ("founder", "founder"),
        ("market", "market_watcher"),
        ("infra", "infra"),
        ("policy", "product"),
    ]:
        if keyword in text and audience not in audiences:
            audiences.append(audience)
    return audiences


def _item_id(*, url: str, fallback: str) -> str:
    seed = url.strip() or fallback
    digest = hashlib.sha1(seed.encode("utf-8")).hexdigest()[:12]
    return f"item_{digest}"


def _read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _read_trace(path: Path) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(payload, dict):
                records.append(payload)
    return records


def _stage_meta(run_report: Dict[str, Any]) -> Dict[str, Any]:
    stages = run_report.get("stages", {})
    return stages if isinstance(stages, dict) else {}


def _stage_trace_status(records: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    out: Dict[str, List[Dict[str, Any]]] = {}
    for record in records:
        if record.get("event") == "stage":
            stage = str(record.get("stage") or "")
            out.setdefault(stage, []).append(_compact_record(record))
    return out


def _events_by_name(records: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    out: Dict[str, List[Dict[str, Any]]] = {}
    for record in records:
        name = str(record.get("event") or "")
        out.setdefault(name, []).append(_compact_record(record))
    return out


def _compact_record(record: Dict[str, Any]) -> Dict[str, Any]:
    return {
        key: value
        for key, value in record.items()
        if key not in {"prompt", "output"} and not str(key).endswith("_text")
    }


def _stage_decision(stage_meta: Dict[str, Any], trace_by_stage: Dict[str, Any], stage: str) -> str:
    meta = stage_meta.get(stage, {})
    status = meta.get("status") if isinstance(meta, dict) else None
    if status:
        return str(status)
    records = trace_by_stage.get(stage, [])
    if records:
        return str(records[-1].get("status") or "observed")
    return "not_observed"


def _stage_timestamp(stage_meta: Dict[str, Any], stage: str, fallback_ts: Optional[float]) -> str:
    meta = stage_meta.get(stage, {})
    if isinstance(meta, dict):
        ts = meta.get("ended_at") or meta.get("started_at")
        if isinstance(ts, (int, float)):
            return _ts_to_iso(ts)
    return _ts_to_iso(fallback_ts)


def _event_timestamp(records: Iterable[Dict[str, Any]], fallback_ts: Optional[float]) -> str:
    for record in records:
        ts = record.get("ts")
        if isinstance(ts, (int, float)):
            return _ts_to_iso(ts)
    return _ts_to_iso(fallback_ts)


def _first_ts(records: List[Dict[str, Any]]) -> Optional[float]:
    for record in records:
        ts = record.get("ts")
        if isinstance(ts, (int, float)):
            return ts
    return None


def _first_value(records: List[Dict[str, Any]], key: str) -> Optional[Any]:
    for record in records:
        if key in record:
            return record[key]
    return None


def _ts_to_iso(ts: Optional[float]) -> str:
    if ts is None:
        return datetime.now(timezone.utc).isoformat()
    return datetime.fromtimestamp(float(ts), tz=timezone.utc).isoformat()
