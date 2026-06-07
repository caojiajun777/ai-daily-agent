from __future__ import annotations

import json
import os

from evaluation.runner import EvaluationRunner


def test_eval_runner_demo_generates_summary_and_markdown(tmp_path):
    output_root = tmp_path / "eval_runs"
    runner = EvaluationRunner(output_root=str(output_root))

    summary = runner.run_demo()

    assert summary.candidate_results
    assert summary.report_results
    assert summary.trajectory_results
    assert summary.overall_score > 0

    json_path = summary.output_paths["summary_json"]
    md_path = summary.output_paths["markdown_report"]
    assert os.path.exists(json_path)
    assert os.path.exists(md_path)

    payload = json.loads(open(json_path, encoding="utf-8").read())
    assert payload["run_id"] == summary.run_id
    assert payload["top_candidate_items"]

    md = open(md_path, encoding="utf-8").read()
    assert "Evaluation Report" in md
    assert "Top Candidate Items" in md


def test_eval_runner_from_artifacts_generates_summary(tmp_path):
    artifacts = tmp_path / "artifacts"
    run_id = "2026-05-30"
    (artifacts / "curated").mkdir(parents=True)
    (artifacts / "drafts").mkdir(parents=True)
    (artifacts / "traces").mkdir(parents=True)
    (artifacts / "reports").mkdir(parents=True)

    (artifacts / "curated" / f"{run_id}.json").write_text(
        json.dumps(
            {
                "date": run_id,
                "run_id": f"{run_id}-demo",
                "items": [
                    {
                        "raw_item_id": "evt_1",
                        "title": "DeepSeek-V4-Pro API 2.5 折优惠转为永久正式定价",
                        "source_url": "https://api-docs.deepseek.com/zh-cn/quick_start/pricing",
                        "source_name": "deepseek_pricing",
                        "score": 0.88,
                        "selected_reason": "priority=must_include",
                        "content_type": "china_model_pricing",
                        "reliability": "high",
                        "confidence": "high",
                    }
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (artifacts / "drafts" / f"{run_id}.json").write_text(
        json.dumps(
            {
                "date": run_id,
                "title": "AI 日报 | 2026年5月30日",
                "sections": [
                    {
                        "heading": "要闻",
                        "items": [
                            {
                                "title": "#1 DeepSeek-V4-Pro API 定价",
                                "summary": "官方定价页显示价格变化。",
                                "url": "https://api-docs.deepseek.com/zh-cn/quick_start/pricing",
                                "source": "deepseek_pricing",
                            }
                        ],
                    }
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (artifacts / "drafts" / f"{run_id}.md").write_text(
        "# AI 日报 | 2026年5月30日\n\n## 要闻\n\nSource: https://api-docs.deepseek.com/zh-cn/quick_start/pricing\n",
        encoding="utf-8",
    )
    (artifacts / "traces" / f"{run_id}.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"ts": 1, "run_id": f"{run_id}-demo", "event": "run_start"}),
                json.dumps({"ts": 2, "event": "stage", "stage": "collect", "status": "ok"}),
                json.dumps({"ts": 3, "event": "stage", "stage": "curate", "status": "ok"}),
                json.dumps({"ts": 4, "event": "stage", "stage": "write", "status": "ok"}),
                json.dumps({"ts": 5, "event": "stage", "stage": "critique", "status": "ok"}),
                json.dumps({"ts": 6, "event": "run_end"}),
            ]
        ),
        encoding="utf-8",
    )
    (artifacts / "reports" / f"{run_id}.json").write_text(
        json.dumps(
            {
                "run_id": f"{run_id}-demo",
                "date": run_id,
                "is_failed": False,
                "needs_human_review": False,
                "stages": {
                    "collect": {"status": "ok", "meta": {"raw_item_count": 1}},
                    "curate": {"status": "ok", "meta": {"curated_item_count": 1}},
                    "write": {"status": "ok", "meta": {}},
                    "critique": {"status": "ok", "meta": {"score": 100}},
                    "publish": {"status": "ok", "meta": {}},
                    "eval": {"status": "ok", "meta": {"ok": True}},
                },
            }
        ),
        encoding="utf-8",
    )

    runner = EvaluationRunner(output_root=str(tmp_path / "eval_runs"))
    summary = runner.run_from_artifacts(artifacts_root=str(artifacts), run_id=run_id)

    assert summary.candidate_results
    assert summary.report_results
    assert summary.trajectory_results
    assert "source_curated" in summary.output_paths
    assert os.path.exists(summary.output_paths["summary_json"])
