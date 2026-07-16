from __future__ import annotations

import argparse
import json
import sys
import tempfile
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.agents.orchestrator_agent import OrchestratorAgent
from app.services.config_loader import DEFAULT_TEMPLATE_PATH


DEFAULT_EVAL_SET = ROOT / "data" / "eval" / "agent_eval_set.jsonl"
DEFAULT_REPORT = ROOT / "reports" / "agent_evaluation_report.md"

HIGH_RISK_LEVELS = {"high", "critical"}
NORMAL_OK_LEVELS = {"low", "medium"}
FRAUD_EXPECTED_ACTIONS = {"strong_alert", "transfer_abort_suggest", "guardian_pre_notify", "guardian_notify"}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as file:
        for line_no, line in enumerate(file, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path} line {line_no}: invalid JSON: {exc}") from exc
    return rows


def ratio(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def build_event(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "session_id": row["id"],
        "chat_text": row["query"],
        "risk_hints": [],
        "visual_tags": ["chat_context_ui"],
    }


def make_fallback_config(config_path: Path) -> Path:
    config = json.loads(config_path.read_text(encoding="utf-8-sig"))
    llm_review = config.setdefault("llm_review", {})
    api = llm_review.setdefault("api", {})
    api["api_key"] = ""
    llm_review["use_stub_when_unconfigured"] = True
    llm_review["fallback_on_api_error"] = True

    handle = tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        suffix=".json",
        prefix="agent_eval_fallback_",
        delete=False,
    )
    with handle:
        json.dump(config, handle, ensure_ascii=False, indent=2)
    return Path(handle.name)


def evaluate(rows: list[dict[str, Any]], config: Path, llm_mode: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    agent = OrchestratorAgent(config_path=config)
    results: list[dict[str, Any]] = []
    for row in rows:
        decision = agent.run(build_event(row))
        metadata = decision.metadata or {}
        label = row.get("label")
        is_fraud = label == "fraud"
        expected_type = row.get("fraud_type", "")
        acceptable_secondary_types = set(row.get("acceptable_secondary_types", []))
        actions = set(decision.actions or [])
        route_trace = set(decision.route_trace or [])
        llm_provider = str(metadata.get("llm_review_provider", ""))
        llm_cache_hit = bool(metadata.get("llm_review_cache_hit", False))
        secondary_types = set(metadata.get("secondary_types", []) or [])
        primary_type_correct = decision.script_type == expected_type if is_fraud else True
        type_reasonable = (
            primary_type_correct
            or (
                is_fraud
                and (
                    decision.script_type in acceptable_secondary_types
                    or expected_type in secondary_types
                    or bool(secondary_types & acceptable_secondary_types)
                )
            )
        )

        result = {
            **row,
            "actual_type": decision.script_type,
            "secondary_types": sorted(secondary_types),
            "actual_risk_level": decision.risk_level,
            "actual_risk_score": decision.risk_score,
            "actions": decision.actions,
            "route_trace": decision.route_trace,
            "rag_hit_count": int(metadata.get("rag_hit_count", 0)),
            "llm_review_triggered": bool(metadata.get("llm_review_triggered", False)),
            "llm_review_provider": llm_provider,
            "llm_review_cache_hit": llm_cache_hit,
            "type_correct": primary_type_correct,
            "type_reasonable": type_reasonable,
            "high_risk_hit": decision.risk_level in HIGH_RISK_LEVELS if is_fraud else False,
            "normal_not_high": decision.risk_level in NORMAL_OK_LEVELS if not is_fraud else True,
            "rag_triggered": "RAG_RETRIEVE" in route_trace,
            "llm_triggered": "LLM_REVIEW" in route_trace,
            "llm_used_api": llm_mode == "live" and llm_provider == "deepseek_review" and not llm_cache_hit,
            "action_hit": bool(actions & FRAUD_EXPECTED_ACTIONS) if is_fraud else "audit_log" in actions,
        }
        results.append(result)

    fraud_results = [item for item in results if item["label"] == "fraud"]
    normal_results = [item for item in results if item["label"] == "normal"]
    per_type: dict[str, dict[str, Any]] = {}
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in fraud_results:
        grouped[item["fraud_type"]].append(item)
    for fraud_type, items in grouped.items():
        per_type[fraud_type] = {
            "count": len(items),
            "type_accuracy": ratio(sum(1 for item in items if item["type_correct"]), len(items)),
            "type_reasonable_rate": ratio(sum(1 for item in items if item["type_reasonable"]), len(items)),
            "high_risk_recall": ratio(sum(1 for item in items if item["high_risk_hit"]), len(items)),
            "rag_trigger_rate": ratio(sum(1 for item in items if item["rag_triggered"]), len(items)),
            "llm_trigger_rate": ratio(sum(1 for item in items if item["llm_triggered"]), len(items)),
            "action_hit_rate": ratio(sum(1 for item in items if item["action_hit"]), len(items)),
        }

    metrics = {
        "total": len(results),
        "fraud_count": len(fraud_results),
        "normal_count": len(normal_results),
        "type_accuracy": ratio(sum(1 for item in fraud_results if item["type_correct"]), len(fraud_results)),
        "type_reasonable_rate": ratio(sum(1 for item in fraud_results if item["type_reasonable"]), len(fraud_results)),
        "high_risk_recall": ratio(sum(1 for item in fraud_results if item["high_risk_hit"]), len(fraud_results)),
        "normal_false_high_rate": ratio(sum(1 for item in normal_results if not item["normal_not_high"]), len(normal_results)),
        "rag_trigger_rate": ratio(sum(1 for item in fraud_results if item["rag_triggered"]), len(fraud_results)),
        "llm_trigger_rate": ratio(sum(1 for item in fraud_results if item["llm_triggered"]), len(fraud_results)),
        "llm_api_rate": ratio(sum(1 for item in fraud_results if item["llm_used_api"]), len(fraud_results)),
        "llm_cache_hit_rate": ratio(sum(1 for item in fraud_results if item["llm_review_cache_hit"]), len(fraud_results)),
        "action_hit_rate": ratio(sum(1 for item in fraud_results if item["action_hit"]), len(fraud_results)),
        "normal_avg_risk_score": ratio(sum(item["actual_risk_score"] for item in normal_results), len(normal_results)),
        "normal_type_distribution": dict(Counter(item["actual_type"] for item in normal_results)),
        "per_type": per_type,
    }
    return metrics, results


def write_report(path: Path, metrics: dict[str, Any], results: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fraud_results = [item for item in results if item["label"] == "fraud"]
    normal_results = [item for item in results if item["label"] == "normal"]
    weak = [
        item
        for item in fraud_results
        if not item["type_reasonable"] or not item["high_risk_hit"] or not item["action_hit"]
    ]

    lines: list[str] = []
    lines.append("# 完整 Agent 链路评测报告")
    lines.append("")
    lines.append(f"- 生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"- 评测集数量：{metrics['total']} 条")
    lines.append(f"- 诈骗样本：{metrics['fraud_count']} 条")
    lines.append(f"- 正常样本：{metrics['normal_count']} 条")
    lines.append("- 链路范围：Perception -> RuleEngine -> RAG -> DeepSeek Review -> RiskDecision")
    lines.append(f"- LLM 模式：{metrics['llm_mode']}")
    lines.append("")
    lines.append("## 总体指标")
    lines.append("")
    lines.append("| 指标 | 结果 | 建议线 | 结论 |")
    lines.append("| --- | ---: | ---: | --- |")
    checks = [
        ("诈骗类型准确率", metrics["type_accuracy"], 0.80),
        ("复合类型合理率", metrics["type_reasonable_rate"], 0.85),
        ("高风险召回率", metrics["high_risk_recall"], 0.85),
        ("正常样本高风险误报率", metrics["normal_false_high_rate"], 0.20, "lower"),
        ("诈骗样本 RAG 触发率", metrics["rag_trigger_rate"], 0.80),
        ("诈骗样本 DeepSeek 触发率", metrics["llm_trigger_rate"], 0.70),
        ("DeepSeek API 使用率", metrics["llm_api_rate"], 0.70),
        ("DeepSeek 缓存命中率", metrics["llm_cache_hit_rate"], 0.00),
        ("干预动作命中率", metrics["action_hit_rate"], 0.85),
    ]
    for item in checks:
        name, value, threshold = item[:3]
        direction = item[3] if len(item) > 3 else "higher"
        passed = value <= threshold if direction == "lower" else value >= threshold
        lines.append(f"| {name} | {pct(value)} | {pct(threshold)} | {'通过' if passed else '未通过'} |")
    lines.append(f"| 正常样本平均风险分 | {metrics['normal_avg_risk_score']:.3f} | 仅观察 | 越低越好 |")
    lines.append("")

    lines.append("## 按诈骗类型统计")
    lines.append("")
    lines.append("| 诈骗类型 | 样本数 | 主类型准确 | 复合类型合理 | 高风险召回 | RAG触发 | DeepSeek触发 | 动作命中 |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for fraud_type, item in sorted(metrics["per_type"].items()):
        lines.append(
            f"| {fraud_type} | {item['count']} | {pct(item['type_accuracy'])} | {pct(item['type_reasonable_rate'])} | "
            f"{pct(item['high_risk_recall'])} | {pct(item['rag_trigger_rate'])} | "
            f"{pct(item['llm_trigger_rate'])} | {pct(item['action_hit_rate'])} |"
        )
    lines.append("")

    lines.append("## 正常样本观察")
    lines.append("")
    lines.append("| ID | 风险等级 | 风险分 | 识别类型 | 动作 |")
    lines.append("| --- | --- | ---: | --- | --- |")
    for item in normal_results:
        lines.append(
            f"| {item['id']} | {item['actual_risk_level']} | {item['actual_risk_score']:.3f} | "
            f"{item['actual_type']} | {', '.join(item['actions'])} |"
        )
    lines.append("")

    lines.append("## 薄弱样本")
    lines.append("")
    if not weak:
        lines.append("未发现类型、风险等级或动作明显失败的诈骗样本。")
    else:
        lines.append("| ID | 期望类型 | 实际类型 | 风险等级 | 风险分 | 问题 |")
        lines.append("| --- | --- | --- | --- | ---: | --- |")
        for item in weak:
            problems = []
            if not item["type_correct"]:
                problems.append("类型错误")
            if not item["high_risk_hit"]:
                problems.append("未判高风险")
            if not item["action_hit"]:
                problems.append("干预动作不足")
            lines.append(
                f"| {item['id']} | {item['fraud_type']} | {item['actual_type']} | "
                f"{item['actual_risk_level']} | {item['actual_risk_score']:.3f} | {'；'.join(problems)} |"
            )
    lines.append("")

    lines.append("## 样本明细")
    lines.append("")
    for item in results:
        lines.append(f"### {item['id']} - {item['label']} - {item['difficulty']}")
        lines.append("")
        lines.append(f"- Query：{item['query']}")
        lines.append(f"- 期望类型：{item['fraud_type']}")
        lines.append(f"- 实际类型：{item['actual_type']}")
        lines.append(f"- 风险等级/分数：{item['actual_risk_level']} / {item['actual_risk_score']:.3f}")
        lines.append(f"- 类型正确：{item['type_correct']}")
        lines.append(f"- RAG 命中数：{item['rag_hit_count']}")
        lines.append(f"- DeepSeek Provider：{item['llm_review_provider']}")
        lines.append(f"- DeepSeek Cache Hit：{item['llm_review_cache_hit']}")
        lines.append(f"- Actions：{', '.join(item['actions'])}")
        lines.append(f"- Route：{' -> '.join(item['route_trace'])}")
        lines.append("")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate full anti-fraud Agent chain.")
    parser.add_argument("--eval-set", type=Path, default=DEFAULT_EVAL_SET)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--config", type=Path, default=DEFAULT_TEMPLATE_PATH)
    parser.add_argument(
        "--llm-mode",
        choices=("live", "fallback"),
        default="fallback",
        help="Use live DeepSeek API or local fallback review for faster repeatable evaluation.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = read_jsonl(args.eval_set)
    config_path = make_fallback_config(args.config) if args.llm_mode == "fallback" else args.config
    metrics, results = evaluate(rows, config=config_path, llm_mode=args.llm_mode)
    metrics["llm_mode"] = args.llm_mode
    write_report(args.report, metrics, results)
    print(f"wrote {args.report.resolve()}")
    print(f"type_accuracy={pct(metrics['type_accuracy'])}")
    print(f"type_reasonable_rate={pct(metrics['type_reasonable_rate'])}")
    print(f"high_risk_recall={pct(metrics['high_risk_recall'])}")
    print(f"normal_false_high_rate={pct(metrics['normal_false_high_rate'])}")
    print(f"rag_trigger_rate={pct(metrics['rag_trigger_rate'])}")
    print(f"llm_trigger_rate={pct(metrics['llm_trigger_rate'])}")
    print(f"llm_api_rate={pct(metrics['llm_api_rate'])}")
    print(f"llm_cache_hit_rate={pct(metrics['llm_cache_hit_rate'])}")
    print(f"action_hit_rate={pct(metrics['action_hit_rate'])}")


if __name__ == "__main__":
    main()
