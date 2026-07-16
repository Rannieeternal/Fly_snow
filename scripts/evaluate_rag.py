from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.services.config_loader import DEFAULT_TEMPLATE_PATH
from app.services.rag_service import RAGService


DEFAULT_EVAL_SET = ROOT / "data" / "eval" / "rag_eval_set.jsonl"
DEFAULT_REPORT = ROOT / "reports" / "rag_evaluation_report.md"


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


def contains_any(text: str, signals: list[str]) -> bool:
    return any(signal and signal in text for signal in signals)


def ratio(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def evaluate(rows: list[dict[str, Any]], top_k: int, config: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    rag = RAGService(config_path=config)
    results: list[dict[str, Any]] = []
    try:
        for row in rows:
            hits = rag.retrieve(
                query_text=row["query"],
                script_type="unknown",
                top_k=top_k,
                collections=["case", "knowledge"],
            )
            hit_types = [hit.get("fraud_type", "") for hit in hits]
            hit_sources = [hit.get("source_type", "") for hit in hits]
            top_text = "\n".join(str(hit.get("content", "")) for hit in hits[:5])
            expected_type = row.get("fraud_type", "")
            expected_signals = row.get("expected_signals", [])
            expected_sources = set(row.get("expected_source_types", []))
            top8_sources = set(hit_sources[:8])
            source_overlap = len(expected_sources & top8_sources)

            result = {
                **row,
                "hits": hits,
                "top1_type": hit_types[0] if hit_types else "",
                "top1_score": float(hits[0].get("score", 0.0)) if hits else 0.0,
                "top3_type_hit": expected_type in hit_types[:3] if row.get("label") == "fraud" else False,
                "top5_type_hit": expected_type in hit_types[:5] if row.get("label") == "fraud" else False,
                "top5_signal_hit": contains_any(top_text, expected_signals) if row.get("label") == "fraud" else False,
                "source_coverage_hit": source_overlap >= min(2, len(expected_sources)) if row.get("label") == "fraud" else False,
                "source_overlap": source_overlap,
                "hit_source_types": hit_sources,
            }
            results.append(result)
    finally:
        rag.close()

    fraud_results = [item for item in results if item["label"] == "fraud"]
    normal_results = [item for item in results if item["label"] == "normal"]
    per_type: dict[str, dict[str, Any]] = {}
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in fraud_results:
        grouped[item["fraud_type"]].append(item)
    for fraud_type, items in grouped.items():
        per_type[fraud_type] = {
            "count": len(items),
            "top3_type_accuracy": ratio(sum(1 for item in items if item["top3_type_hit"]), len(items)),
            "top5_type_accuracy": ratio(sum(1 for item in items if item["top5_type_hit"]), len(items)),
            "top5_signal_hit_rate": ratio(sum(1 for item in items if item["top5_signal_hit"]), len(items)),
            "source_coverage_rate": ratio(sum(1 for item in items if item["source_coverage_hit"]), len(items)),
        }

    top1_counter = Counter(item["top1_type"] for item in normal_results)
    metrics = {
        "total": len(results),
        "fraud_count": len(fraud_results),
        "normal_count": len(normal_results),
        "top3_type_accuracy": ratio(sum(1 for item in fraud_results if item["top3_type_hit"]), len(fraud_results)),
        "top5_type_accuracy": ratio(sum(1 for item in fraud_results if item["top5_type_hit"]), len(fraud_results)),
        "top5_signal_hit_rate": ratio(sum(1 for item in fraud_results if item["top5_signal_hit"]), len(fraud_results)),
        "source_coverage_rate": ratio(sum(1 for item in fraud_results if item["source_coverage_hit"]), len(fraud_results)),
        "normal_avg_top1_score": ratio(sum(item["top1_score"] for item in normal_results), len(normal_results)),
        "normal_top1_type_distribution": dict(top1_counter),
        "per_type": per_type,
    }
    return metrics, results


def format_hit(hit: dict[str, Any]) -> str:
    return (
        f"{hit.get('source_type', '')} / {hit.get('fraud_type', '')} / "
        f"{hit.get('chunk_id', '')} / {float(hit.get('score', 0.0)):.3f}"
    )


def write_report(path: Path, metrics: dict[str, Any], results: list[dict[str, Any]], top_k: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fraud_results = [item for item in results if item["label"] == "fraud"]
    normal_results = [item for item in results if item["label"] == "normal"]

    lines: list[str] = []
    lines.append("# RAG 检索效果评测报告")
    lines.append("")
    lines.append(f"- 生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"- 评测集数量：{metrics['total']} 条")
    lines.append(f"- 诈骗样本：{metrics['fraud_count']} 条")
    lines.append(f"- 正常样本：{metrics['normal_count']} 条")
    lines.append(f"- 检索 Top-K：{top_k}")
    lines.append("")
    lines.append("## 总体指标")
    lines.append("")
    lines.append("| 指标 | 结果 | 建议线 | 结论 |")
    lines.append("| --- | ---: | ---: | --- |")
    checks = [
        ("Top-3 类型命中率", metrics["top3_type_accuracy"], 0.80),
        ("Top-5 类型命中率", metrics["top5_type_accuracy"], 0.90),
        ("Top-5 风险信号命中率", metrics["top5_signal_hit_rate"], 0.80),
        ("Top-8 来源覆盖率", metrics["source_coverage_rate"], 0.80),
    ]
    for name, value, threshold in checks:
        lines.append(f"| {name} | {pct(value)} | {pct(threshold)} | {'通过' if value >= threshold else '未通过'} |")
    lines.append(f"| 正常样本 Top-1 平均分 | {metrics['normal_avg_top1_score']:.3f} | 仅观察 | 分数越低越好 |")
    lines.append("")

    lines.append("## 按诈骗类型统计")
    lines.append("")
    lines.append("| 诈骗类型 | 样本数 | Top-3 类型 | Top-5 类型 | Top-5 信号 | 来源覆盖 |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
    for fraud_type, item in sorted(metrics["per_type"].items()):
        lines.append(
            f"| {fraud_type} | {item['count']} | {pct(item['top3_type_accuracy'])} | "
            f"{pct(item['top5_type_accuracy'])} | {pct(item['top5_signal_hit_rate'])} | "
            f"{pct(item['source_coverage_rate'])} |"
        )
    lines.append("")

    lines.append("## 正常样本观察")
    lines.append("")
    lines.append("| Top-1 召回类型 | 次数 |")
    lines.append("| --- | ---: |")
    for fraud_type, count in sorted(metrics["normal_top1_type_distribution"].items()):
        lines.append(f"| {fraud_type or '无'} | {count} |")
    lines.append("")
    lines.append("说明：当前 RAG 是召回模块，不直接判断是否诈骗。正常样本也会召回相似知识，因此这里主要观察 Top-1 分数和误召回类型，最终误报控制应由规则分、DeepSeek review 和风险决策共同完成。")
    lines.append("")

    lines.append("## 失败或薄弱样本")
    lines.append("")
    weak = [
        item
        for item in fraud_results
        if not item["top5_type_hit"] or not item["top5_signal_hit"] or not item["source_coverage_hit"]
    ]
    if not weak:
        lines.append("诈骗样本未发现明显失败项。")
    else:
        lines.append("| ID | 期望类型 | 难度 | Top-1 类型 | Top-1 分数 | 问题 |")
        lines.append("| --- | --- | --- | --- | ---: | --- |")
        for item in weak:
            problems = []
            if not item["top5_type_hit"]:
                problems.append("Top-5 类型未命中")
            if not item["top5_signal_hit"]:
                problems.append("风险信号未命中")
            if not item["source_coverage_hit"]:
                problems.append("来源覆盖不足")
            lines.append(
                f"| {item['id']} | {item['fraud_type']} | {item['difficulty']} | "
                f"{item['top1_type']} | {item['top1_score']:.3f} | {'；'.join(problems)} |"
            )
    lines.append("")

    lines.append("## 样本明细")
    lines.append("")
    for item in results:
        lines.append(f"### {item['id']} - {item['label']} - {item['difficulty']}")
        lines.append("")
        lines.append(f"- 期望类型：{item['fraud_type']}")
        lines.append(f"- Query：{item['query']}")
        lines.append(f"- Top-3 类型命中：{item['top3_type_hit']}")
        lines.append(f"- Top-5 类型命中：{item['top5_type_hit']}")
        lines.append(f"- Top-5 信号命中：{item['top5_signal_hit']}")
        lines.append(f"- 来源覆盖：{item['source_coverage_hit']} ({item['source_overlap']})")
        lines.append("- Top hits：")
        for hit in item["hits"][:5]:
            lines.append(f"  - {format_hit(hit)}")
        lines.append("")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Qdrant RAG retrieval quality.")
    parser.add_argument("--eval-set", type=Path, default=DEFAULT_EVAL_SET)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--config", type=Path, default=DEFAULT_TEMPLATE_PATH)
    parser.add_argument("--top-k", type=int, default=8)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = read_jsonl(args.eval_set)
    metrics, results = evaluate(rows, top_k=args.top_k, config=args.config)
    write_report(args.report, metrics, results, top_k=args.top_k)
    print(f"wrote {args.report.resolve()}")
    print(f"top3_type_accuracy={pct(metrics['top3_type_accuracy'])}")
    print(f"top5_type_accuracy={pct(metrics['top5_type_accuracy'])}")
    print(f"top5_signal_hit_rate={pct(metrics['top5_signal_hit_rate'])}")
    print(f"source_coverage_rate={pct(metrics['source_coverage_rate'])}")
    print(f"normal_avg_top1_score={metrics['normal_avg_top1_score']:.3f}")


if __name__ == "__main__":
    main()
