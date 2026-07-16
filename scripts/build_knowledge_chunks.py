from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "config" / "agent_requirements_template.json"
DEFAULT_INPUTS = [
    ROOT / "data" / "knowledge" / "fraud_cases.jsonl",
    ROOT / "data" / "knowledge" / "fraud_scripts.jsonl",
    ROOT / "data" / "knowledge" / "intervention_tips.jsonl",
    ROOT / "data" / "knowledge" / "laws_and_policies.jsonl",
]
DEFAULT_OUTPUT = ROOT / "data" / "knowledge" / "knowledge_chunks.jsonl"
DEFAULT_REGION = "unknown"
DEFAULT_VERSION = "v1"


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        raise FileNotFoundError(path)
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


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def list_text(value: Any) -> str:
    if not value:
        return ""
    if isinstance(value, list):
        return "、".join(str(item).strip() for item in value if str(item).strip())
    return str(value).strip()


def normalize_keywords(row: dict[str, Any]) -> list[str]:
    keywords: list[str] = []
    for key in ("keywords", "risk_signals", "trigger_signals", "applicable_scene"):
        value = row.get(key)
        if isinstance(value, list):
            keywords.extend(str(item).strip() for item in value if str(item).strip())
    seen: set[str] = set()
    result: list[str] = []
    for item in keywords:
        if item not in seen:
            seen.add(item)
            result.append(item)
    return result[:20]


def split_cn_text(text: str, min_size: int = 400, max_size: int = 700) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    if not text or len(text) <= max_size:
        return [text] if text else []

    sentences = [item for item in re.split(r"(?<=[。！？；])", text) if item]
    chunks: list[str] = []
    current = ""
    for sentence in sentences:
        if current and len(current) + len(sentence) > max_size:
            chunks.append(current.strip())
            current = sentence
        else:
            current += sentence
        if len(current) >= min_size:
            chunks.append(current.strip())
            current = ""
    if current.strip():
        if chunks and len(current) < min_size // 2:
            chunks[-1] = (chunks[-1] + current).strip()
        else:
            chunks.append(current.strip())
    return chunks


def base_chunk(
    *,
    row: dict[str, Any],
    chunk_index: int,
    source_type: str,
    fraud_type: str,
    stage: str,
    text: str,
    region: str,
    version: str,
) -> dict[str, Any]:
    doc_id = str(row["id"])
    return {
        "doc_id": doc_id,
        "chunk_id": f"{doc_id}_chunk_{chunk_index:03d}",
        "source_type": source_type,
        "fraud_type": fraud_type,
        "stage": stage or "general",
        "region": str(row.get("region") or region),
        "version": str(row.get("version") or version),
        "text": text.strip(),
        "title": str(row.get("title") or row.get("name") or ""),
        "keywords": normalize_keywords(row),
        "risk_signals": row.get("risk_signals", row.get("trigger_signals", [])),
        "suggestion": str(row.get("suggestion") or row.get("disposal_advice") or row.get("report_advice") or ""),
        "metadata": {
            "source_id": doc_id,
            "source_url": row.get("source_url", ""),
            "created_at": row.get("created_at", ""),
        },
    }


def build_case_chunks(row: dict[str, Any], region: str, version: str) -> list[dict[str, Any]]:
    text = "\n".join(
        item
        for item in [
            f"案例标题：{row.get('title', '')}",
            f"诈骗类型：{row.get('fraud_type', '')}",
            f"阶段：{row.get('stage', '')}",
            f"案例内容：{row.get('content', '')}",
            f"风险信号：{list_text(row.get('risk_signals'))}",
            f"处置建议：{row.get('suggestion', '')}",
        ]
        if item and not item.endswith("：")
    )
    chunks = split_cn_text(text)
    return [
        base_chunk(
            row=row,
            chunk_index=index,
            source_type="case",
            fraud_type=str(row.get("fraud_type", "")),
            stage=str(row.get("stage", "general")),
            text=chunk,
            region=region,
            version=version,
        )
        for index, chunk in enumerate(chunks, start=1)
    ]


def build_script_chunk(row: dict[str, Any], region: str, version: str) -> dict[str, Any]:
    text = "\n".join(
        item
        for item in [
            f"高频话术：{row.get('content', '')}",
            f"诈骗类型：{row.get('fraud_type', '')}",
            f"阶段：{row.get('stage', '')}",
            f"话术层级：{row.get('script_level', '')}",
            f"风险信号：{list_text(row.get('risk_signals'))}",
            f"关键词：{list_text(row.get('keywords'))}",
            f"处置建议：{row.get('suggestion', '')}",
        ]
        if item and not item.endswith("：")
    )
    return base_chunk(
        row=row,
        chunk_index=1,
        source_type="script",
        fraud_type=str(row.get("fraud_type", "")),
        stage=str(row.get("stage", "general")),
        text=text,
        region=region,
        version=version,
    )


def build_intervention_chunk(row: dict[str, Any], region: str, version: str) -> dict[str, Any]:
    text = "\n".join(
        item
        for item in [
            f"干预建议类型：{row.get('fraud_type', '')}",
            f"风险等级：{row.get('risk_level', '')}",
            f"阶段：{row.get('stage', '')}",
            f"触发信号：{list_text(row.get('trigger_signals'))}",
            f"弹窗提醒：{row.get('popup_text', '')}",
            f"报告建议：{row.get('report_advice', '')}",
            f"监护人通知：{row.get('guardian_notice', '')}",
            f"立即处置动作：{list_text(row.get('immediate_actions'))}",
        ]
        if item and not item.endswith("：")
    )
    chunk = base_chunk(
        row=row,
        chunk_index=1,
        source_type="intervention_advice",
        fraud_type=str(row.get("fraud_type", "")),
        stage=str(row.get("stage", "general")),
        text=text,
        region=region,
        version=version,
    )
    chunk["metadata"]["risk_level"] = row.get("risk_level", "")
    chunk["metadata"]["target_user"] = row.get("target_user", "")
    return chunk


def build_legal_chunks(row: dict[str, Any], region: str, version: str) -> list[dict[str, Any]]:
    related_types = row.get("related_fraud_types") or ["general"]
    chunks: list[dict[str, Any]] = []
    for index, fraud_type in enumerate(related_types, start=1):
        text = "\n".join(
            item
            for item in [
                f"法律依据：{row.get('name', '')} {row.get('article', '')}",
                f"关联诈骗类型：{fraud_type}",
                f"适用场景：{list_text(row.get('applicable_scene'))}",
                f"简化说明：{row.get('summary', '')}",
                f"报告引用：{row.get('report_text', '')}",
                f"处置提醒：{row.get('disposal_advice', '')}",
            ]
            if item and not item.endswith("：")
        )
        chunk = base_chunk(
            row=row,
            chunk_index=index,
            source_type="legal_basis",
            fraud_type=str(fraud_type),
            stage=str(row.get("article") or row.get("legal_type") or "general"),
            text=text,
            region=region,
            version=version,
        )
        chunk["metadata"]["legal_type"] = row.get("legal_type", "")
        chunk["metadata"]["legal_name"] = row.get("name", "")
        chunks.append(chunk)
    return chunks


def validate_source_row(row: dict[str, Any], taxonomy: set[str], source_path: Path) -> None:
    source_type = row.get("source_type")
    if not row.get("id"):
        raise ValueError(f"{source_path}: row missing id")
    if source_type in {"case", "script", "intervention_advice"}:
        fraud_type = row.get("fraud_type")
        if fraud_type not in taxonomy:
            raise ValueError(f"{source_path}: {row['id']} has unknown fraud_type: {fraud_type}")
    if source_type == "legal_basis":
        for fraud_type in row.get("related_fraud_types", []):
            if fraud_type not in taxonomy:
                raise ValueError(f"{source_path}: {row['id']} has unknown related_fraud_type: {fraud_type}")


def build_chunks(input_paths: list[Path], config_path: Path, region: str, version: str) -> list[dict[str, Any]]:
    config = read_json(config_path)
    taxonomy = {str(item["fraud_type"]) for item in config.get("fraud_taxonomy", [])}
    if not taxonomy:
        raise ValueError(f"{config_path}: fraud_taxonomy is empty")

    chunks: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for path in input_paths:
        for row in read_jsonl(path):
            row_id = str(row.get("id", ""))
            if row_id in seen_ids:
                raise ValueError(f"duplicate source id: {row_id}")
            seen_ids.add(row_id)
            validate_source_row(row, taxonomy, path)

            source_type = row.get("source_type")
            if source_type == "case":
                chunks.extend(build_case_chunks(row, region=region, version=version))
            elif source_type == "script":
                chunks.append(build_script_chunk(row, region=region, version=version))
            elif source_type == "intervention_advice":
                chunks.append(build_intervention_chunk(row, region=region, version=version))
            elif source_type == "legal_basis":
                chunks.extend(build_legal_chunks(row, region=region, version=version))
            else:
                raise ValueError(f"{path}: {row_id} has unsupported source_type: {source_type}")

    chunk_ids = [chunk["chunk_id"] for chunk in chunks]
    duplicate_chunks = [item for item, count in Counter(chunk_ids).items() if count > 1]
    if duplicate_chunks:
        raise ValueError(f"duplicate chunk_id values: {duplicate_chunks[:5]}")

    empty_text = [chunk["chunk_id"] for chunk in chunks if not chunk["text"].strip()]
    if empty_text:
        raise ValueError(f"empty chunk text: {empty_text[:5]}")

    return chunks


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build normalized anti-fraud knowledge chunks JSONL.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--region", default=DEFAULT_REGION)
    parser.add_argument("--version", default=DEFAULT_VERSION)
    parser.add_argument("--input", dest="inputs", type=Path, action="append", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    inputs = args.inputs or DEFAULT_INPUTS
    chunks = build_chunks(
        input_paths=[path.resolve() for path in inputs],
        config_path=args.config.resolve(),
        region=args.region,
        version=args.version,
    )
    write_jsonl(args.output.resolve(), chunks)

    counts = Counter(chunk["source_type"] for chunk in chunks)
    print(f"wrote {args.output.resolve()}")
    print(f"total_chunks={len(chunks)}")
    for source_type, count in sorted(counts.items()):
        print(f"{source_type}={count}")


if __name__ == "__main__":
    main()
