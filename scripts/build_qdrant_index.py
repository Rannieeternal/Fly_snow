from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any
from uuid import uuid5, NAMESPACE_URL


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.services.config_loader import ConfigLoader, DEFAULT_TEMPLATE_PATH
from app.services.embedding_service import EmbeddingService


DEFAULT_CHUNKS = ROOT / "data" / "knowledge" / "knowledge_chunks.jsonl"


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


def get_qdrant_client(qdrant_config: dict[str, Any]):
    try:
        from qdrant_client import QdrantClient
    except ImportError as exc:  # pragma: no cover - depends on local env
        raise RuntimeError("qdrant-client is not installed. Install it in anti_fraud_gpu first.") from exc

    mode = str(qdrant_config.get("mode", "local"))
    if mode == "local":
        qdrant_path = ROOT / str(qdrant_config.get("path", "data/qdrant"))
        qdrant_path.parent.mkdir(parents=True, exist_ok=True)
        return QdrantClient(path=str(qdrant_path))
    if mode == "server":
        host = str(qdrant_config.get("host", "localhost"))
        port = int(qdrant_config.get("port", 6333))
        return QdrantClient(host=host, port=port)
    raise ValueError(f"unsupported qdrant mode: {mode}")


def distance_from_config(value: str):
    from qdrant_client.http import models

    normalized = value.strip().lower()
    if normalized == "cosine":
        return models.Distance.COSINE
    if normalized == "dot":
        return models.Distance.DOT
    if normalized in {"euclid", "euclidean"}:
        return models.Distance.EUCLID
    raise ValueError(f"unsupported qdrant distance: {value}")


def recreate_collection(client: Any, collection_name: str, vector_size: int, distance: str) -> None:
    from qdrant_client.http import models

    vectors_config = models.VectorParams(size=vector_size, distance=distance_from_config(distance))
    if hasattr(client, "collection_exists") and client.collection_exists(collection_name):
        client.delete_collection(collection_name)
    client.create_collection(collection_name=collection_name, vectors_config=vectors_config)


def point_id(chunk_id: str) -> str:
    return str(uuid5(NAMESPACE_URL, f"anti_fraud_knowledge:{chunk_id}"))


def build_payload(chunk: dict[str, Any]) -> dict[str, Any]:
    return {
        "doc_id": chunk["doc_id"],
        "chunk_id": chunk["chunk_id"],
        "source_type": chunk["source_type"],
        "fraud_type": chunk["fraud_type"],
        "stage": chunk["stage"],
        "region": chunk["region"],
        "version": chunk["version"],
        "text": chunk["text"],
        "title": chunk.get("title", ""),
        "keywords": chunk.get("keywords", []),
        "risk_signals": chunk.get("risk_signals", []),
        "suggestion": chunk.get("suggestion", ""),
        "metadata": chunk.get("metadata", {}),
    }


def upsert_batches(
    *,
    client: Any,
    collection_name: str,
    chunks: list[dict[str, Any]],
    embedding_service: EmbeddingService,
    batch_size: int,
) -> None:
    from qdrant_client.http import models

    total = len(chunks)
    for start in range(0, total, batch_size):
        batch = chunks[start : start + batch_size]
        texts = [chunk["text"] for chunk in batch]
        vectors = embedding_service.encode(texts, batch_size=batch_size)
        points = [
            models.PointStruct(
                id=point_id(chunk["chunk_id"]),
                vector=vector,
                payload=build_payload(chunk),
            )
            for chunk, vector in zip(batch, vectors, strict=True)
        ]
        client.upsert(collection_name=collection_name, points=points)
        print(f"upserted {min(start + len(batch), total)}/{total}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build local Qdrant index from normalized knowledge chunks.")
    parser.add_argument("--config", type=Path, default=DEFAULT_TEMPLATE_PATH)
    parser.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS)
    parser.add_argument("--recreate", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--limit", type=int, default=0, help="Limit chunks for smoke tests. 0 means all chunks.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    loader = ConfigLoader(args.config)
    qdrant_config = loader.section("qdrant", {})
    embedding_config = loader.section("embedding", {})

    collection_name = str(qdrant_config.get("collection_name", "anti_fraud_knowledge"))
    vector_size = int(qdrant_config.get("vector_size", 512))
    distance = str(qdrant_config.get("distance", "Cosine"))
    batch_size = int(embedding_config.get("batch_size", 32))

    chunks = read_jsonl(args.chunks)
    if args.limit > 0:
        chunks = chunks[: args.limit]
    if not chunks:
        raise ValueError(f"no chunks found in {args.chunks}")

    client = get_qdrant_client(qdrant_config)
    if args.recreate:
        recreate_collection(client, collection_name, vector_size, distance)

    embedding_service = EmbeddingService(config_path=args.config)
    upsert_batches(
        client=client,
        collection_name=collection_name,
        chunks=chunks,
        embedding_service=embedding_service,
        batch_size=batch_size,
    )
    print(f"collection={collection_name}")
    print(f"points={len(chunks)}")


if __name__ == "__main__":
    main()
