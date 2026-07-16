from __future__ import annotations

from pathlib import Path
from typing import Any

from app.schemas.review import RetrievedChunk
from app.services.config_loader import ConfigLoader, DEFAULT_TEMPLATE_PATH
from app.services.embedding_service import EmbeddingService


class RAGService:
    """Qdrant-backed retrieval service for anti-fraud knowledge chunks."""

    KNOWLEDGE_SOURCE_TYPES = {"script", "intervention_advice", "legal_basis"}

    def __init__(self, config_path: str | Path = DEFAULT_TEMPLATE_PATH) -> None:
        self.config_path = Path(config_path)
        self.loader = ConfigLoader(self.config_path)
        rag_policy = self.loader.section("rag_policy", {})
        self.qdrant_config = self.loader.section("qdrant", {})

        self.enabled = bool(rag_policy.get("enable", True))
        self.default_top_k = int(rag_policy.get("top_k", 3))
        self.default_filters = list(rag_policy.get("metadata_filters", []))
        self.collection_name = str(self.qdrant_config.get("collection_name", "anti_fraud_knowledge"))

        self._embedding_service: EmbeddingService | None = None
        self._client: Any | None = None

    def retrieve(
        self,
        query_text: str,
        script_type: str,
        top_k: int = 3,
        filters: dict[str, Any] | None = None,
        collections: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        if not self.enabled:
            return []

        query_text = str(query_text or "").strip()
        if not query_text:
            return []

        effective_top_k = top_k or self.default_top_k
        effective_filters = dict(filters or {})
        candidate_type = str(script_type or "").strip()
        # Candidate type is a prior, not a hard filter. A wrong pre-judge should
        # not prevent RAG from collecting cross-type evidence.
        effective_filters.pop("fraud_type", None)
        search_top_k = max(effective_top_k, effective_top_k * 3 if candidate_type and candidate_type != "unknown" else effective_top_k)

        try:
            hits = self._retrieve_qdrant(
                query_text=query_text,
                top_k=search_top_k,
                filters=effective_filters,
                collections=collections,
            )
            if not hits and effective_filters:
                hits = self._retrieve_qdrant(
                    query_text=query_text,
                    top_k=search_top_k,
                    filters={},
                    collections=collections,
                )
        except Exception:
            return []

        hits = self._soft_rerank(hits, candidate_type=candidate_type, top_k=effective_top_k)
        normalized_hits = [self._normalize_hit(item) for item in hits]
        return [item.model_dump(mode="python") for item in normalized_hits[:effective_top_k]]

    def close(self) -> None:
        if self._client is not None and hasattr(self._client, "close"):
            self._client.close()
        self._client = None

    def _retrieve_qdrant(
        self,
        query_text: str,
        top_k: int,
        filters: dict[str, Any],
        collections: list[str] | None,
    ) -> list[dict[str, Any]]:
        query_vector = self._embedding().encode_one(query_text)
        if not query_vector:
            return []

        query_filter = self._build_qdrant_filter(filters=filters, collections=collections)
        client = self._qdrant_client()
        raw_hits = self._search(client, query_vector=query_vector, top_k=top_k, query_filter=query_filter)
        return [self._hit_to_dict(item) for item in raw_hits]

    def _embedding(self) -> EmbeddingService:
        if self._embedding_service is None:
            self._embedding_service = EmbeddingService(config_path=self.config_path)
        return self._embedding_service

    def _qdrant_client(self) -> Any:
        if self._client is not None:
            return self._client

        try:
            from qdrant_client import QdrantClient
        except ImportError as exc:  # pragma: no cover - depends on local env
            raise RuntimeError("qdrant-client is not installed.") from exc

        mode = str(self.qdrant_config.get("mode", "local"))
        if mode == "local":
            root = Path(__file__).resolve().parents[2]
            qdrant_path = root / str(self.qdrant_config.get("path", "data/qdrant"))
            self._client = QdrantClient(path=str(qdrant_path))
            return self._client

        if mode == "server":
            host = str(self.qdrant_config.get("host", "localhost"))
            port = int(self.qdrant_config.get("port", 6333))
            self._client = QdrantClient(host=host, port=port)
            return self._client

        raise ValueError(f"unsupported qdrant mode: {mode}")

    def _search(self, client: Any, query_vector: list[float], top_k: int, query_filter: Any | None) -> list[Any]:
        if hasattr(client, "query_points"):
            response = client.query_points(
                collection_name=self.collection_name,
                query=query_vector,
                query_filter=query_filter,
                limit=top_k,
                with_payload=True,
            )
            return list(getattr(response, "points", response))

        return list(
            client.search(
                collection_name=self.collection_name,
                query_vector=query_vector,
                query_filter=query_filter,
                limit=top_k,
                with_payload=True,
            )
        )

    def _build_qdrant_filter(self, filters: dict[str, Any], collections: list[str] | None) -> Any | None:
        from qdrant_client.http import models

        conditions: list[Any] = []
        source_types = self._expand_collections(collections)
        if source_types:
            conditions.append(
                models.FieldCondition(
                    key="source_type",
                    match=models.MatchAny(any=sorted(source_types)),
                )
            )

        for key, expected in filters.items():
            if expected in (None, "", [], {}):
                continue
            if key not in {"source_type", "fraud_type", "stage", "region", "version"}:
                continue
            if isinstance(expected, (list, tuple, set)):
                values = [str(item) for item in expected if str(item).strip()]
                if values:
                    conditions.append(models.FieldCondition(key=key, match=models.MatchAny(any=values)))
            else:
                conditions.append(models.FieldCondition(key=key, match=models.MatchValue(value=str(expected))))

        return models.Filter(must=conditions) if conditions else None

    def _expand_collections(self, collections: list[str] | None) -> set[str]:
        if not collections:
            return set()

        source_types: set[str] = set()
        for item in collections:
            value = str(item).strip()
            if not value:
                continue
            if value == "knowledge":
                source_types.update(self.KNOWLEDGE_SOURCE_TYPES)
            else:
                source_types.add(value)
        return source_types

    @staticmethod
    def _soft_rerank(hits: list[dict[str, Any]], candidate_type: str, top_k: int) -> list[dict[str, Any]]:
        if not hits:
            return []

        candidate_type = str(candidate_type or "").strip()
        reranked: list[dict[str, Any]] = []
        for index, hit in enumerate(hits):
            item = dict(hit)
            original_score = float(item.get("score", 0.0) or 0.0)
            adjusted_score = original_score
            if candidate_type and candidate_type != "unknown" and item.get("fraud_type") == candidate_type:
                adjusted_score += 0.06
            if item.get("source_type") == "case":
                adjusted_score += 0.02
            item["score"] = max(0.0, min(1.0, adjusted_score))
            item.setdefault("metadata", {})
            item["metadata"] = {
                **dict(item.get("metadata", {}) or {}),
                "original_score": round(original_score, 6),
                "candidate_type_prior": candidate_type,
                "rerank_index": index,
            }
            reranked.append(item)

        reranked.sort(key=lambda item: (float(item.get("score", 0.0)), -int(item.get("metadata", {}).get("rerank_index", 0))), reverse=True)
        return reranked[:top_k]

    @staticmethod
    def _hit_to_dict(hit: Any) -> dict[str, Any]:
        payload = dict(getattr(hit, "payload", None) or {})
        score = float(getattr(hit, "score", 0.0) or 0.0)
        score = max(0.0, min(1.0, score))
        return {
            "chunk_id": payload.get("chunk_id", ""),
            "score": score,
            "source_type": payload.get("source_type", "knowledge"),
            "fraud_type": payload.get("fraud_type", "unknown"),
            "stage": payload.get("stage", "general"),
            "content": payload.get("text", ""),
            "metadata": {
                **dict(payload.get("metadata", {}) or {}),
                "doc_id": payload.get("doc_id", ""),
                "title": payload.get("title", ""),
                "region": payload.get("region", ""),
                "version": payload.get("version", ""),
                "keywords": payload.get("keywords", []),
                "risk_signals": payload.get("risk_signals", []),
                "suggestion": payload.get("suggestion", ""),
            },
        }

    @staticmethod
    def _normalize_hit(item: dict[str, Any]) -> RetrievedChunk:
        metadata = dict(item.get("metadata", {}))
        return RetrievedChunk(
            chunk_id=str(item.get("chunk_id", "")),
            score=float(item.get("score", 0.0)),
            source_type=str(item.get("source_type", "knowledge")),
            content=str(item.get("content", "")).strip(),
            fraud_type=str(item.get("fraud_type", "unknown")),
            stage=str(item.get("stage", "general")),
            metadata=metadata,
        )
