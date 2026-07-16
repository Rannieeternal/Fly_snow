from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from app.services.config_loader import ConfigLoader, DEFAULT_TEMPLATE_PATH


class EmbeddingService:
    """Sentence-transformers embedding wrapper for local RAG indexing and search."""

    def __init__(self, config_path: str | Path = DEFAULT_TEMPLATE_PATH) -> None:
        self.config_path = Path(config_path)
        self.loader = ConfigLoader(self.config_path)
        self.embedding_config = self.loader.section("embedding", {})
        self.cache_config = self.loader.section("cache", {})

        provider = str(self.embedding_config.get("provider", "sentence_transformers"))
        if provider != "sentence_transformers":
            raise ValueError(f"unsupported embedding provider: {provider}")

        self.model_name = str(self.embedding_config.get("model_name", "BAAI/bge-small-zh-v1.5"))
        self.device = str(self.embedding_config.get("device", "cuda"))
        self.normalize = bool(self.embedding_config.get("normalize", True))
        self.batch_size = int(self.embedding_config.get("batch_size", 32))
        self.local_files_only = bool(self.embedding_config.get("local_files_only", False))
        self._model: Any | None = None

        self._configure_cache()

    def encode(self, texts: list[str], batch_size: int | None = None) -> list[list[float]]:
        cleaned = [str(text).strip() for text in texts]
        if not cleaned:
            return []

        model = self._get_model()
        vectors = model.encode(
            cleaned,
            batch_size=batch_size or self.batch_size,
            normalize_embeddings=self.normalize,
            show_progress_bar=False,
        )
        return vectors.tolist()

    def encode_one(self, text: str) -> list[float]:
        vectors = self.encode([text])
        return vectors[0] if vectors else []

    def _get_model(self) -> Any:
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:  # pragma: no cover - depends on local env
                raise RuntimeError(
                    "sentence-transformers is not installed. Install it in anti_fraud_gpu first."
                ) from exc
            self._model = SentenceTransformer(
                self.model_name,
                device=self.device,
                local_files_only=self.local_files_only,
            )
        return self._model

    def _configure_cache(self) -> None:
        huggingface_cache = self.cache_config.get("huggingface")
        if huggingface_cache:
            os.environ.setdefault("HF_HOME", str(huggingface_cache))
            os.environ.setdefault("TRANSFORMERS_CACHE", str(Path(str(huggingface_cache)) / "transformers"))
        if self.local_files_only:
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
