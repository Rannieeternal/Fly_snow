from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class RetrievedChunk(BaseModel):
    """Normalized retrieval hit used by vector-RAG and downstream review."""

    chunk_id: str
    score: float = Field(ge=0.0, le=1.0)
    source_type: str
    content: str
    fraud_type: str = "unknown"
    stage: str = "general"
    metadata: dict[str, Any] = Field(default_factory=dict)

    model_config = ConfigDict(extra="allow")


class DeepSeekReviewResult(BaseModel):
    """Structured output for stage-2 DeepSeek semantic review."""

    triggered: bool = False
    provider: str = "deepseek_review"
    semantic_risk_score: float = Field(default=0.0, ge=0.0, le=1.0)
    primary_type: str = "unknown"
    secondary_types: list[str] = Field(default_factory=list)
    script_type_scores: dict[str, float] = Field(default_factory=dict)
    evidence_strength: float = Field(default=0.0, ge=0.0, le=1.0)
    ambiguity_score: float = Field(default=0.0, ge=0.0, le=1.0)
    reasons: list[str] = Field(default_factory=list)
    retrieved_chunk_ids: list[str] = Field(default_factory=list)
    cache_hit: bool = False

    model_config = ConfigDict(extra="allow")


# Backward-compatible alias for older tests and imports.
QwenReviewResult = DeepSeekReviewResult
