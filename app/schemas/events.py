from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator


RiskLevel = Literal["low", "medium", "high", "critical"]


class PerceptionEvent(BaseModel):
    """Unified event contract produced by the perception layer."""

    session_id: str
    event_id: str = Field(default_factory=lambda: f"evt_{uuid4().hex[:12]}")
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    sources: list[str] = Field(default_factory=list)
    chat_text: str = ""
    asr_text: str = ""
    ocr_text: str = ""
    visual_tags: list[str] = Field(default_factory=list)
    entities: dict[str, list[str]] = Field(default_factory=dict)
    risk_hints: list[str] = Field(default_factory=list)
    raw_refs: dict[str, str] = Field(default_factory=dict)

    model_config = ConfigDict(extra="allow")

    @model_validator(mode="after")
    def validate_non_empty_payload(self) -> "PerceptionEvent":
        has_text = any(
            [
                self.chat_text.strip(),
                self.asr_text.strip(),
                self.ocr_text.strip(),
                bool(self.visual_tags),
                bool(self.risk_hints),
            ]
        )
        if not has_text:
            raise ValueError("PerceptionEvent must include at least one text/tag/hint signal.")
        return self


class IngestEvent(BaseModel):
    """Raw multimodal ingest contract before backend OCR/ASR enrichment."""

    session_id: str
    event_id: str = Field(default_factory=lambda: f"evt_{uuid4().hex[:12]}")
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    sources: list[str] = Field(default_factory=list)
    chat_text: str = ""
    asr_text: str = ""
    ocr_text: str = ""
    visual_tags: list[str] = Field(default_factory=list)
    entities: dict[str, list[str]] = Field(default_factory=dict)
    risk_hints: list[str] = Field(default_factory=list)
    raw_refs: dict[str, str] = Field(default_factory=dict)

    model_config = ConfigDict(extra="allow")

    @model_validator(mode="after")
    def validate_ingest_payload(self) -> "IngestEvent":
        has_payload = any(
            [
                self.chat_text.strip(),
                self.asr_text.strip(),
                self.ocr_text.strip(),
                bool(self.visual_tags),
                bool(self.risk_hints),
                bool(self.raw_refs),
            ]
        )
        if not has_payload:
            raise ValueError("IngestEvent must include text, tags, hints, or raw_refs.")
        return self


class DecisionEvent(BaseModel):
    """Risk decision contract produced by the orchestrator."""

    session_id: str
    risk_level: RiskLevel
    risk_score: float = Field(ge=0.0, le=1.0)
    script_type: str = "unknown"
    evidence: list[str] = Field(default_factory=list)
    actions: list[str] = Field(default_factory=list)
    need_rag: bool = False
    route_trace: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    model_config = ConfigDict(extra="allow")


class IngestResponse(BaseModel):
    """Perception ingest response that can be forwarded into the decision layer."""

    perception_event: PerceptionEvent
    metadata: dict[str, Any] = Field(default_factory=dict)

    model_config = ConfigDict(extra="allow")
