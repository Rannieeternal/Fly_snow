from __future__ import annotations

from typing import Any, TypedDict

from app.schemas.events import DecisionEvent, PerceptionEvent
from app.schemas.review import DeepSeekReviewResult, RetrievedChunk


class RuleMatch(TypedDict, total=False):
    rule_id: str
    label: str
    score: float
    script_type: str
    evidence: str
    force_rag: bool
    matched_keywords: list[str]


class OrchestratorState(TypedDict, total=False):
    raw_event: dict[str, Any]
    perception_event: PerceptionEvent
    route_trace: list[str]
    precheck_ok: bool
    normalized_text: str
    matched_rules: list[RuleMatch]
    base_score: float
    script_type: str
    need_rag: bool
    rag_hits: list[RetrievedChunk]
    need_llm_review: bool
    llm_review_result: DeepSeekReviewResult
    risk_score: float
    risk_level: str
    evidence: list[str]
    actions: list[str]
    signal_map: dict[str, bool]
    persist_ok: bool
    error: str
    decision: DecisionEvent
    metadata: dict[str, Any]
