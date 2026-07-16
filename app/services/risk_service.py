from __future__ import annotations

from pathlib import Path
from typing import Any

from app.services.config_loader import ConfigLoader, DEFAULT_TEMPLATE_PATH


DEFAULT_WEIGHTS: dict[str, float] = {
    'rule_hit_bonus_per': 0.03,
    'rule_hit_bonus_cap': 0.09,
    'rag_hit_bonus_per': 0.03,
    'rag_hit_bonus_cap': 0.06,
    'llm_semantic_score_weight': 0.18,
    'llm_type_confidence_weight': 0.0,
    'llm_evidence_strength_weight': 0.06,
    'llm_ambiguity_penalty_weight': 0.10,
    'sensitive_signal_bonus': 0.08,
    'money_signal_bonus': 0.08,
    'link_signal_bonus': 0.06,
    'role_signal_bonus': 0.05,
    'visual_signal_bonus': 0.03,
    'max_score_cap': 0.93,
}

DEFAULT_CRITICAL_CONDITIONS: dict[str, Any] = {
    'require_min_rule_hits': 2,
    'all_of': ['money_signal'],
    'any_of': ['sensitive_signal', 'link_signal', 'visual_signal'],
    'score_gte': 0.78,
}


class RiskFusionService:
    """Config-driven stage-1 risk fusion service."""

    def __init__(self, config_path: str | Path = DEFAULT_TEMPLATE_PATH) -> None:
        loader = ConfigLoader(config_path)
        decision_config = loader.section('decision_agent', {})
        thresholds = decision_config.get('thresholds', {})
        self.threshold_medium = float(thresholds.get('medium', 0.40))
        self.threshold_high = float(thresholds.get('high', 0.65))
        self.threshold_critical = float(thresholds.get('critical', 0.85))
        self.feature_weights = {**DEFAULT_WEIGHTS, **decision_config.get('feature_weights', {})}
        self.critical_conditions = {**DEFAULT_CRITICAL_CONDITIONS, **decision_config.get('critical_signal_conditions', {})}

    def fuse(
        self,
        base_score: float,
        rule_count: int,
        rag_hit_count: int,
        signal_map: dict[str, bool] | None = None,
        llm_review: dict[str, Any] | None = None,
    ) -> tuple[float, str]:
        signal_map = signal_map or {}
        llm_review = llm_review or {}
        score = float(base_score)
        score += min(self.feature_weights['rule_hit_bonus_per'] * rule_count, self.feature_weights['rule_hit_bonus_cap'])
        score += min(self.feature_weights['rag_hit_bonus_per'] * rag_hit_count, self.feature_weights['rag_hit_bonus_cap'])
        score += float(llm_review.get('semantic_risk_score', 0.0)) * self.feature_weights['llm_semantic_score_weight']
        script_type_scores = llm_review.get('script_type_scores', {})
        if isinstance(script_type_scores, dict) and script_type_scores:
            score += max(float(value) for value in script_type_scores.values()) * self.feature_weights['llm_type_confidence_weight']
        score += float(llm_review.get('evidence_strength', 0.0)) * self.feature_weights['llm_evidence_strength_weight']
        score -= float(llm_review.get('ambiguity_score', 0.0)) * self.feature_weights['llm_ambiguity_penalty_weight']

        if signal_map.get('sensitive_signal'):
            score += self.feature_weights['sensitive_signal_bonus']
        if signal_map.get('money_signal'):
            score += self.feature_weights['money_signal_bonus']
        if signal_map.get('link_signal'):
            score += self.feature_weights['link_signal_bonus']
        if signal_map.get('role_signal'):
            score += self.feature_weights['role_signal_bonus']
        if signal_map.get('visual_signal'):
            score += self.feature_weights['visual_signal_bonus']

        score = max(0.0, min(self.feature_weights['max_score_cap'], score))
        allow_critical = self._meets_critical_gate(rule_count, score, signal_map)
        level = self._score_to_level(score, allow_critical=allow_critical)

        return score, level

    def _score_to_level(self, score: float, allow_critical: bool) -> str:
        if allow_critical and score >= self.threshold_critical:
            return 'critical'
        if score >= self.threshold_high:
            return 'high'
        if score >= self.threshold_medium:
            return 'medium'
        return 'low'

    def _meets_critical_gate(self, rule_count: int, score: float, signal_map: dict[str, bool]) -> bool:
        if rule_count < int(self.critical_conditions.get('require_min_rule_hits', 999)):
            return False
        if score < float(self.critical_conditions.get('score_gte', self.threshold_critical)):
            return False

        all_of = self.critical_conditions.get('all_of', [])
        any_of = self.critical_conditions.get('any_of', [])
        if all_of and not all(signal_map.get(name, False) for name in all_of):
            return False
        if any_of and not any(signal_map.get(name, False) for name in any_of):
            return False
        return True
