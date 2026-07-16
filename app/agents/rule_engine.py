from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from app.services.config_loader import DEFAULT_TEMPLATE_PATH


@dataclass(slots=True)
class FraudRule:
    rule_id: str
    label: str
    keywords: list[str]
    score: float
    script_type: str
    evidence: str
    core_keywords: list[str] = field(default_factory=list)
    context_keywords: list[str] = field(default_factory=list)
    exclude_keywords: list[str] = field(default_factory=list)
    force_rag: bool = False
    require_script_core: bool = False
    enabled: bool = True


class RuleEngine:
    def __init__(self, rules: list[FraudRule] | None = None, config_path: str | Path = DEFAULT_TEMPLATE_PATH) -> None:
        self.config_path = Path(config_path)
        self.script_core_keywords = self._load_script_core_keywords(self.config_path)
        self.rules = rules or self._load_rules(self.config_path)

    @classmethod
    def from_json_file(cls, path: str | Path) -> 'RuleEngine':
        return cls(config_path=path)

    def _load_script_core_keywords(self, path: Path) -> dict[str, list[str]]:
        raw = json.loads(path.read_text(encoding='utf-8-sig'))
        taxonomy = raw.get('fraud_taxonomy', [])
        return {item['fraud_type']: list(item.get('boundary_in', [])) for item in taxonomy}

    def _load_rules(self, path: Path) -> list[FraudRule]:
        raw = json.loads(path.read_text(encoding='utf-8-sig'))
        raw_rules = raw.get('rule_set', raw.get('rules', []))
        rules: list[FraudRule] = []
        for item in raw_rules:
            if not item.get('enabled', True):
                continue
            rules.append(
                FraudRule(
                    rule_id=item['rule_id'],
                    label=item['label'],
                    keywords=item['keywords'],
                    score=float(item['score']),
                    script_type=item['script_type'],
                    evidence=item['evidence'],
                    core_keywords=item.get('core_keywords', []),
                    context_keywords=item.get('context_keywords', []),
                    exclude_keywords=item.get('exclude_keywords', []),
                    force_rag=bool(item.get('force_rag', False)),
                    require_script_core=bool(item.get('require_script_core', False)),
                    enabled=bool(item.get('enabled', True)),
                )
            )
        return rules

    def match(self, text: str, risk_hints: list[str] | None = None) -> list[dict]:
        corpus = ' '.join([text.lower(), ' '.join(risk_hints or []).lower()])
        matches: list[dict] = []

        for rule in self.rules:
            excluded_keywords = [keyword for keyword in rule.exclude_keywords if keyword.lower() in corpus]
            if excluded_keywords:
                continue

            hit_core_keywords = [keyword for keyword in rule.core_keywords if keyword.lower() in corpus]
            hit_context_keywords = [keyword for keyword in rule.context_keywords if keyword.lower() in corpus]
            hit_keywords = [keyword for keyword in rule.keywords if keyword.lower() in corpus]

            if rule.core_keywords and not hit_core_keywords:
                continue
            if rule.context_keywords and not hit_context_keywords:
                continue

            if rule.require_script_core:
                script_core_keywords = self.script_core_keywords.get(rule.script_type, [])
                matched_script_core_keywords = [keyword for keyword in script_core_keywords if keyword.lower() in corpus]
                if script_core_keywords and not matched_script_core_keywords:
                    continue
            else:
                matched_script_core_keywords = []

            matched_keywords = self._dedupe_preserve_order(
                [
                    *matched_script_core_keywords,
                    *hit_core_keywords,
                    *hit_context_keywords,
                    *hit_keywords,
                ]
            )
            if not matched_keywords:
                continue

            matches.append(
                {
                    'rule_id': rule.rule_id,
                    'label': rule.label,
                    'score': rule.score,
                    'script_type': rule.script_type,
                    'evidence': rule.evidence,
                    'force_rag': rule.force_rag,
                    'matched_keywords': matched_keywords,
                }
            )

        matches.sort(key=lambda item: item['score'], reverse=True)
        return matches

    @staticmethod
    def _dedupe_preserve_order(values: list[str]) -> list[str]:
        seen: set[str] = set()
        unique_values: list[str] = []
        for value in values:
            if value in seen:
                continue
            seen.add(value)
            unique_values.append(value)
        return unique_values
