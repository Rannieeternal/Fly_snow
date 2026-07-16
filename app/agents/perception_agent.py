from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from app.schemas.events import PerceptionEvent
from app.services.config_loader import ConfigLoader, DEFAULT_TEMPLATE_PATH
from app.services.vlm_service import VLMService


MONEY_PATTERN = re.compile(
    r'(?<![:\d])(?:'
    r'(?:\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)(?:万|千)?(?:元|块|w)'
    r'|\d+(?:\.\d+)?%'
    r'|-?\d+\.\d{2}'
    r')(?!\d)'
)
PHONE_PATTERN = re.compile(r'(?<!\d)(1[3-9]\d{9})(?!\d)')
BANK_CARD_PATTERN = re.compile(r'(?<!\d)(\d{12,19})(?!\d)')
LINK_PATTERN = re.compile(r'(https?://\S+|www\.\S+|[A-Za-z0-9.-]+\.(?:com|cn|net|top|app)\S*)', re.IGNORECASE)
WECHAT_PATTERN = re.compile(r'(?:微信号|wxid)[:：]?\s*([A-Za-z][A-Za-z0-9_-]{5,})', re.IGNORECASE)
QQ_PATTERN = re.compile(r'(?:QQ|qq)[:：]?\s*(\d{5,12})')


class PerceptionAgent:
    """Build a normalized PerceptionEvent from raw multimodal payloads."""

    def __init__(self, config_path: str | Path = DEFAULT_TEMPLATE_PATH, vlm_service: VLMService | None = None) -> None:
        loader = ConfigLoader(config_path)
        self.config_path = Path(config_path)
        self.config = loader.section('perception_agent', {})
        self.rule_set = loader.section('rule_set', [])
        self.taxonomy = loader.section('fraud_taxonomy', [])
        self.vlm_service = vlm_service or VLMService(config_path)

        entity_schema = self.config.get('entity_schema', {})
        self.platform_vocab = entity_schema.get('platform', [])
        self.role_vocab = entity_schema.get('role', [])
        self.sensitive_vocab = entity_schema.get('sensitive', [])
        self.visual_tag_strategy = self.config.get('visual_tag_strategy', {})

    def run(self, payload: PerceptionEvent | dict[str, Any]) -> PerceptionEvent:
        raw = payload.model_dump() if isinstance(payload, PerceptionEvent) else dict(payload)
        chat_text = self._clean_text(raw.get('chat_text', ''))
        asr_text = self._clean_text(raw.get('asr_text', ''))
        ocr_text = self._clean_text(raw.get('ocr_text', ''))
        base_tags = self._normalize_list(raw.get('visual_tags', []))
        raw_refs = raw.get('raw_refs', {}) or {}
        normalized_text = ' '.join(part for part in [chat_text, asr_text, ocr_text] if part).strip()

        entities = self._extract_entities(normalized_text, raw.get('entities', {}))
        ocr_rule_tags = self._extract_ocr_rule_tags(ocr_text, normalized_text)
        vlm_tags = []
        if self.vlm_service.should_infer(
            ocr_text=ocr_text,
            normalized_text=normalized_text,
            raw_refs=raw_refs,
            base_tags=base_tags,
        ):
            vlm_tags = self.vlm_service.infer_tags(normalized_text, base_tags=base_tags)

        visual_tags = self._dedupe(base_tags + ocr_rule_tags + vlm_tags)
        visual_signal_tags = self._dedupe(base_tags + vlm_tags)
        risk_hints = self._dedupe(self._normalize_list(raw.get('risk_hints', [])) + self._extract_risk_hints(normalized_text, entities, visual_tags))
        sources = raw.get('sources') or self._infer_sources(chat_text, asr_text, ocr_text, visual_tags)

        event_kwargs: dict[str, Any] = {
            'session_id': raw['session_id'],
            'sources': sources,
            'chat_text': chat_text,
            'asr_text': asr_text,
            'ocr_text': ocr_text,
            'visual_tags': visual_tags,
            'entities': entities,
            'risk_hints': risk_hints,
            'raw_refs': raw_refs,
            'visual_signal_tags': visual_signal_tags,
        }
        if raw.get('event_id'):
            event_kwargs['event_id'] = raw['event_id']
        if raw.get('timestamp'):
            event_kwargs['timestamp'] = raw['timestamp']

        return PerceptionEvent(**event_kwargs)

    def _extract_entities(self, normalized_text: str, base_entities: dict[str, Any] | None) -> dict[str, list[str]]:
        entities: dict[str, list[str]] = {
            'money': [],
            'sensitive': [],
            'platform': [],
            'account': [],
            'link': [],
            'role': [],
        }

        for money in MONEY_PATTERN.findall(normalized_text):
            if any(ch.isdigit() for ch in money):
                entities['money'].append(money)

        for keyword in self.sensitive_vocab:
            if keyword in normalized_text:
                entities['sensitive'].append(keyword)

        for keyword in self.platform_vocab:
            if keyword in normalized_text:
                entities['platform'].append(keyword)

        for keyword in self.role_vocab:
            if keyword in normalized_text:
                entities['role'].append(keyword)

        entities['account'].extend(PHONE_PATTERN.findall(normalized_text))
        entities['account'].extend(BANK_CARD_PATTERN.findall(normalized_text))
        entities['account'].extend(WECHAT_PATTERN.findall(normalized_text))
        entities['account'].extend([f'QQ:{match}' for match in QQ_PATTERN.findall(normalized_text)])
        entities['link'].extend(LINK_PATTERN.findall(normalized_text))

        for key, values in (base_entities or {}).items():
            entities.setdefault(key, [])
            entities[key].extend(self._normalize_list(values))

        return {key: self._dedupe(values) for key, values in entities.items() if values}

    def _extract_ocr_rule_tags(self, ocr_text: str, normalized_text: str) -> list[str]:
        if not self.visual_tag_strategy.get('enabled', False):
            return []

        tags: list[str] = []
        if any(word in normalized_text for word in ('客服', '理赔', '退款', '订单', '续费')):
            tags.append('customer_service_chat')
        if any(word in normalized_text for word in ('支付', '转账', '收款', '付款', '尾款')):
            tags.append('payment_related_text')
        if any(word in normalized_text for word in ('验证码', '校验码', '短信码')):
            tags.append('verification_code_related')
        if any(word in normalized_text for word in ('银行卡', '开户行', '尾号', '收款户名', '对公账户')):
            tags.append('bank_account_related')
        if ocr_text and (LINK_PATTERN.search(ocr_text) or any(word in normalized_text for word in ('下载链接', '短链接', '点击链接'))):
            tags.append('external_link_related')
        return self._dedupe(tags)

    def _extract_risk_hints(self, normalized_text: str, entities: dict[str, list[str]], visual_tags: list[str]) -> list[str]:
        hints: list[str] = []
        if any(word in normalized_text for word in ('立刻', '马上', '立即', '尽快', '火速')):
            hints.append('催促')
        if entities.get('sensitive'):
            hints.append('索要验证码')
        if entities.get('link') or 'external_link_related' in visual_tags:
            hints.append('外部链接')
        if any(word in normalized_text for word in ('转账', '付款', '汇款', '打款', '补尾款')):
            hints.append('转账引导')
        if '银行卡' in normalized_text and any(
            word in normalized_text
            for word in ('汇款', '回款', '打款', '过账', '报表', '日结', '线上助理', '广告费', '额度')
        ):
            hints.append('借卡过账')
        if any(
            word in normalized_text
            for word in ('直播打榜', '投票打榜', '直播pk', '刷票', '女主播', '播放量', '人气', '完成一次一返')
        ):
            hints.append('刷票返利')
        if any(
            word in normalized_text
            for word in ('返还100元', '赚20元', '返还', '收益', '先支付', '支付80元', '完成后返还')
        ):
            hints.append('垫付返利')
        if any(word in normalized_text for word in ('收款码', '二维码', '扫码', '筹款', '募捐', '捐款')):
            hints.append('收款码传播')
        if any(
            word in normalized_text
            for word in (
                '帮忙转发',
                '转发转发',
                '看看朋友圈',
                '朋友圈',
                '求扩散',
                '好心人',
                '助力转发',
                '麻烦转发',
                '代为转发',
                '恳请好心人助力转发',
            )
        ):
            hints.append('代转发扩散')
        if any(word in normalized_text for word in ('保密', '不要告诉别人', '不能告诉家人', '严格保密')):
            hints.append('保密要求')
        if 'customer_service_chat' in visual_tags or 'customer_service_chat_ui' in visual_tags:
            hints.append('客服场景')
        if any(
            word in normalized_text
            for word in ('警察局', '公安局', '警局', '刑事案件', '立案调查', '协助调查', '资金调查', '指定账户')
        ):
            hints.append('公检法场景')
        if any(role in entities.get('role', []) for role in ('警察', '客服', '老师', '领导')):
            hints.append('角色冒充')
        return hints

    @staticmethod
    def _infer_sources(chat_text: str, asr_text: str, ocr_text: str, visual_tags: list[str]) -> list[str]:
        sources: list[str] = []
        if chat_text:
            sources.append('chat_text')
        if asr_text:
            sources.append('asr_text')
        if ocr_text:
            sources.append('ocr_text')
        if visual_tags:
            sources.append('visual_tags')
        return sources

    @staticmethod
    def _clean_text(value: Any) -> str:
        return str(value or '').replace('\n', ' ').strip()

    @staticmethod
    def _normalize_list(values: Any) -> list[str]:
        if values is None:
            return []
        if isinstance(values, list):
            return [str(item).strip() for item in values if str(item).strip()]
        return [str(values).strip()] if str(values).strip() else []

    @staticmethod
    def _dedupe(values: list[str]) -> list[str]:
        seen: set[str] = set()
        result: list[str] = []
        for value in values:
            if value and value not in seen:
                seen.add(value)
                result.append(value)
        return result
