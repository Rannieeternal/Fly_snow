from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from app.services.config_loader import ConfigLoader, DEFAULT_TEMPLATE_PATH


class VLMService:
    """Heuristic VLM stub for stage-1 visual tag enrichment."""

    def __init__(self, config_path: str | Path = DEFAULT_TEMPLATE_PATH) -> None:
        loader = ConfigLoader(config_path)
        strategy = loader.section('perception_agent', {}).get('visual_tag_strategy', {})
        self.enabled = bool(strategy.get('enabled', False))
        self.allowed_tags = set(strategy.get('vlm_tags', []))
        self.trigger_conditions = strategy.get('vlm_trigger_conditions', {})

    def should_infer(
        self,
        ocr_text: str,
        normalized_text: str,
        raw_refs: dict[str, str],
        base_tags: list[str] | None = None,
        risk_prejudge: float = 0.0,
    ) -> bool:
        if not self.enabled:
            return False
        if not raw_refs.get('image') and not raw_refs.get('frame'):
            return False
        if risk_prejudge >= float(self.trigger_conditions.get('risk_prejudge_gte', 1.0)):
            return True
        if len(ocr_text.strip()) <= int(self.trigger_conditions.get('ocr_text_shorter_than', 0)):
            return True

        payment_hint_words = ('转账', '付款', '支付', '收款', '银行卡', '二维码')
        document_hint_words = ('公安局', '检察院', '法院', '通缉令', '逮捕证', '冻结书')
        if self.trigger_conditions.get('image_contains_payment_hint') and any(word in normalized_text for word in payment_hint_words):
            return True
        if self.trigger_conditions.get('image_contains_document_hint') and any(word in normalized_text for word in document_hint_words):
            return True
        return False

    def infer_tags(self, normalized_text: str, base_tags: list[str] | None = None) -> list[str]:
        if not self.enabled:
            return []

        tags: list[str] = []
        base_tag_set = {str(tag).strip() for tag in (base_tags or []) if str(tag).strip()}
        chat_context = self._has_chat_context(base_tag_set)
        chat_dialog = self._looks_like_chat_dialog_text(normalized_text)
        suppress_payment_ui = chat_context and chat_dialog and not self._looks_like_payment_screen_text(normalized_text)
        suppress_bank_transfer = chat_context and chat_dialog and not self._looks_like_bank_transfer_screen_text(normalized_text)
        heuristics = {
            'payment_ui': ('转账', '付款', '支付', '收款', '支付密码'),
            'bank_transfer_page': ('银行卡', '账户', '开户行', '转到指定账户'),
            'customer_service_chat_ui': ('客服', '理赔', '退款', '订单', '续费'),
            'fake_notice': ('异常通知', '风险提示', '账号冻结', '违规处理'),
            'official_document_like': ('公安局', '检察院', '法院', '通缉令', '逮捕证', '财产冻结书'),
            'qr_payment_page': ('二维码', '扫码支付', '收款码'),
            'loan_app_ui': ('贷款', '额度', '放款', '借款', '分期'),
            'game_trade_ui': ('游戏账号', '游戏道具', '装备交易', '代练'),
        }

        for tag, keywords in heuristics.items():
            if tag == 'payment_ui' and suppress_payment_ui:
                continue
            if tag == 'bank_transfer_page' and suppress_bank_transfer:
                continue
            if tag in self.allowed_tags and any(keyword in normalized_text for keyword in keywords):
                tags.append(tag)

        return tags

    @staticmethod
    def _has_chat_context(base_tags: set[str]) -> bool:
        return bool({'chat_context_ui', 'chat_screenshot', 'mixed_screenshot', 'mobile_chat_ui', 'desktop_chat_ui'} & base_tags)

    @staticmethod
    def _looks_like_chat_dialog_text(normalized_text: str) -> bool:
        if len(normalized_text) < 40:
            return False
        markers = (
            '撤回',
            '群公告',
            '群文件',
            '@全体成员',
            '在线',
            '发送',
        )
        lowered = normalized_text.lower()
        return any(marker.lower() in lowered for marker in markers)

    @staticmethod
    def _looks_like_payment_screen_text(normalized_text: str) -> bool:
        strong_markers = (
            '支付密码',
            '付款方式',
            '确认支付',
            '订单号',
            '账单详情',
            '实付',
            '应付',
            '收款码',
            '扫码支付',
        )
        marker_hits = sum(1 for marker in strong_markers if marker in normalized_text)
        amount_like = re.search(r'(?<![:\d])-?\d+(?:\.\d{1,2})?\s*(?:元|块|¥)', normalized_text) is not None
        decimal_amount = re.search(r'(?<![:\d])-?\d+\.\d{2}(?!\d)', normalized_text) is not None
        long_numeric = re.search(r'(?<!\d)\d{8,}(?!\d)', normalized_text) is not None
        return marker_hits >= 2 or (marker_hits >= 1 and (amount_like or decimal_amount or long_numeric))

    @staticmethod
    def _looks_like_bank_transfer_screen_text(normalized_text: str) -> bool:
        strong_markers = (
            '开户行',
            '收款户名',
            '收款账号',
            '银行卡号',
            '卡号',
            '转到指定账户',
            '对公账户',
        )
        marker_hits = sum(1 for marker in strong_markers if marker in normalized_text)
        long_numeric = re.search(r'(?<!\d)\d{8,}(?!\d)', normalized_text) is not None
        return marker_hits >= 2 or (marker_hits >= 1 and long_numeric)
