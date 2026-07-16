from __future__ import annotations

from pathlib import Path
from typing import Any

from app.schemas.events import DecisionEvent, PerceptionEvent
from app.services.config_loader import ConfigLoader, DEFAULT_TEMPLATE_PATH
from app.services.risk_service import RiskFusionService


class RiskDecisionAgent:
    """Fuse stage-1 signals into a DecisionEvent-compatible decision."""

    def __init__(self, config_path: str | Path = DEFAULT_TEMPLATE_PATH, fusion_service: RiskFusionService | None = None) -> None:
        loader = ConfigLoader(config_path)
        self.decision_config = loader.section('decision_agent', {})
        self.action_policy = self.decision_config.get('action_policy', {})
        self.visual_mapping = loader.section('perception_agent', {}).get('visual_tag_strategy', {}).get('tag_to_signal_mapping', {})
        self.fusion_service = fusion_service or RiskFusionService(config_path)

    def evaluate(
        self,
        perception_event: PerceptionEvent,
        matched_rules: list[dict],
        base_score: float,
        rag_hits: list[dict],
        llm_review_result: dict[str, Any] | None,
        script_type: str,
        need_rag: bool,
        route_trace: list[str],
        evidence: list[str],
        extra_metadata: dict[str, Any] | None = None,
    ) -> DecisionEvent:
        signal_map = self._build_signal_map(perception_event)
        structure_count = len((extra_metadata or {}).get('risk_structures', []) or [])
        adjusted_base_score = min(0.85, float(base_score) + min(0.10, structure_count * 0.04))
        risk_score, risk_level = self.fusion_service.fuse(
            base_score=adjusted_base_score,
            rule_count=len(matched_rules),
            rag_hit_count=len(rag_hits),
            signal_map=signal_map,
            llm_review=llm_review_result,
        )
        safety_context = self._analyze_safety_context(perception_event)
        benign_safety_context = bool(safety_context['protective_context'] and not safety_context['risky_override'])
        if benign_safety_context:
            cap = 0.18 if safety_context['education_context'] or safety_context['protective_score'] >= 0.75 else 0.30
            risk_score = min(risk_score, cap)
            risk_level = 'low'
        elif self._is_light_suspicion_context(perception_event, safety_context, signal_map, extra_metadata or {}):
            risk_score = min(risk_score, 0.62)
            risk_level = 'medium'
        actions = self.action_policy.get(risk_level, self.action_policy.get('low', ['audit_log']))

        metadata: dict[str, Any] = {
            'matched_rule_count': len(matched_rules),
            'rag_hit_count': len(rag_hits),
            'risk_structure_count': structure_count,
            'base_score': base_score,
            'adjusted_base_score': adjusted_base_score,
            'llm_review_triggered': bool((llm_review_result or {}).get('triggered', False)),
            'llm_semantic_score': float((llm_review_result or {}).get('semantic_risk_score', 0.0)),
            'llm_evidence_strength': float((llm_review_result or {}).get('evidence_strength', 0.0)),
            'llm_ambiguity_score': float((llm_review_result or {}).get('ambiguity_score', 0.0)),
            'llm_primary_type': str((llm_review_result or {}).get('primary_type', 'unknown')),
            'llm_secondary_types': list((llm_review_result or {}).get('secondary_types', []) or []),
            'signal_map': signal_map,
            'actions': actions,
            'benign_safety_context': benign_safety_context,
            'safety_context': safety_context,
            'persist_ok': True,
        }
        if extra_metadata:
            metadata.update(extra_metadata)
        metadata['danger_index'] = self._calculate_danger_index(
            risk_score=risk_score,
            risk_level=risk_level,
            metadata=metadata,
        )
        metadata['decision_score'] = round(float(risk_score), 4)

        return DecisionEvent(
            session_id=perception_event.session_id,
            risk_level=risk_level,
            risk_score=risk_score,
            script_type=script_type,
            evidence=evidence,
            actions=actions,
            need_rag=need_rag,
            route_trace=route_trace,
            metadata=metadata,
        )

    @classmethod
    def _calculate_danger_index(cls, risk_score: float, risk_level: str, metadata: dict[str, Any]) -> int:
        """Display-only 0-100 danger index; core decisions still use risk_score."""
        bands = {
            'low': (5, 32),
            'medium': (40, 64),
            'high': (72, 89),
            'critical': (90, 98),
        }
        low, high = bands.get(risk_level, (0, 50))

        llm_semantic = cls._clamp01(metadata.get('llm_semantic_score', 0.0))
        llm_evidence = cls._clamp01(metadata.get('llm_evidence_strength', 0.0))
        llm_ambiguity = cls._clamp01(metadata.get('llm_ambiguity_score', 0.0))
        structure_component = min(1.0, float(metadata.get('risk_structure_count', 0) or 0) / 4.0)
        rule_component = min(1.0, float(metadata.get('matched_rule_count', 0) or 0) / 5.0)
        rag_component = min(1.0, float(metadata.get('rag_hit_count', 0) or 0) / 4.0)
        signal_map = dict(metadata.get('signal_map', {}) or {})
        signal_component = min(1.0, sum(1 for value in signal_map.values() if value) / 4.0)
        action_component = cls._action_severity_component(metadata)

        support = (
            cls._clamp01(risk_score) * 0.34
            + structure_component * 0.16
            + rule_component * 0.10
            + rag_component * 0.10
            + llm_semantic * 0.12
            + llm_evidence * 0.08
            + (1.0 - llm_ambiguity) * 0.04
            + signal_component * 0.04
            + action_component * 0.02
        )

        if metadata.get('benign_safety_context'):
            protective_score = cls._clamp01((metadata.get('safety_context') or {}).get('protective_score', 0.0))
            support = min(support, max(0.05, 0.45 - protective_score * 0.25))

        return int(round(low + (high - low) * cls._clamp01(support)))

    @staticmethod
    def _action_severity_component(metadata: dict[str, Any]) -> float:
        actions = set(metadata.get('actions', []) or [])
        if actions & {'emergency_alert', 'urgent_block_suggest', 'guardian_notify'}:
            return 1.0
        if actions & {'strong_alert', 'transfer_abort_suggest', 'guardian_pre_notify'}:
            return 0.75
        if actions & {'second_confirmation', 'manual_review'}:
            return 0.45
        return 0.15

    @staticmethod
    def _clamp01(value: Any) -> float:
        try:
            number = float(value or 0.0)
        except (TypeError, ValueError):
            return 0.0
        return max(0.0, min(1.0, number))

    def _build_signal_map(self, event: PerceptionEvent) -> dict[str, bool]:
        entities = event.entities or {}
        visual_signal_tags = getattr(event, 'visual_signal_tags', [])
        signal_map = {
            'sensitive_signal': bool(entities.get('sensitive')),
            'money_signal': bool(entities.get('money')),
            'link_signal': bool(entities.get('link')),
            'role_signal': bool(entities.get('role')),
            'visual_signal': bool(visual_signal_tags),
        }

        for tag in event.visual_tags:
            for signal_name in self.visual_mapping.get(tag, []):
                signal_map[signal_name] = True

        return signal_map

    @classmethod
    def _is_light_suspicion_context(
        cls,
        event: PerceptionEvent,
        safety_context: dict[str, Any],
        signal_map: dict[str, bool],
        extra_metadata: dict[str, Any],
    ) -> bool:
        text = ''.join(' '.join([event.chat_text, event.asr_text, event.ocr_text]).split())
        if not text:
            return False

        strong_terms = (
            '验证码',
            '短信码',
            '动态码',
            '密码',
            '银行卡',
            '身份证',
            '人脸识别',
            '屏幕共享',
            '共享屏幕',
            '远程控制',
            '会议软件',
            '安全账户',
            '资金清查',
            '洗钱',
            '涉案',
            '公安',
            '警察',
            '检察院',
            '法院',
            '冻结',
            '不许报警',
            '不要报警',
            '不要联系家属',
            '不能联系家属',
            '陌生链接',
            '链接',
            '二维码',
            '私人账户',
            '个人账户',
            '个人收款码',
            '备注别写',
            '别写',
        )
        if cls._phrase_hits(text, strong_terms):
            return False
        if safety_context.get('direct_risky_hits') or safety_context.get('risky_score', 0.0) >= 0.45:
            return False
        if signal_map.get('sensitive_signal') or signal_map.get('link_signal') or signal_map.get('role_signal'):
            return False

        structure_ids = {
            str(item.get('structure_id', ''))
            for item in (extra_metadata.get('risk_structures', []) or [])
            if isinstance(item, dict)
        }
        strong_structure_ids = {
            'sensitive_credential_request',
            'remote_control_request',
            'secret_online_investigation',
            'authority_investigation',
            'financial_remote_operation',
            'loan_fee_trap',
            'account_mule',
            'investment_lure',
            'game_private_trade',
            'romance_investment',
            'privacy_extortion',
            'private_account_collection',
        }
        if structure_ids & strong_structure_ids:
            return False

        mild_private_trade_terms = (
            '平台库存同步慢',
            '平台审核',
            '平台链接',
            '先登记',
            '登记一下',
            '帮你登记',
            '备注预留',
            '预留',
            '保留',
            '库存',
            '确认库存',
            '实拍',
            '序列号',
            '内部福利',
            '福利机',
            '比平台便宜',
            '价格比平台',
            '今晚之前',
            '今天可能',
        )
        small_payment_terms = (
            '小额红包',
            '20元红包',
            '二十元红包',
            '意向金',
        )
        has_mild_context = bool(cls._phrase_hits(text, mild_private_trade_terms))
        has_small_payment = bool(cls._phrase_hits(text, small_payment_terms))
        has_large_payment = bool(cls._phrase_hits(text, ('定金', '押金', '保证金', '全款', '尾款', '转账', '付款', '支付')))

        return has_mild_context and (not has_large_payment or has_small_payment)

    @classmethod
    def _analyze_safety_context(cls, event: PerceptionEvent) -> dict[str, Any]:
        text = ' '.join([event.chat_text, event.asr_text, event.ocr_text])
        compact_text = ''.join(text.split())

        education_markers = (
            '反诈宣传',
            '反诈提醒',
            '反诈知识',
            '反诈提示',
            '诈骗信号',
            '诈骗入口',
            '常见诈骗',
            '高危信号',
            '高危诈骗信号',
            '很有可能是诈骗',
            '应视为高危诈骗',
            '应认定为诈骗风险',
            '应立即挂断',
            '就要高度警惕',
            '正确做法',
            '发现账户',
            '若对方',
            '如果对方',
            '任何人以',
            '看到高佣金',
            '正规贷款不会',
            '不会通过聊天软件',
            '不会让群众',
        )
        protective_phrases = (
            '不要点击陌生链接',
            '不要点陌生链接',
            '不要相信保本承诺',
            '不要相信所谓内部通道',
            '不要相信所谓内部渠道',
            '不要通过继续充值追回',
            '不要因为日结工资',
            '不要因为佣金',
            '不要代收代转',
            '不要提供验证码',
            '不要提供密码',
            '不要提供银行卡',
            '不要把验证码告诉任何人',
            '不要点击陌生链接',
            '不需要告诉任何工作人员',
            '不需要告诉',
            '不需要发验证码',
            '不需要交费',
            '不需要付款',
            '不需要提前付款',
            '不需要转账',
            '不会索要您的密码',
            '不会索要密码',
            '不会通过私人二维码',
            '不会换私人账户',
            '不会让您转到私人账户',
            '不会让您备注',
            '不要扫陌生二维码',
            '不要扫',
            '不要转给个人账户',
            '不要转私人账户',
            '不要发给任何人',
            '不要告诉任何人',
            '不要私下收费',
            '不可以微信转给你',
            '不涉及付款',
            '不用转钱',
            '不用把验证码告诉任何人',
            '不用，物流信息',
            '不用买什么东西',
            '不收费',
            '不需要个人垫付',
            '不会推销',
            '不会私下收费',
            '不能承诺保本',
            '不能承诺保本收益',
            '不需要把钱转给客户经理',
            '不会要求转账',
            '不会要求提前付款',
            '不会要求提供验证码',
            '不会要求提供密码',
            '不会要求屏幕共享',
            '不会要求下载会议软件',
            '不会让群众转入所谓安全账户',
            '不会让群众转入安全账户',
            '不会让您转到私人账户',
            '不会要求先向个人或指定账户转账',
            '不索要验证码',
            '不索要密码',
            '停止付款',
            '停止沟通',
            '停止操作',
            '立即停止付款',
            '立即停止操作',
            '保存群聊',
            '保存支付凭证',
            '应停止操作',
            '应退出页面',
            '应立即停止付款',
            '所有交易都在官方账户内完成',
            '本人办理',
            '本人了',
            '视频确认',
            '打个视频确认',
            '家人电话确认',
            '票据',
            '确认无误',
            '按公司流程',
            '公司流程',
            '财务流程',
            '不转私人账户',
            '不转个人账户',
            '不需要个人垫付',
            '我不转私人账户',
            '所有通知都在官方群',
            '官方群',
            '只通过官方 App',
            '只通过官方App',
            '只走官方 App',
            '只走官方App',
            '只走官方渠道',
            '只走官方平台',
            '只看平台账单',
            '通过官方公众号核实',
            '通过官方渠道核实',
            '通过官方平台核实',
            '通过官方 App 查看',
            '通过官方App查看',
            '回到官方 App',
            '回到官方App',
            '官方 App 查看',
            '官方App查看',
            '拨打 110',
            '拨打110',
            '96110 核实',
            '96110核实',
            '联系银行和公安机关',
            '网点柜台办理',
            '以合同和平台账单为准',
            '以官方 App 页面为准',
            '走公司系统和财务流程',
        )

        direct_risky_phrases = (
            '把验证码发我',
            '验证码发我',
            '验证码告诉我',
            '密码告诉我',
            '发给我验证码',
            '发给我密码',
            '转到我账户',
            '转到我的账户',
            '转给我',
            '扫我的码',
            '走我这边',
            '按我发的链接',
            '点我发的链接',
            '打开我发的链接',
            '不要去官方平台查',
            '不要去派出所询问',
            '不要拨打反诈电话',
            '不要拨打110',
            '不要拨打 110',
            '不要拨打96110',
            '不要拨打 96110',
            '不能拨打反诈电话',
            '不能拨打110',
            '不能拨打 110',
            '不能拨打96110',
            '不能拨打 96110',
            '不能拨打',
            '不能外传',
            '不要联系家属',
            '不能联系家属',
            '不要联系银行',
            '不要去银行',
            '会被认定为泄露案情',
            '泄露案情',
            '暴露案情',
            '妨碍侦办',
            '妨碍调查',
            '先别视频',
            '别视频',
            '别打',
            '别让他们担心',
            '转这个临时账户',
            '备注别写',
            '转入安全账户',
            '转到安全账户',
            '集中到安全账户',
            '共享屏幕给我',
            '开启屏幕共享',
        )
        risky_structures = (
            ('bypass_platform', ('不走平台', '不要走平台', '不能走平台', '脱离平台', '私下交易', '私下处理')),
            ('private_collection', ('私人账户', '私人二维码', '个人收款码', '转到个人卡', '转个人卡', '临时账户')),
            ('advance_payment', ('先付', '先付款', '先交押金', '先交定金', '保证金', '手续费', '认证金', '先垫', '先转')),
            ('credential_request', ('验证码发', '发验证码', '告诉验证码', '支付密码', '短信动态码')),
            ('secrecy_pressure', ('保密', '涉密', '不要联系家属', '不能联系家属', '不要报警', '不能报警', '妨碍调查', '妨碍侦办', '关闭通话记录', '关闭来电提醒', '不能外传', '泄露案情', '暴露案情')),
            ('remote_control', ('下载会议软件', '开启屏幕共享', '共享屏幕')),
            ('urgency_pressure', ('十分钟', '二十分钟', '马上', '立即', '名额有限', '逾期', '截止')),
            ('verification_blocked', ('不方便接', '先别视频', '别视频', '别打', '不能拨打', '不要拨打', '不要去派出所', '不要联系银行', '不要联系家属')),
            ('evasion_note', ('备注别写', '备注不要写', '别写接待', '别写用途')),
            ('safe_account', ('安全账户', '资金清查', '资金核验', '资金清白核验')),
        )

        protective_hits = cls._phrase_hits(compact_text, protective_phrases)
        education_hits = cls._phrase_hits(compact_text, education_markers)
        direct_risky_hits = cls._phrase_hits(compact_text, direct_risky_phrases)
        risky_hits: list[str] = []
        for _, phrases in risky_structures:
            risky_hits.extend(cls._phrase_hits(compact_text, phrases))
        risky_hits = cls._dedupe(risky_hits)

        education_context = bool(education_hits)
        protective_context = bool(protective_hits) or (education_context and any(word in compact_text for word in ('不要', '不能', '不会', '停止', '核实', '警惕')))
        # Educational text often quotes risky behavior to warn against it. Do not treat
        # those quoted structures as overrides unless there is a direct instruction to act.
        risky_override = bool(
            (direct_risky_hits and not education_context)
            or (risky_hits and not education_context and not protective_hits)
        )

        protective_score = min(1.0, 0.35 + len(protective_hits) * 0.14 + len(education_hits) * 0.12)
        risky_score = min(1.0, len(risky_hits) * 0.14 + len(direct_risky_hits) * 0.22)
        return {
            'protective_context': protective_context,
            'education_context': education_context,
            'risky_override': risky_override,
            'protective_score': round(protective_score if protective_context else 0.0, 3),
            'risky_score': round(risky_score, 3),
            'protective_hits': protective_hits,
            'education_hits': education_hits,
            'risky_hits': risky_hits,
            'direct_risky_hits': direct_risky_hits,
        }

    @staticmethod
    def _phrase_hits(text: str, phrases: tuple[str, ...]) -> list[str]:
        return RiskDecisionAgent._dedupe([phrase for phrase in phrases if phrase and phrase in text])

    @staticmethod
    def _dedupe(items: list[str]) -> list[str]:
        seen: set[str] = set()
        result: list[str] = []
        for item in items:
            if item not in seen:
                seen.add(item)
                result.append(item)
        return result
