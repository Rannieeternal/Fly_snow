from __future__ import annotations

from pathlib import Path
from typing import Any

from langgraph.graph import END, START, StateGraph

from app.agents.perception_agent import PerceptionAgent
from app.agents.deepseek_review_agent import DeepSeekReviewAgent
from app.agents.risk_decision_agent import RiskDecisionAgent
from app.agents.rule_engine import RuleEngine
from app.agents.risk_structure_detector import RiskStructureDetector
from app.schemas.events import DecisionEvent, PerceptionEvent
from app.schemas.state import OrchestratorState
from app.services.config_loader import ConfigLoader, DEFAULT_TEMPLATE_PATH
from app.services.persistence_service import PersistenceService
from app.services.rag_service import RAGService


class OrchestratorAgent:
    """LangGraph-based session orchestrator with rule, RAG and LLM review hooks."""

    def __init__(
        self,
        rule_engine: RuleEngine | None = None,
        rag_service: RAGService | None = None,
        perception_agent: PerceptionAgent | None = None,
        risk_decision_agent: RiskDecisionAgent | None = None,
        deepseek_review_agent: DeepSeekReviewAgent | None = None,
        qwen_review_agent: DeepSeekReviewAgent | None = None,
        persistence_service: PersistenceService | None = None,
        config_path: str | Path = DEFAULT_TEMPLATE_PATH,
    ) -> None:
        self.config_path = Path(config_path)
        self.loader = ConfigLoader(self.config_path)
        self.rag_policy = self.loader.section('rag_policy', {})
        self.intent_rule_scoring = self.loader.section('intent_rule_scoring', {})
        self.llm_review_config = self.loader.section('llm_review', {})
        self.rule_engine = rule_engine or RuleEngine(config_path=self.config_path)
        self.risk_structure_detector = RiskStructureDetector()
        self.rag_service = rag_service or RAGService(config_path=self.config_path)
        self.perception_agent = perception_agent or PerceptionAgent(config_path=self.config_path)
        self.risk_decision_agent = risk_decision_agent or RiskDecisionAgent(config_path=self.config_path)
        self.deepseek_review_agent = deepseek_review_agent or qwen_review_agent or DeepSeekReviewAgent(config_path=self.config_path)
        self.persistence_service = persistence_service or PersistenceService()
        self.graph = self._build_graph()

    def run(self, event: PerceptionEvent | dict) -> DecisionEvent:
        raw_event = event.model_dump() if isinstance(event, PerceptionEvent) else dict(event)
        initial_state: OrchestratorState = {
            'raw_event': raw_event,
            'route_trace': [],
        }
        final_state = self.graph.invoke(initial_state)
        return final_state['decision']

    def _build_graph(self):
        workflow = StateGraph(OrchestratorState)

        workflow.add_node('node_precheck', self._node_precheck)
        workflow.add_node('node_fail', self._node_fail)
        workflow.add_node('node_perception', self._node_perception)
        workflow.add_node('node_intent', self._node_intent)
        workflow.add_node('node_rag', self._node_rag)
        workflow.add_node('node_llm_review', self._node_llm_review)
        workflow.add_node('node_risk_decision', self._node_risk_decision)
        workflow.add_node('node_persist', self._node_persist)

        workflow.add_edge(START, 'node_precheck')
        workflow.add_conditional_edges(
            'node_precheck',
            self._route_after_precheck,
            {
                'node_perception': 'node_perception',
                'node_fail': 'node_fail',
            },
        )
        workflow.add_edge('node_fail', END)
        workflow.add_edge('node_perception', 'node_intent')
        workflow.add_conditional_edges(
            'node_intent',
            self._route_after_intent,
            {
                'node_rag': 'node_rag',
                'node_llm_review': 'node_llm_review',
                'node_risk_decision': 'node_risk_decision',
            },
        )
        workflow.add_conditional_edges(
            'node_rag',
            self._route_after_rag,
            {
                'node_llm_review': 'node_llm_review',
                'node_risk_decision': 'node_risk_decision',
            },
        )
        workflow.add_edge('node_llm_review', 'node_risk_decision')
        workflow.add_edge('node_risk_decision', 'node_persist')
        workflow.add_edge('node_persist', END)

        return workflow.compile()

    @staticmethod
    def _route_after_precheck(state: OrchestratorState) -> str:
        return 'node_perception' if state.get('precheck_ok') else 'node_fail'

    @staticmethod
    def _route_after_intent(state: OrchestratorState) -> str:
        if state.get('need_rag'):
            return 'node_rag'
        if state.get('need_llm_review'):
            return 'node_llm_review'
        return 'node_risk_decision'

    @staticmethod
    def _route_after_rag(state: OrchestratorState) -> str:
        return 'node_llm_review' if state.get('need_llm_review') else 'node_risk_decision'

    def _node_precheck(self, state: OrchestratorState) -> OrchestratorState:
        raw_event = state.get('raw_event', {})
        route_trace = [*state.get('route_trace', []), 'PRECHECK']

        has_session = bool(str(raw_event.get('session_id', '')).strip())
        has_signal = any(
            [
                bool(str(raw_event.get('chat_text', '')).strip()),
                bool(str(raw_event.get('asr_text', '')).strip()),
                bool(str(raw_event.get('ocr_text', '')).strip()),
                bool(raw_event.get('risk_hints')),
                bool(raw_event.get('visual_tags')),
                bool(raw_event.get('raw_refs')),
            ]
        )
        precheck_ok = has_session and has_signal
        update: OrchestratorState = {'route_trace': route_trace, 'precheck_ok': precheck_ok}
        if not precheck_ok:
            update['error'] = 'Invalid event: missing session_id or usable perception signals.'
        return update

    def _node_fail(self, state: OrchestratorState) -> OrchestratorState:
        route_trace = [*state.get('route_trace', []), 'FAIL']
        session_id = str(state.get('raw_event', {}).get('session_id', 'invalid'))
        decision = DecisionEvent(
            session_id=session_id,
            risk_level='low',
            risk_score=0.0,
            script_type='invalid_event',
            evidence=[state.get('error', 'invalid input')],
            actions=['manual_review'],
            need_rag=False,
            route_trace=route_trace,
            metadata={'persist_ok': False},
        )
        return {'route_trace': route_trace, 'decision': decision, 'persist_ok': False}

    def _node_perception(self, state: OrchestratorState) -> OrchestratorState:
        route_trace = [*state.get('route_trace', []), 'PERCEPTION']
        perception_event = self.perception_agent.run(state['raw_event'])
        normalized_text = ' '.join(
            [
                perception_event.chat_text.strip(),
                perception_event.asr_text.strip(),
                perception_event.ocr_text.strip(),
                ' '.join(perception_event.risk_hints),
                ' '.join(perception_event.visual_tags),
            ]
        ).strip()
        return {
            'route_trace': route_trace,
            'perception_event': perception_event,
            'normalized_text': normalized_text,
            'metadata': {
                **state.get('metadata', {}),
                'event_id': perception_event.event_id,
                'event_timestamp': perception_event.timestamp.isoformat(),
                'sources': list(perception_event.sources or []),
                'raw_refs': dict(perception_event.raw_refs or {}),
            },
        }

    def _node_intent(self, state: OrchestratorState) -> OrchestratorState:
        route_trace = [*state.get('route_trace', []), 'INTENT_PREJUDGE']
        event = state['perception_event']
        normalized_text = state.get('normalized_text', '')
        all_matches = self.rule_engine.match(normalized_text, event.risk_hints)
        risk_structures = self.risk_structure_detector.detect(normalized_text)
        structure_matches = self._risk_structures_to_rule_matches(risk_structures)
        all_matches = [*all_matches, *structure_matches]
        script_type, matches, cross_script_matches = self._select_primary_script_matches(all_matches)
        base_score = self._calculate_base_score(matches)
        trigger = self.rag_policy.get('trigger_conditions', {})
        need_rag = bool(any(item['force_rag'] for item in matches) and trigger.get('rule_force_rag', True))
        if base_score >= float(trigger.get('base_score_gte', 0.55)):
            need_rag = True

        signal_count = self._count_review_signals(event)
        risk_hint_count = len(event.risk_hints or [])
        need_llm_review = self._should_run_llm_review(
            event=event,
            base_score=base_score,
            matched_rule_count=len(matches),
            cross_script_rule_count=len(cross_script_matches),
            need_rag=need_rag,
            signal_count=signal_count,
        )
        if self._should_force_llm_for_semantic_pattern(normalized_text):
            need_llm_review = True
        if self._should_force_rag_for_semantic_review(
            normalized_text=normalized_text,
            script_type=script_type,
            risk_hint_count=risk_hint_count,
            signal_count=signal_count,
            need_llm_review=need_llm_review,
        ):
            need_rag = True

        evidence = [item['evidence'] for item in matches[:3]] or ['未命中强风险规则，暂按低风险路径处理。']
        metadata = {
            **state.get('metadata', {}),
            'cross_script_rule_count': len(cross_script_matches),
            'review_signal_count': signal_count,
            'risk_hint_count': risk_hint_count,
            'risk_structures': [
                {
                    'structure_id': item.structure_id,
                    'label': item.label,
                    'score': item.score,
                    'candidate_type': item.candidate_type,
                    'matched_terms': item.matched_terms,
                }
                for item in risk_structures
            ],
        }
        return {
            'route_trace': route_trace,
            'matched_rules': matches,
            'base_score': base_score,
            'script_type': script_type,
            'need_rag': need_rag,
            'need_llm_review': need_llm_review,
            'evidence': evidence,
            'metadata': metadata,
        }

    def _node_rag(self, state: OrchestratorState) -> OrchestratorState:
        route_trace = [*state.get('route_trace', []), 'RAG_RETRIEVE']
        event = state['perception_event']
        collections = list(self.llm_review_config.get('rag_collections', []))
        hits = self.rag_service.retrieve(
            query_text=state.get('normalized_text', ''),
            script_type=state.get('script_type', 'unknown'),
            top_k=int(self.rag_policy.get('top_k', 3)),
            filters=self._build_rag_filters(event, state.get('script_type', 'unknown')),
            collections=collections,
        )
        evidence = [*state.get('evidence', [])]
        for item in hits[:2]:
            evidence.append(f"RAG[{item.get('source_type', 'knowledge')}]: {item.get('content', '')}")
        metadata = {
            **state.get('metadata', {}),
            'rag_collections': collections,
            'rag_filter_keys': sorted(self._build_rag_filters(event, state.get('script_type', 'unknown')).keys()),
        }
        return {'route_trace': route_trace, 'rag_hits': hits, 'evidence': evidence, 'metadata': metadata}

    def _node_llm_review(self, state: OrchestratorState) -> OrchestratorState:
        route_trace = [*state.get('route_trace', []), 'LLM_REVIEW']
        event = state['perception_event']
        cross_script_rule_count = int(state.get('metadata', {}).get('cross_script_rule_count', 0))
        review_result = self.deepseek_review_agent.review(
            perception_event=event,
            normalized_text=state.get('normalized_text', ''),
            script_type=state.get('script_type', 'unknown'),
            matched_rules=state.get('matched_rules', []),
            rag_hits=state.get('rag_hits', []),
            cross_script_rule_count=cross_script_rule_count,
        )
        evidence = [*state.get('evidence', [])]
        for reason in review_result.reasons[:2]:
            evidence.append(f"LLM: {reason}")
        metadata = {
            **state.get('metadata', {}),
            'llm_review_provider': review_result.provider,
            'llm_review_cache_hit': bool(getattr(review_result, 'cache_hit', False)),
        }
        return {
            'route_trace': route_trace,
            'llm_review_result': review_result,
            'evidence': evidence,
            'metadata': metadata,
        }

    def _node_risk_decision(self, state: OrchestratorState) -> OrchestratorState:
        route_trace = [*state.get('route_trace', []), 'RISK_DECISION']
        review_result = state.get('llm_review_result')
        review_payload = review_result.model_dump(mode='python') if hasattr(review_result, 'model_dump') else review_result
        resolved_script_type = self._resolve_final_script_type(
            initial_script_type=state.get('script_type', 'unknown'),
            rag_hits=state.get('rag_hits', []),
            llm_review_result=review_payload,
        )
        secondary_types = self._resolve_secondary_types(
            primary_type=resolved_script_type,
            initial_script_type=state.get('script_type', 'unknown'),
            matched_rules=state.get('matched_rules', []),
            rag_hits=state.get('rag_hits', []),
            llm_review_result=review_payload,
        )
        decision = self.risk_decision_agent.evaluate(
            perception_event=state['perception_event'],
            matched_rules=state.get('matched_rules', []),
            base_score=state.get('base_score', 0.0),
            rag_hits=state.get('rag_hits', []),
            llm_review_result=review_payload,
            script_type=resolved_script_type,
            need_rag=state.get('need_rag', False),
            route_trace=route_trace,
            evidence=state.get('evidence', []),
            extra_metadata={
                **state.get('metadata', {}),
                'initial_script_type': state.get('script_type', 'unknown'),
                'resolved_script_type': resolved_script_type,
                'primary_type': resolved_script_type,
                'secondary_types': secondary_types,
            },
        )
        return {
            'route_trace': route_trace,
            'risk_score': decision.risk_score,
            'risk_level': decision.risk_level,
            'actions': decision.actions,
            'decision': decision,
        }

    def _select_primary_script_matches(self, matches: list[dict]) -> tuple[str, list[dict], list[dict]]:
        if not matches:
            return 'unknown', [], []

        score_board: dict[str, dict[str, float | int]] = {}
        for match in matches:
            script_stats = score_board.setdefault(
                match['script_type'],
                {'total_score': 0.0, 'max_score': 0.0, 'match_count': 0},
            )
            script_stats['total_score'] += float(match['score'])
            script_stats['max_score'] = max(float(script_stats['max_score']), float(match['score']))
            script_stats['match_count'] += 1

        script_type = max(
            score_board.items(),
            key=lambda item: (
                float(item[1]['total_score']),
                float(item[1]['max_score']),
                int(item[1]['match_count']),
                item[0],
            ),
        )[0]
        primary_matches = [match for match in matches if match['script_type'] == script_type]
        cross_script_matches = [match for match in matches if match['script_type'] != script_type]
        return script_type, primary_matches, cross_script_matches

    def _calculate_base_score(self, matches: list[dict]) -> float:
        if not matches:
            return 0.0

        secondary_rule_decay = float(self.intent_rule_scoring.get('secondary_rule_decay', 0.6))
        base_score_cap = float(self.intent_rule_scoring.get('base_score_cap', 0.78))
        total_score = 0.0

        for index, match in enumerate(sorted(matches, key=lambda item: item['score'], reverse=True)):
            contribution = float(match['score']) if index == 0 else float(match['score']) * (secondary_rule_decay**index)
            total_score += contribution

        return min(base_score_cap, total_score)

    @staticmethod
    def _risk_structures_to_rule_matches(risk_structures: list) -> list[dict]:
        return [
            {
                'rule_id': f"risk_structure:{item.structure_id}",
                'label': item.label,
                'score': item.score,
                'script_type': item.candidate_type,
                'evidence': item.evidence,
                'force_rag': True,
                'matched_keywords': item.matched_terms,
            }
            for item in risk_structures
        ]

    def _count_review_signals(self, event: PerceptionEvent) -> int:
        entities = event.entities or {}
        count = 0
        if event.risk_hints:
            count += 1
        if event.visual_tags:
            count += 1
        if entities.get('money'):
            count += 1
        if entities.get('link'):
            count += 1
        if entities.get('role'):
            count += 1
        if entities.get('sensitive'):
            count += 1
        return count

    def _should_run_llm_review(
        self,
        event: PerceptionEvent,
        base_score: float,
        matched_rule_count: int,
        cross_script_rule_count: int,
        need_rag: bool,
        signal_count: int,
    ) -> bool:
        if not bool(self.llm_review_config.get('enabled', True)):
            return False

        trigger_conditions = self.llm_review_config.get('trigger_conditions', {})
        min_base = float(trigger_conditions.get('base_score_gte', 0.35))
        max_base = float(trigger_conditions.get('base_score_lte', 0.78))
        max_rules = int(trigger_conditions.get('matched_rule_count_lte', 1))
        min_cross = int(trigger_conditions.get('cross_script_rule_count_gte', 1))
        min_signal_count = int(trigger_conditions.get('signal_count_gte', 2))
        min_hint_count = int(trigger_conditions.get('risk_hint_count_gte', 2))

        in_mid_band = min_base <= base_score <= max_base
        enough_hints = len(event.risk_hints) >= min_hint_count
        normalized_text = ' '.join([event.chat_text, event.asr_text, event.ocr_text, ' '.join(event.risk_hints or [])])
        has_action_signal = self._has_fraud_action_signal(normalized_text)

        return bool(
            cross_script_rule_count >= min_cross
            or (need_rag and in_mid_band)
            or (matched_rule_count <= max_rules and signal_count >= min_signal_count and has_action_signal)
            or (in_mid_band and enough_hints)
        )

    @staticmethod
    def _should_force_rag_for_semantic_review(
        normalized_text: str,
        script_type: str,
        risk_hint_count: int,
        signal_count: int,
        need_llm_review: bool,
    ) -> bool:
        if not normalized_text.strip():
            return False
        has_action_signal = OrchestratorAgent._has_fraud_action_signal(normalized_text)
        if risk_hint_count >= 2:
            return True
        if need_llm_review and script_type == 'unknown' and has_action_signal:
            return True
        if script_type == 'unknown' and OrchestratorAgent._has_semantic_weak_risk_pattern(normalized_text):
            return True
        if len(normalized_text) >= 60 and signal_count >= 2 and has_action_signal:
            return True
        return False

    @staticmethod
    def _has_fraud_action_signal(text: str) -> bool:
        action_terms = (
            '转账',
            '付款',
            '支付',
            '汇款',
            '打款',
            '扫码',
            '二维码',
            '收款码',
            '银行卡',
            '验证码',
            '支付密码',
            '输入密码',
            '下载',
            '链接',
            '屏幕共享',
            '远程',
            '保证金',
            '押金',
            '定金',
            '解冻',
            '认证',
            '核验',
            '提现',
            '充值',
            '垫付',
            '返现',
            '补贴',
            '内幕',
            '内部渠道',
            '保密',
            '不要告诉',
            '不能告诉',
            '视频会议',
            '做笔录',
            '账户流水',
            '集中到一张卡',
            '立即',
            '马上',
            '尽快',
            '催',
            '冻结',
            '封禁',
            '起诉',
            '余额',
            '私单',
            '客服',
        )
        return any(term in text for term in action_terms)

    @staticmethod
    def _has_fraud_action_signal(text: str) -> bool:
        action_terms = (
            '转账',
            '付款',
            '支付',
            '汇款',
            '打款',
            '扫码',
            '二维码',
            '收款码',
            '银行卡',
            '验证码',
            '支付密码',
            '输入密码',
            '下载',
            '链接',
            '屏幕共享',
            '远程',
            '保证金',
            '押金',
            '定金',
            '解冻',
            '认证',
            '核验',
            '提现',
            '充值',
            '垫付',
            '返现',
            '补贴',
            '内幕',
            '内部渠道',
            '内部投资',
            '保密',
            '不要告诉',
            '不能告诉',
            '视频会议',
            '做笔录',
            '账户流水',
            '集中到一张卡',
            '立即',
            '马上',
            '尽快',
            '催',
            '冻结',
            '封禁',
            '起诉',
            '余额',
            '私单',
            '客服',
            '房租',
            '电子合同',
            '门锁密码',
            '不能见面',
            '买黄金',
            '寄来',
        )
        return any(term in text for term in action_terms)

    @staticmethod
    def _should_force_llm_for_semantic_pattern(text: str) -> bool:
        if not text.strip():
            return False
        return any(
            (
                OrchestratorAgent._has_service_prepay_pattern(text),
                OrchestratorAgent._has_acquaintance_borrow_pattern(text),
                OrchestratorAgent._has_romance_investment_pattern(text),
                OrchestratorAgent._has_game_private_prepay_pattern(text),
                OrchestratorAgent._has_authority_block_verification_pattern(text),
                OrchestratorAgent._has_semantic_weak_risk_pattern(text),
            )
        )

    @staticmethod
    def _has_semantic_weak_risk_pattern(text: str) -> bool:
        return any(
            (
                OrchestratorAgent._has_game_private_prepay_pattern(text),
                OrchestratorAgent._has_romance_investment_pattern(text),
                OrchestratorAgent._has_authority_block_verification_pattern(text),
            )
        )

    @staticmethod
    def _has_game_private_prepay_pattern(text: str) -> bool:
        game_terms = ('游戏', '账号', '号', '解封', '申诉', '换绑', '工作室')
        bypass_terms = ('官方太慢', '官方申诉', '内部快', '内部处理', '私单', '私下', '不走平台', '走平台就不收')
        pay_terms = ('押金', '保证金', '先交', '服务费', '资料费', '处理完退', '备注')
        return (
            any(term in text for term in game_terms)
            and any(term in text for term in bypass_terms)
            and any(term in text for term in pay_terms)
        )

    @staticmethod
    def _has_authority_block_verification_pattern(text: str) -> bool:
        authority_terms = ('公安', '民警', '检察院', '法院', '协查', '案件', '涉案', '洗钱')
        block_terms = ('不要去派出所', '不要拨打', '不能拨打', '不能联系家属', '不要联系家属', '不要报警', '不能报警', '泄露案情', '妨碍侦办')
        operation_terms = ('视频会议', '会议软件', '资金清查', '安全账户', '银行卡余额', '流水', '线上调查')
        return (
            any(term in text for term in authority_terms)
            and any(term in text for term in block_terms)
            and any(term in text for term in operation_terms)
        )

    @staticmethod
    def _has_service_prepay_pattern(text: str) -> bool:
        service_terms = ('房子', '租房', '房租', '门锁密码', '电子合同', '房产证', '演唱会票', '机票', '门票')
        remote_terms = ('人在外地', '不在本地', '走不开', '不能见面', '先看房', '先锁定')
        pay_terms = ('先付', '定金', '半年房租', '服务费', '尾款', '转账', '付款', '支付')
        return (
            any(term in text for term in service_terms)
            and any(term in text for term in remote_terms)
            and any(term in text for term in pay_terms)
        )

    @staticmethod
    def _has_acquaintance_borrow_pattern(text: str) -> bool:
        identity_terms = ('张总', '李总', '王总', '经理', '老师', '老周', '老李', '老王', '亲戚', '朋友')
        verify_block_terms = ('不方便语音', '不方便接电话', '正在开会', '在医院', '身份证明晚给你看', '先别问')
        money_terms = ('垫', '转账', '汇款', '帮我转', '先付', '手机银行限额', '三千', '医药费')
        return (
            any(term in text for term in identity_terms)
            and any(term in text for term in verify_block_terms)
            and any(term in text for term in money_terms)
        )

    @staticmethod
    def _has_romance_investment_pattern(text: str) -> bool:
        romance_terms = ('交往', '认真发展', '见面', '真心', '聊天', '离异', '规划生活', '未来', '存款', '相信我')
        avoidance_terms = ('不能公开', '不能见面', '不方便视频', '休假', '调休', '外地出差', '纪律严格', '单位管得严')
        money_terms = ('投资', '内部投资', '项目', '账户', '买黄金', '寄来', '入账', '收益', '小额试试', '先投一点', '平台里面')
        isolation_terms = ('别问', '不要告诉', '不能告诉', '问孩子', '阻止我们', '别人掺和')
        return (
            any(term in text for term in romance_terms)
            and any(term in text for term in avoidance_terms)
            and any(term in text for term in money_terms)
            and (any(term in text for term in isolation_terms) or len(text) >= 40)
        )

    @staticmethod
    def _resolve_final_script_type(
        initial_script_type: str,
        rag_hits: list[dict],
        llm_review_result: dict[str, Any] | None,
    ) -> str:
        llm_primary_type = str((llm_review_result or {}).get('primary_type', '')).strip()
        if llm_primary_type and llm_primary_type != 'unknown':
            return llm_primary_type

        llm_scores = (llm_review_result or {}).get('script_type_scores', {})
        if isinstance(llm_scores, dict) and llm_scores:
            best_type, best_score = max(llm_scores.items(), key=lambda item: float(item[1]))
            if best_type and best_type != 'unknown' and float(best_score) >= 0.58:
                return str(best_type)

        rag_votes: dict[str, float] = {}
        for hit in rag_hits[:8]:
            fraud_type = str(hit.get('fraud_type', '')).strip()
            if not fraud_type or fraud_type == 'unknown':
                continue
            source_type = str(hit.get('source_type', ''))
            weight = float(hit.get('score', 0.0))
            if source_type == 'case':
                weight += 0.05
            elif source_type == 'script':
                weight += 0.03
            rag_votes[fraud_type] = rag_votes.get(fraud_type, 0.0) + weight
        if rag_votes and (not initial_script_type or initial_script_type == 'unknown'):
            return max(rag_votes.items(), key=lambda item: item[1])[0]

        return initial_script_type or 'unknown'

    @staticmethod
    def _resolve_secondary_types(
        primary_type: str,
        initial_script_type: str,
        matched_rules: list[dict],
        rag_hits: list[dict],
        llm_review_result: dict[str, Any] | None,
    ) -> list[str]:
        candidates: dict[str, float] = {}

        for item in (llm_review_result or {}).get('secondary_types', []) or []:
            value = str(item).strip()
            if value and value != primary_type:
                candidates[value] = max(candidates.get(value, 0.0), 0.82)

        llm_scores = (llm_review_result or {}).get('script_type_scores', {})
        if isinstance(llm_scores, dict):
            for key, value in llm_scores.items():
                fraud_type = str(key).strip()
                if not fraud_type or fraud_type == primary_type:
                    continue
                try:
                    score = float(value)
                except (TypeError, ValueError):
                    continue
                if score >= 0.42:
                    candidates[fraud_type] = max(candidates.get(fraud_type, 0.0), score)

        for match in matched_rules:
            fraud_type = str(match.get('script_type', '')).strip()
            if fraud_type and fraud_type != primary_type:
                candidates[fraud_type] = max(candidates.get(fraud_type, 0.0), min(0.76, float(match.get('score', 0.0))))

        for hit in rag_hits[:8]:
            fraud_type = str(hit.get('fraud_type', '')).strip()
            if not fraud_type or fraud_type == primary_type:
                continue
            score = float(hit.get('score', 0.0) or 0.0)
            if score >= 0.55:
                candidates[fraud_type] = max(candidates.get(fraud_type, 0.0), min(0.72, score))

        if initial_script_type and initial_script_type not in {'unknown', primary_type}:
            candidates[initial_script_type] = max(candidates.get(initial_script_type, 0.0), 0.50)

        return [item[0] for item in sorted(candidates.items(), key=lambda item: (-item[1], item[0]))[:3]]

    @staticmethod
    def _build_rag_filters(event: PerceptionEvent, script_type: str) -> dict[str, Any]:
        filters: dict[str, Any] = {}
        visual_tags = getattr(event, 'visual_signal_tags', []) or event.visual_tags
        if any(tag in visual_tags for tag in ('payment_ui', 'bank_transfer_page', 'payment_related_text')):
            filters['stage'] = ['general', '诱导转账', '小额垫付', '借卡过账', '安全账户']
        return filters

    def _node_persist(self, state: OrchestratorState) -> OrchestratorState:
        route_trace = [*state.get('route_trace', []), 'PERSIST']
        base_decision = state['decision'].model_copy(update={'route_trace': route_trace})
        try:
            persist_result = self.persistence_service.persist(base_decision)
        except Exception as exc:
            persist_result = {
                'persist_ok': False,
                'persist_error': str(exc),
            }
        decision = base_decision.model_copy(update={'metadata': {**base_decision.metadata, **persist_result}})
        return {
            'route_trace': route_trace,
            'persist_ok': bool(persist_result.get('persist_ok', False)),
            'decision': decision,
        }
