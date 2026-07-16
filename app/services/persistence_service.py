from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any
from uuid import uuid4

from app.schemas.events import DecisionEvent


class PersistenceService:
    """Persist decisions, markdown reports, and mock guardian notices for demos."""

    GUARDIAN_ACTIONS = {"guardian_pre_notify", "guardian_notify"}

    def __init__(
        self,
        runtime_dir: str | Path = "data/runtime",
        report_dir: str | Path = "reports/runtime",
    ) -> None:
        self.runtime_dir = Path(runtime_dir)
        self.report_dir = Path(report_dir)
        self.events_path = self.runtime_dir / "risk_events.jsonl"
        self.reports_index_path = self.runtime_dir / "risk_reports.jsonl"
        self.notices_path = self.runtime_dir / "guardian_notices.jsonl"

    def persist(self, decision: DecisionEvent) -> dict[str, Any]:
        created_at = datetime.now(timezone.utc).isoformat()
        record_id = f"evt_record_{uuid4().hex[:12]}"
        event_record = self._build_event_record(decision=decision, record_id=record_id, created_at=created_at)
        report_record = self._build_report_record(decision=decision, event_record=event_record, created_at=created_at)
        notice_record = self._build_notice_record(decision=decision, event_record=event_record, created_at=created_at)

        self.runtime_dir.mkdir(parents=True, exist_ok=True)
        self.report_dir.mkdir(parents=True, exist_ok=True)

        self._append_jsonl(self.events_path, event_record)
        report_path = Path(report_record["report_path"])
        report_path.write_text(self._render_markdown_report(event_record, report_record, notice_record), encoding="utf-8")
        self._append_jsonl(self.reports_index_path, report_record)

        notice_path = ""
        if notice_record is not None:
            self._append_jsonl(self.notices_path, notice_record)
            notice_path = str(self.notices_path)

        return {
            "persist_ok": True,
            "event_record_id": record_id,
            "event_record_path": str(self.events_path),
            "report_id": report_record["report_id"],
            "report_path": str(report_path),
            "guardian_notice_id": notice_record["notice_id"] if notice_record else "",
            "guardian_notice_path": notice_path,
        }

    def _build_event_record(self, decision: DecisionEvent, record_id: str, created_at: str) -> dict[str, Any]:
        metadata = dict(decision.metadata or {})
        return {
            "schema_version": "risk_event.v1",
            "identity": {
                "record_id": record_id,
                "session_id": decision.session_id,
                "event_id": str(metadata.get("event_id", "")),
                "created_at": created_at,
            },
            "input": {
                "sources": list(metadata.get("sources", []) or []),
                "raw_refs": dict(metadata.get("raw_refs", {}) or {}),
            },
            "risk": {
                "level": decision.risk_level,
                "score": round(float(decision.risk_score), 4),
                "danger_index": int(metadata.get("danger_index", round(float(decision.risk_score) * 100))),
                "decision_score": round(float(metadata.get("decision_score", decision.risk_score)), 4),
                "script_type": decision.script_type,
                "primary_type": str(metadata.get("primary_type", decision.script_type)),
                "secondary_types": list(metadata.get("secondary_types", []) or []),
            },
            "evidence": {
                "items": list(decision.evidence or []),
                "matched_rule_count": int(metadata.get("matched_rule_count", 0)),
                "risk_structure_count": int(metadata.get("risk_structure_count", 0)),
                "risk_structures": list(metadata.get("risk_structures", []) or []),
            },
            "rag": {
                "triggered": bool(decision.need_rag),
                "hit_count": int(metadata.get("rag_hit_count", 0)),
            },
            "llm_review": {
                "triggered": bool(metadata.get("llm_review_triggered", False)),
                "provider": str(metadata.get("llm_review_provider", "")),
                "cache_hit": bool(metadata.get("llm_review_cache_hit", False)),
                "semantic_score": float(metadata.get("llm_semantic_score", 0.0) or 0.0),
                "evidence_strength": float(metadata.get("llm_evidence_strength", 0.0) or 0.0),
                "ambiguity_score": float(metadata.get("llm_ambiguity_score", 0.0) or 0.0),
            },
            "decision": {
                "actions": list(decision.actions or []),
                "route_trace": list(decision.route_trace or []),
            },
        }

    def _build_report_record(self, decision: DecisionEvent, event_record: dict[str, Any], created_at: str) -> dict[str, Any]:
        report_id = f"risk_report_{uuid4().hex[:12]}"
        record_id = event_record["identity"]["record_id"]
        filename = self._safe_filename(f"{decision.session_id}_{record_id}.md")
        report_path = self.report_dir / filename
        return {
            "schema_version": "risk_report_index.v1",
            "report_id": report_id,
            "record_id": record_id,
            "session_id": decision.session_id,
            "created_at": created_at,
            "risk_level": decision.risk_level,
            "script_type": decision.script_type,
            "report_path": str(report_path),
        }

    def _build_notice_record(
        self,
        decision: DecisionEvent,
        event_record: dict[str, Any],
        created_at: str,
    ) -> dict[str, Any] | None:
        actions = set(decision.actions or [])
        if not actions & self.GUARDIAN_ACTIONS:
            return None
        status = "prepared"
        if "guardian_notify" in actions:
            status = "ready_to_send"
        return {
            "schema_version": "guardian_notice.v1",
            "notice_id": f"guardian_notice_{uuid4().hex[:12]}",
            "record_id": event_record["identity"]["record_id"],
            "session_id": decision.session_id,
            "created_at": created_at,
            "channel": "mock_guardian",
            "recipient_role": "guardian",
            "status": status,
            "risk_level": decision.risk_level,
            "script_type": decision.script_type,
            "message": self._guardian_message(decision),
        }

    def _render_markdown_report(
        self,
        event_record: dict[str, Any],
        report_record: dict[str, Any],
        notice_record: dict[str, Any] | None,
    ) -> str:
        identity = event_record["identity"]
        risk = event_record["risk"]
        evidence = event_record["evidence"]
        rag = event_record["rag"]
        llm = event_record["llm_review"]
        decision = event_record["decision"]
        secondary_types = risk["secondary_types"]
        notice_status = self._notice_status_label(notice_record["status"] if notice_record else "")
        notice_message = notice_record["message"] if notice_record else "本次风险等级或动作未达到监护人通知条件。"
        risk_label = self._risk_level_label(str(risk["level"]))
        actions = list(decision.get("actions", []) or [])
        route_trace = list(decision.get("route_trace", []) or [])

        lines = [
            "# 风险识别报告",
            "",
            "## 1. 研判结论",
            "",
            self._conclusion_sentence(risk),
            "",
            "| 字段 | 内容 |",
            "| --- | --- |",
            f"| 生成时间 | {identity['created_at']} |",
            f"| 风险等级 | **{risk_label}** |",
            f"| 危险指数 | {int(risk.get('danger_index', round(float(risk['score']) * 100)))}/100 |",
            f"| 决策分数 | {float(risk.get('decision_score', risk['score'])):.3f} |",
            f"| 判断类型 | {risk['primary_type']} |",
            f"| 次要类型 | {', '.join(secondary_types) if secondary_types else '无'} |",
            f"| 监护人通知 | {notice_status} |",
            "",
            "## 2. 建议立即采取的措施",
            "",
        ]

        if actions:
            for action in actions:
                user_message = self._action_user_message(action)
                if user_message:
                    lines.append(f"- {user_message}")
        else:
            lines.append("暂无明确处置建议，建议转人工复核。")

        lines.extend(["", "## 3. 判断依据", "", "系统主要依据以下信号给出风险判断：", ""])
        risk_structures = evidence.get("risk_structures", []) or []
        if risk_structures:
            lines.append("| 风险信号 | 说明 |")
            lines.append("| --- | --- |")
            for item in risk_structures[:5]:
                lines.append(
                    f"| {item.get('label', '可疑结构')} | "
                    f"匹配到“{item.get('candidate_type', risk['primary_type'])}”相关行为，置信分 {float(item.get('score', 0.0) or 0.0):.3f} |"
                )
            lines.append("")

        evidence_items = list(evidence.get("items", []) or [])
        if evidence_items:
            lines.append("| 序号 | 证据摘要 |")
            lines.append("| ---: | --- |")
            lines.extend(
                f"| {index} | {self._format_evidence(item)} |"
                for index, item in enumerate(evidence_items[:6], start=1)
            )
        else:
            lines.append("暂无可展示证据。")

        lines.extend(
            [
                "",
                "## 4. 监护人联动",
                "",
                "| 字段 | 内容 |",
                "| --- | --- |",
                f"| 状态 | {notice_status} |",
                f"| 建议内容 | {notice_message} |",
                "",
                "## 5. 系统处理过程",
                "",
                f"本次处理过程：{self._route_summary(route_trace) or '未记录处理过程'}。",
                "",
                "| 环节 | 说明 |",
                "| --- | --- |",
                f"| 案例知识库检索 | {'已检索相似案例和处置建议' if rag['triggered'] else '未触发检索'}，命中 {rag['hit_count']} 条 |",
                f"| 大模型语义复核 | {'已复核' if llm['triggered'] else '未触发复核'} |",
                f"| 语义风险参考分 | {llm['semantic_score']:.3f} |",
                f"| 证据充分度 | {llm['evidence_strength']:.3f} |",
                f"| 判断歧义度 | {llm['ambiguity_score']:.3f}，数值越低表示判断越明确 |",
            ]
        )

        lines.append("")
        return "\n".join(lines)

    @staticmethod
    def _risk_level_label(level: str) -> str:
        labels = {
            "low": "低风险",
            "medium": "中风险",
            "high": "高风险",
            "critical": "危急风险",
        }
        return labels.get(level, level or "未知")

    @staticmethod
    def _notice_status_label(status: str) -> str:
        labels = {
            "prepared": "已生成预通知，建议联系监护人核实",
            "ready_to_send": "建议立即通知监护人",
        }
        return labels.get(status, "未触发")

    def _conclusion_sentence(self, risk: dict[str, Any]) -> str:
        level = self._risk_level_label(str(risk.get("level", "")))
        return (
            f"系统判断本次事件属于 **{level}**，主要风险类型为 **{risk.get('primary_type', '未知')}**。"
            "建议先暂停相关付款、转账、验证码、屏幕共享等操作，再通过官方渠道或家属协助核实。"
        )

    @staticmethod
    def _action_user_message(action: str) -> str:
        messages = {
            "gentle_reminder": "保留提醒：目前风险较低，但仍建议通过官方渠道核实后再继续操作。",
            "audit_log": "系统已记录本次判断结果，便于后续复查。",
            "strong_alert": "立即暂停当前沟通或操作，不要继续点击链接、扫码、转账或提供个人信息。",
            "second_confirmation": "在继续操作前，请通过官方 App、官方客服电话或可信家属进行二次确认。",
            "transfer_abort_suggest": "不要继续付款或转账；如已付款，请保留聊天记录、截图和流水凭证。",
            "guardian_pre_notify": "建议尽快联系监护人或家属，让其协助核实对方身份和资金要求。",
            "guardian_notify": "建议立即通知监护人或家属介入，优先阻止转账、验证码和屏幕共享行为。",
            "urgent_block_suggest": "建议立即中止本次交易或操作，并关闭可疑页面、远程控制或屏幕共享。",
            "emergency_alert": "如已发生资金损失或对方持续施压，请及时拨打 110 或 96110 并联系银行止付。",
            "manual_review": "建议转人工复核，避免仅凭自动判断做最终处理。",
        }
        return messages.get(action, "")

    def _route_summary(self, route_trace: list[str]) -> str:
        labels = [self._route_step_label(step) for step in route_trace]
        labels = [label for label in labels if label]
        return " -> ".join(labels)

    @staticmethod
    def _route_step_label(step: str) -> str:
        labels = {
            "PRECHECK": "检查输入是否完整",
            "PERCEPTION": "整理文本、OCR、ASR 等感知结果",
            "INTENT_PREJUDGE": "进行规则和风险结构初筛",
            "RAG_RETRIEVE": "检索相似案例和反诈知识",
            "LLM_REVIEW": "调用大模型做语义复核",
            "RISK_DECISION": "融合多路证据并给出风险等级",
            "PERSIST": "保存事件、报告和通知记录",
            "FAIL": "输入不完整，进入失败处理",
        }
        return labels.get(step, step)

    def _format_evidence(self, value: Any) -> str:
        text = self._one_line(value)
        if text.startswith("RAG["):
            _, _, rest = text.partition(":")
            text = f"知识库参考：{self._humanize_knowledge_text(rest.strip() or text)}"
        elif text.startswith("LLM:"):
            text = f"语义复核：{self._humanize_knowledge_text(text.removeprefix('LLM:').strip())}"
        return self._truncate(text, 260)

    def _humanize_knowledge_text(self, value: str) -> str:
        text = self._one_line(value)
        if not text:
            return ""

        title = self._extract_labeled_value(text, "案例标题")
        signals = self._extract_labeled_value(text, "风险信号")
        suggestion = self._extract_labeled_value(text, "处置建议") or self._extract_labeled_value(text, "报告建议")
        script = self._extract_labeled_value(text, "高频话术")
        triggers = self._extract_labeled_value(text, "触发信号")
        action = self._extract_labeled_value(text, "立即处置动作")

        if title:
            parts = [f"相似案例：{title}。"]
            if signals:
                parts.append(f"风险信号：{signals}。")
            if suggestion:
                parts.append(f"建议：{suggestion}")
            return " ".join(parts)

        if script:
            parts = [f"相似话术：{script}。"]
            if suggestion:
                parts.append(f"建议：{suggestion}")
            return " ".join(parts)

        if triggers or suggestion or action:
            parts = []
            if triggers:
                parts.append(f"命中的风险信号：{triggers}。")
            if suggestion:
                parts.append(f"建议：{suggestion}")
            elif action:
                parts.append(f"建议：{action}")
            return " ".join(parts)

        return text

    @staticmethod
    def _extract_labeled_value(text: str, label: str) -> str:
        marker = f"{label}："
        start = text.find(marker)
        if start < 0:
            return ""
        start += len(marker)
        stop_labels = (
            "诈骗类型：",
            "风险等级：",
            "阶段：",
            "话术层级：",
            "触发信号：",
            "风险信号：",
            "关键词：",
            "弹窗提醒：",
            "报告建议：",
            "监护人通知：",
            "立即处置动作：",
            "案例内容：",
            "处置建议：",
            "案例标题：",
            "高频话术：",
            "干预建议类型：",
        )
        stops = [text.find(stop, start) for stop in stop_labels if text.find(stop, start) >= 0]
        end = min(stops) if stops else len(text)
        return text[start:end].strip(" ，,。；;")

    @staticmethod
    def _truncate(value: str, limit: int) -> str:
        text = str(value or "").strip()
        if len(text) <= limit:
            return text
        return text[: max(0, limit - 1)].rstrip() + "…"

    @staticmethod
    def _guardian_message(decision: DecisionEvent) -> str:
        risk_level = PersistenceService._risk_level_label(decision.risk_level)
        return (
            f"检测到疑似{decision.script_type}，风险等级为{risk_level}。"
            "建议及时联系老人核实，提醒其暂停转账、验证码、屏幕共享等操作。"
        )

    @staticmethod
    def _action_label(action: str) -> str:
        labels = {
            "gentle_reminder": "温和提醒并记录",
            "audit_log": "写入审计记录",
            "strong_alert": "强提醒用户暂停操作",
            "second_confirmation": "要求二次确认",
            "transfer_abort_suggest": "建议中止转账或付款",
            "guardian_pre_notify": "准备通知监护人",
            "guardian_notify": "建议通知监护人",
            "urgent_block_suggest": "建议紧急阻断",
            "emergency_alert": "紧急告警",
            "manual_review": "转人工复核",
        }
        return labels.get(action, "未定义动作")

    @staticmethod
    def _one_line(value: Any) -> str:
        return str(value).replace("\r", " ").replace("\n", " ").strip()

    @staticmethod
    def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
        with path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")

    @staticmethod
    def _safe_filename(value: str) -> str:
        return "".join(ch if ch.isalnum() or ch in {"-", "_", "."} else "_" for ch in value)[:160]
