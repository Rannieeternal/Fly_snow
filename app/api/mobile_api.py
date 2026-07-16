# ---------------------------------------------------------------------------
# mobile_api.py  — 移动端 APP 专用 API
#
# 所有接口基于 api_spec.md 定义。
# 本模块可独立于 server.py 使用，也通过 router 挂载到主 app。
# ---------------------------------------------------------------------------

from __future__ import annotations

import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from fastapi import APIRouter, File, Form, HTTPException, Query, UploadFile
from pydantic import BaseModel, Field

from app.agents.orchestrator_agent import OrchestratorAgent
from app.schemas.events import IngestEvent
from app.services.perception_ingest_service import PerceptionIngestService

# ---------------------------------------------------------------------------
# Router & shared services（与 server.py 共享同一套实例模式）
# ---------------------------------------------------------------------------

router = APIRouter(prefix="/api/mobile", tags=["mobile"])

agent = OrchestratorAgent()
ingest_service = PerceptionIngestService()

# -- runtime paths（与 server.py 保持一致）----------------------------------
REPORT_RUNTIME_DIR = Path("reports/runtime").resolve()
UPLOAD_RUNTIME_DIR = Path(".tmp/uploads").resolve()
RUNTIME_DIR = Path("data/runtime")
MAX_UPLOAD_BYTES_IMAGE = 10 * 1024 * 1024   # 10 MB
MAX_UPLOAD_BYTES_AUDIO = 15 * 1024 * 1024   # 15 MB
ALLOWED_UPLOAD_SUFFIXES: dict[str, set[str]] = {
    "image": {".jpg", ".jpeg", ".png", ".webp", ".bmp"},
    "audio": {".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg", ".opus", ".amr", ".3gp", ".wma"},
}

# ---------------------------------------------------------------------------
# Request / Response models
# ---------------------------------------------------------------------------


class SessionCreateRequest(BaseModel):
    device_info: str = ""


class DetectTextRequest(BaseModel):
    session_id: str
    chat_text: str = Field(min_length=1, max_length=5000)
    risk_hints: list[str] = Field(default_factory=list)


class GuardianNotifyRequest(BaseModel):
    session_id: str
    event_id: str
    guardian_phone: str = ""
    message: str = ""


# ---------------------------------------------------------------------------
# Helpers — 从风险数据中提取通用字段，确保响应结构一致
# ---------------------------------------------------------------------------

ACTION_LABEL_MAP: dict[str, str] = {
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

ALERT_LEVEL_MAP: dict[str, str] = {
    "low": "info",
    "medium": "warning",
    "high": "warning",
    "critical": "danger",
}


def _action_labels(actions: list[str]) -> list[str]:
    """把 action code 转成给前端直接展示的中文文案。"""
    return [ACTION_LABEL_MAP.get(a, a) for a in (actions or [])]


def _alert_level(risk_level: str) -> str:
    return ALERT_LEVEL_MAP.get(risk_level, "info")


def _build_detect_response(decision: Any, perception_event: Any, elapsed_ms: int) -> dict[str, Any]:
    """构建 detect/text、detect/media、detect/mixed 统一的响应结构。"""
    metadata = decision.metadata or {}
    return {
        "session_id": decision.session_id,
        "event_id": metadata.get("event_id", ""),
        # ── 风险结论 ──
        "risk_level": decision.risk_level,
        "risk_score": round(float(decision.risk_score), 4),
        "script_type": decision.script_type,
        "danger_index": int(metadata.get("danger_index", round(float(decision.risk_score) * 100))),
        # ── 建议动作 ──
        "actions": decision.actions,
        "action_labels": _action_labels(decision.actions),
        # ── 判断依据 ──
        "evidence": (decision.evidence or [])[:6],
        "matched_rules": [
            {
                "rule_id": str(rule.get("rule_id", "")),
                "label": str(rule.get("label", "")),
                "score": float(rule.get("score", 0.0)),
            }
            for rule in (metadata.get("matched_rules", []) or [])
        ],
        # ── 前端行为字段 ──
        "need_alert": decision.risk_level in ("high", "critical"),
        "alert_level": _alert_level(decision.risk_level),
        # ── 耗时 ──
        "elapsed_ms": elapsed_ms,
        # ── 报告 ──
        "report_available": bool((metadata.get("report_path", "") or "").strip()),
        "report_filename": Path(str(metadata.get("report_path", "") or "")).name or "",
        # ── 感知结果（如果存在）──
        "ocr_text": getattr(perception_event, "ocr_text", "") or "",
        "asr_text": getattr(perception_event, "asr_text", "") or "",
    }


def _run_pipeline(event: IngestEvent) -> tuple[Any, Any, int]:
    """执行 ingest → decision 全链路，返回 (perception_event, decision, elapsed_ms)。"""
    started = time.monotonic()
    perception_event, _meta = ingest_service.ingest(event)
    decision = agent.run(perception_event)
    elapsed_ms = int((time.monotonic() - started) * 1000)
    return perception_event, decision, elapsed_ms


# ═══════════════════════════════════════════════════════════════════════════
# 2.2  会话管理
# ═══════════════════════════════════════════════════════════════════════════


@router.post("/session/create")
def session_create(req: SessionCreateRequest) -> dict[str, Any]:
    """创建检测会话。"""
    session_id = f"session_{uuid4().hex[:12]}"
    now = datetime.now(timezone.utc)
    return {
        "session_id": session_id,
        "created_at": now.isoformat(),
        "expires_in": 86400,
    }


@router.get("/sessions")
def session_list(page: int = Query(1, ge=1), page_size: int = Query(20, ge=1, le=100)) -> dict[str, Any]:
    """历史会话列表。"""
    events_path = RUNTIME_DIR / "risk_events.jsonl"
    sessions: dict[str, dict[str, Any]] = {}

    if events_path.exists():
        for line in events_path.read_text(encoding="utf-8").strip().splitlines():
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            identity = record.get("identity", {})
            risk = record.get("risk", {})
            sid = identity.get("session_id", "")
            if not sid:
                continue
            if sid not in sessions:
                timestamp = identity.get("created_at", "")
                sessions[sid] = {
                    "session_id": sid,
                    "created_at": timestamp,
                    "last_risk_level": risk.get("level", "low"),
                    "last_risk_score": float(risk.get("score", 0.0)),
                    "last_script_type": risk.get("script_type", "unknown"),
                    "event_count": 0,
                    "last_activity": timestamp,
                }
            sessions[sid]["event_count"] += 1
            current_ts = identity.get("created_at", "")
            if current_ts > sessions[sid]["last_activity"]:
                sessions[sid]["last_activity"] = current_ts
                sessions[sid]["last_risk_level"] = risk.get("level", "low")
                sessions[sid]["last_risk_score"] = float(risk.get("score", 0.0))
                sessions[sid]["last_script_type"] = risk.get("script_type", "unknown")

    items = sorted(
        sessions.values(),
        key=lambda s: s.get("last_activity", ""),
        reverse=True,
    )
    total = len(items)
    start = (page - 1) * page_size
    end = start + page_size

    return {
        "items": items[start:end],
        "total": total,
        "page": page,
        "page_size": page_size,
    }


@router.get("/sessions/{session_id}")
def session_detail(session_id: str) -> dict[str, Any]:
    """单个会话详情 + 全部检测记录。"""
    events_path = RUNTIME_DIR / "risk_events.jsonl"
    events: list[dict[str, Any]] = []
    created_at = ""

    if events_path.exists():
        for line in events_path.read_text(encoding="utf-8").strip().splitlines():
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            identity = record.get("identity", {})
            if identity.get("session_id") != session_id:
                continue
            if not created_at:
                created_at = identity.get("created_at", "")
            risk = record.get("risk", {})
            event_entry = {
                "event_id": identity.get("event_id", ""),
                "timestamp": identity.get("created_at", ""),
                "input_type": _infer_input_type(record),
                "input_preview": _input_preview(record),
                "risk_level": risk.get("level", "low"),
                "risk_score": float(risk.get("score", 0.0)),
                "script_type": risk.get("script_type", "unknown"),
                "danger_index": int(risk.get("danger_index", 0)),
                "actions": record.get("decision", {}).get("actions", []),
                "report_available": True,
                "report_filename": _report_filename_from_record(record),
            }
            events.append(event_entry)

    events.sort(key=lambda e: e.get("timestamp", ""), reverse=True)
    return {
        "session_id": session_id,
        "created_at": created_at,
        "events": events,
        "total": len(events),
    }


def _infer_input_type(record: dict[str, Any]) -> str:
    sources = record.get("input", {}).get("sources", []) or []
    if not sources:
        return "text"
    source_set = {str(s).lower() for s in sources}
    has_image = bool(source_set & {"image", "frame"})
    has_audio = bool(source_set & {"audio"})
    if has_image and has_audio:
        return "mixed"
    if has_image:
        return "image"
    if has_audio:
        return "audio"
    return "text"


def _input_preview(record: dict[str, Any]) -> str:
    """生成输入摘要（截断 50 字）。"""
    evidence = record.get("evidence", {})
    items = evidence.get("items", []) or []
    # 尝试从 evidence 第一条取非规则命中的摘要
    for item in items:
        text = str(item).strip()
        if text and not text.startswith("检测到"):
            return _truncate(text, 50)
    if items:
        return _truncate(str(items[0]), 50)
    return ""


def _report_filename_from_record(record: dict[str, Any]) -> str:
    identity = record.get("identity", {})
    sid = identity.get("session_id", "")
    rid = identity.get("record_id", "")
    return f"{sid}_{rid}.md"


def _truncate(value: str, limit: int) -> str:
    text = str(value or "").strip()
    if len(text) <= limit:
        return text
    return text[: limit - 1].rstrip() + "…"


# ═══════════════════════════════════════════════════════════════════════════
# 2.3  核心检测  ★
# ═══════════════════════════════════════════════════════════════════════════


@router.post("/detect/text")
def detect_text(req: DetectTextRequest) -> dict[str, Any]:
    """纯文本检测。"""
    event = IngestEvent(
        session_id=req.session_id,
        sources=["chat_text"],
        chat_text=req.chat_text,
        risk_hints=req.risk_hints,
    )
    perception_event, decision, elapsed_ms = _run_pipeline(event)
    return _build_detect_response(decision, perception_event, elapsed_ms)


@router.post("/detect/media")
async def detect_media(
    session_id: str = Form(...),
    file: UploadFile = File(...),
    media_type: str = Form("image"),
    chat_text: str = Form(""),
    risk_hints: str = Form(""),
) -> dict[str, Any]:
    """上传图片或语音检测。"""
    if media_type not in ("image", "audio"):
        raise HTTPException(status_code=400, detail="media_type 必须是 image 或 audio。")

    # 校验后缀
    suffix = Path(file.filename or "unknown.bin").suffix.lower()
    allowed = ALLOWED_UPLOAD_SUFFIXES.get(media_type, set())
    if suffix not in allowed:
        raise HTTPException(
            status_code=400,
            detail=f"不支持的 {media_type} 文件类型。允许：{', '.join(sorted(allowed))}。",
        )

    # 保存文件
    content = await file.read()
    max_bytes = MAX_UPLOAD_BYTES_IMAGE if media_type == "image" else MAX_UPLOAD_BYTES_AUDIO
    if len(content) > max_bytes:
        raise HTTPException(status_code=413, detail="文件超过大小限制。")
    if not content:
        raise HTTPException(status_code=400, detail="上传文件为空。")

    UPLOAD_RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    safe_session = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in session_id)[:80]
    stored_name = f"{safe_session}_{uuid4().hex[:12]}{suffix}"
    stored_path = UPLOAD_RUNTIME_DIR / stored_name
    stored_path.write_bytes(content)

    # 解析 risk_hints
    hints = [h.strip() for h in str(risk_hints).split(",") if h.strip()] if risk_hints else []

    event = IngestEvent(
        session_id=session_id,
        sources=[media_type],
        chat_text=chat_text,
        risk_hints=hints,
        raw_refs={media_type: str(stored_path)},
    )
    perception_event, decision, elapsed_ms = _run_pipeline(event)

    result = _build_detect_response(decision, perception_event, elapsed_ms)
    result["media_info"] = {
        "filename": file.filename or "",
        "size_bytes": len(content),
        "analyzed": True,
    }
    return result


@router.post("/detect/mixed")
async def detect_mixed(
    session_id: str = Form(...),
    chat_text: str = Form(...),
    file: UploadFile | None = File(None),
    risk_hints: str = Form(""),
) -> dict[str, Any]:
    """图文混合检测。"""
    raw_refs: dict[str, str] = {}
    media_info: dict[str, Any] | None = None

    if file and file.filename:
        suffix = Path(file.filename).suffix.lower()
        allowed = ALLOWED_UPLOAD_SUFFIXES.get("image", set())
        if suffix not in allowed:
            raise HTTPException(
                status_code=400,
                detail=f"不支持的图片类型。允许：{', '.join(sorted(allowed))}。",
            )
        content = await file.read()
        if len(content) > MAX_UPLOAD_BYTES_IMAGE:
            raise HTTPException(status_code=413, detail="图片超过大小限制。")
        if content:
            UPLOAD_RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
            safe_session = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in session_id)[:80]
            stored_name = f"{safe_session}_{uuid4().hex[:12]}{suffix}"
            stored_path = UPLOAD_RUNTIME_DIR / stored_name
            stored_path.write_bytes(content)
            raw_refs["image"] = str(stored_path)
            media_info = {
                "filename": file.filename,
                "size_bytes": len(content),
                "analyzed": True,
            }

    hints = [h.strip() for h in str(risk_hints).split(",") if h.strip()] if risk_hints else []

    event = IngestEvent(
        session_id=session_id,
        sources=["chat_text", *raw_refs.keys()],
        chat_text=chat_text,
        risk_hints=hints,
        raw_refs=raw_refs,
    )
    perception_event, decision, elapsed_ms = _run_pipeline(event)

    result = _build_detect_response(decision, perception_event, elapsed_ms)
    if media_info:
        result["media_info"] = media_info
    return result


@router.get("/detect/result/{event_id}")
def detect_result(event_id: str) -> dict[str, Any]:
    """按 event_id 查询历史检测结果。"""
    events_path = RUNTIME_DIR / "risk_events.jsonl"
    if not events_path.exists():
        raise HTTPException(status_code=404, detail="未找到任何事件记录。")

    target: dict[str, Any] | None = None
    for line in events_path.read_text(encoding="utf-8").strip().splitlines():
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if record.get("identity", {}).get("event_id") == event_id:
            target = record
            break

    if target is None:
        raise HTTPException(status_code=404, detail=f"事件 {event_id} 不存在。")

    # 尝试读取关联的 markdown 报告
    markdown = ""
    identity = target.get("identity", {})
    sid = identity.get("session_id", "")
    rid = identity.get("record_id", "")
    report_probe = REPORT_RUNTIME_DIR / f"{sid}_{rid}.md"
    if report_probe.exists():
        markdown = report_probe.read_text(encoding="utf-8")

    risk = target.get("risk", {})
    decision = target.get("decision", {})
    return {
        "session_id": identity.get("session_id", ""),
        "event_id": event_id,
        "timestamp": identity.get("created_at", ""),
        "risk_level": risk.get("level", "low"),
        "risk_score": float(risk.get("score", 0.0)),
        "script_type": risk.get("script_type", "unknown"),
        "danger_index": int(risk.get("danger_index", 0)),
        "actions": decision.get("actions", []),
        "action_labels": _action_labels(decision.get("actions", []) or []),
        "evidence": target.get("evidence", {}).get("items", []),
        "matched_rules": [],
        "need_alert": risk.get("level", "low") in ("high", "critical"),
        "alert_level": _alert_level(risk.get("level", "low")),
        "elapsed_ms": 0,
        "report_available": bool(markdown),
        "report_filename": f"{sid}_{rid}.md" if markdown else "",
        "report_markdown": markdown,
    }


# ═══════════════════════════════════════════════════════════════════════════
# 2.4  仪表盘
# ═══════════════════════════════════════════════════════════════════════════


@router.get("/dashboard")
def dashboard() -> dict[str, Any]:
    """APP 首页仪表盘。"""
    events_path = RUNTIME_DIR / "risk_events.jsonl"
    now = datetime.now(timezone.utc)
    today_start = now.replace(hour=0, minute=0, second=0, microsecond=0).isoformat()

    total = 0
    today_total = 0
    today_high = 0
    distribution = {"low": 0, "medium": 0, "high": 0, "critical": 0}
    fraud_type_counts: dict[str, int] = {}
    recent_alerts: list[dict[str, Any]] = []
    # 近 7 天趋势
    trend_days: list[str] = []
    trend_map: dict[str, dict[str, int]] = {}

    for day_offset in range(6, -1, -1):
        day_str = (now - timedelta(days=day_offset)).strftime("%Y-%m-%d")
        trend_days.append(day_str)
        trend_map[day_str] = {"total": 0, "high_risk": 0}

    response_times: list[float] = []

    if events_path.exists():
        for line in events_path.read_text(encoding="utf-8").strip().splitlines():
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            total += 1
            identity = record.get("identity", {})
            risk = record.get("risk", {})
            ts = identity.get("created_at", "")
            level = risk.get("level", "low")
            script = risk.get("script_type", "unknown")
            distribution[level] = distribution.get(level, 0) + 1

            # 今日统计
            if ts >= today_start:
                today_total += 1
                if level in ("high", "critical"):
                    today_high += 1

            # 诈骗类型统计
            if script and script != "unknown":
                fraud_type_counts[script] = fraud_type_counts.get(script, 0) + 1

            # 趋势
            for day_str in trend_days:
                if ts.startswith(day_str):
                    trend_map[day_str]["total"] += 1
                    if level in ("high", "critical"):
                        trend_map[day_str]["high_risk"] += 1
                    break

            # 响应时间
            try:
                elapsed_str = record.get("decision", {}).get("elapsed_ms")
                if elapsed_str:
                    response_times.append(float(elapsed_str))
            except (ValueError, TypeError):
                pass

            # 最近告警
            if level in ("high", "critical") and len(recent_alerts) < 5:
                recent_alerts.append({
                    "session_id": identity.get("session_id", ""),
                    "event_id": identity.get("event_id", ""),
                    "timestamp": ts,
                    "risk_level": level,
                    "script_type": script,
                    "preview": _alert_preview_sentence(record),
                })

    avg_ms = int(sum(response_times) / len(response_times)) if response_times else 0
    fraud_type_stats = sorted(
        [{"type": k, "count": v} for k, v in fraud_type_counts.items()],
        key=lambda x: -x["count"],
    )[:10]

    return {
        "summary": {
            "total_detections": total,
            "today_detections": today_total,
            "high_risk_today": today_high,
            "avg_response_ms": avg_ms,
        },
        "risk_distribution": distribution,
        "recent_alerts": recent_alerts,
        "fraud_type_stats": fraud_type_stats,
        "response_trend": [
            {
                "date": day_str,
                "total": trend_map.get(day_str, {}).get("total", 0),
                "high_risk": trend_map.get(day_str, {}).get("high_risk", 0),
            }
            for day_str in trend_days
        ],
    }


def _alert_preview_sentence(record: dict[str, Any]) -> str:
    risk = record.get("risk", {})
    level_label = {"low": "低风险", "medium": "中风险", "high": "高风险", "critical": "危急风险"}.get(
        risk.get("level", ""), "未知"
    )
    script = risk.get("script_type", "未知")
    evidence_items = record.get("evidence", {}).get("items", []) or []
    detail = str(evidence_items[0]) if evidence_items else f"检测到{script}相关信号"
    return f"系统判断为{level_label}（{script}）：{_truncate(detail, 60)}"


# ═══════════════════════════════════════════════════════════════════════════
# 2.5  告警
# ═══════════════════════════════════════════════════════════════════════════


@router.get("/alerts")
def alerts_list(
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    level: str = Query(""),
) -> dict[str, Any]:
    """告警列表。"""
    events_path = RUNTIME_DIR / "risk_events.jsonl"
    items: list[dict[str, Any]] = []

    if events_path.exists():
        for line in events_path.read_text(encoding="utf-8").strip().splitlines():
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            risk = record.get("risk", {})
            rlevel = risk.get("level", "low")
            if rlevel not in ("high", "critical"):
                continue
            if level and rlevel != level:
                continue
            identity = record.get("identity", {})
            decision = record.get("decision", {})
            actions = decision.get("actions", []) or []
            items.append({
                "event_id": identity.get("event_id", ""),
                "session_id": identity.get("session_id", ""),
                "timestamp": identity.get("created_at", ""),
                "risk_level": rlevel,
                "risk_score": float(risk.get("score", 0.0)),
                "script_type": risk.get("script_type", "unknown"),
                "danger_index": int(risk.get("danger_index", 0)),
                "actions": actions,
                "action_labels": _action_labels(actions),
                "input_preview": _input_preview(record),
                "report_filename": _report_filename_from_record(record),
                "read": False,
            })

    items.sort(key=lambda i: i.get("timestamp", ""), reverse=True)
    total = len(items)
    start = (page - 1) * page_size
    end = start + page_size
    unread = sum(1 for i in items if not i.get("read", False))

    return {
        "items": items[start:end],
        "total": total,
        "unread_count": unread,
    }


@router.get("/alerts/poll")
def alerts_poll(since: str = Query("")) -> dict[str, Any]:
    """轮询新告警。"""
    events_path = RUNTIME_DIR / "risk_events.jsonl"
    server_time = datetime.now(timezone.utc).isoformat()
    new_alerts: list[dict[str, Any]] = []

    threshold = since.strip()
    if events_path.exists():
        for line in events_path.read_text(encoding="utf-8").strip().splitlines():
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            risk = record.get("risk", {})
            if risk.get("level", "low") not in ("high", "critical"):
                continue
            ts = record.get("identity", {}).get("created_at", "")
            if threshold and ts <= threshold:
                continue
            new_alerts.append({
                "event_id": record.get("identity", {}).get("event_id", ""),
                "risk_level": risk.get("level", "low"),
                "script_type": risk.get("script_type", "unknown"),
                "danger_index": int(risk.get("danger_index", 0)),
                "timestamp": ts,
            })

    return {
        "has_new": len(new_alerts) > 0,
        "new_alerts": new_alerts,
        "server_time": server_time,
    }


# ═══════════════════════════════════════════════════════════════════════════
# 2.6  报告摘要
# ═══════════════════════════════════════════════════════════════════════════


@router.get("/reports/{event_id}/summary")
def report_summary(event_id: str) -> dict[str, Any]:
    """移动端优化的报告摘要。"""
    # 先找 event record
    events_path = RUNTIME_DIR / "risk_events.jsonl"
    target: dict[str, Any] | None = None
    if events_path.exists():
        for line in events_path.read_text(encoding="utf-8").strip().splitlines():
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if record.get("identity", {}).get("event_id") == event_id:
                target = record
                break

    if target is None:
        raise HTTPException(status_code=404, detail=f"事件 {event_id} 不存在。")

    risk = target.get("risk", {})
    evidence = target.get("evidence", {})
    identity = target.get("identity", {})
    actions = target.get("decision", {}).get("actions", []) or []

    sid = identity.get("session_id", "")
    rid = identity.get("record_id", "")
    report_probe = REPORT_RUNTIME_DIR / f"{sid}_{rid}.md"
    markdown_available = report_probe.exists()

    # 寻找监护人通知
    notice_text = ""
    notices_path = RUNTIME_DIR / "guardian_notices.jsonl"
    if notices_path.exists():
        for line in notices_path.read_text(encoding="utf-8").strip().splitlines():
            if not line.strip():
                continue
            try:
                notice = json.loads(line)
            except json.JSONDecodeError:
                continue
            if notice.get("record_id") == rid:
                notice_text = notice.get("message", "")
                break

    if not notice_text and risk.get("level", "low") in ("high", "critical"):
        notice_text = "本次风险等级达到监护人通知条件，建议通知家人协助核实。"

    risk_label = {"low": "低风险", "medium": "中风险", "high": "高风险", "critical": "危急风险"}.get(
        risk.get("level", "low"), "未知"
    )

    return {
        "event_id": event_id,
        "title": "风险识别报告",
        "conclusion": (
            f"系统判断本次事件属于 **{risk_label}**，"
            f"主要风险类型为 **{risk.get('script_type', '未知')}**。"
            "建议先暂停相关付款、转账、验证码、屏幕共享等操作，再通过官方渠道或家属协助核实。"
        ),
        "risk_breakdown": {
            "level": risk_label,
            "score": float(risk.get("score", 0.0)),
            "danger_index": int(risk.get("danger_index", 0)),
            "script_type": risk.get("script_type", "unknown"),
            "secondary_types": risk.get("secondary_types", []) or [],
        },
        "suggested_actions": _action_labels(actions),
        "evidence_summary": evidence.get("items", [])[:5],
        "processing_trace": _route_trace_summary(target.get("decision", {}).get("route_trace", [])),
        "guardian_notice": notice_text or "未达到监护人通知条件。",
        "markdown_available": markdown_available,
        "markdown_filename": f"{sid}_{rid}.md" if markdown_available else "",
    }


ROUTE_LABEL_MAP: dict[str, str] = {
    "PRECHECK": "检查输入",
    "PERCEPTION": "整理感知结果",
    "INTENT_PREJUDGE": "规则初筛",
    "RAG_RETRIEVE": "案例检索",
    "LLM_REVIEW": "LLM复核",
    "RISK_DECISION": "决策融合",
    "PERSIST": "保存记录",
    "FAIL": "失败处理",
}


def _route_trace_summary(trace: list[str]) -> str:
    labels = [ROUTE_LABEL_MAP.get(step, step) for step in (trace or [])]
    return " → ".join(labels) if labels else "未记录"


# ═══════════════════════════════════════════════════════════════════════════
# 2.7  监护人联动
# ═══════════════════════════════════════════════════════════════════════════


@router.post("/guardian/notify")
def guardian_notify(req: GuardianNotifyRequest) -> dict[str, Any]:
    """确认通知监护人。"""
    notice_id = f"guardian_notice_{uuid4().hex[:12]}"
    now = datetime.now(timezone.utc).isoformat()

    # 从 risk_events 获取风险信息
    level = "medium"
    script_type = "unknown"
    events_path = RUNTIME_DIR / "risk_events.jsonl"
    if events_path.exists():
        for line in events_path.read_text(encoding="utf-8").strip().splitlines():
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if record.get("identity", {}).get("event_id") == req.event_id:
                risk = record.get("risk", {})
                level = risk.get("level", "medium")
                script_type = risk.get("script_type", "unknown")
                break

    risk_label = {"low": "低风险", "medium": "中风险", "high": "高风险", "critical": "危急风险"}.get(level, "未知")
    message = req.message.strip() or f"检测到疑似{script_type}，风险等级为{risk_label}。建议及时联系核实，提醒其暂停转账、验证码、屏幕共享等操作。"

    # 写入 guardian_notices.jsonl（如果目录不存在就创建）
    notice_record = {
        "notice_id": notice_id,
        "session_id": req.session_id,
        "event_id": req.event_id,
        "created_at": now,
        "risk_level": level,
        "script_type": script_type,
        "status": "ready_to_send",
        "message": message,
        "guardian_phone": req.guardian_phone,
    }
    RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    notices_path = RUNTIME_DIR / "guardian_notices.jsonl"
    with notices_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(notice_record, ensure_ascii=False, sort_keys=True) + "\n")

    return {
        "success": True,
        "notice_id": notice_id,
        "status": "ready_to_send",
        "message_preview": _truncate(message, 120),
    }


@router.get("/guardian/notices")
def guardian_notices_list() -> dict[str, Any]:
    """已发送通知列表。"""
    notices = []
    notices_path = RUNTIME_DIR / "guardian_notices.jsonl"
    if notices_path.exists():
        for line in notices_path.read_text(encoding="utf-8").strip().splitlines():
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            notices.append({
                "notice_id": record.get("notice_id", ""),
                "session_id": record.get("session_id", ""),
                "created_at": record.get("created_at", ""),
                "risk_level": record.get("risk_level", "low"),
                "script_type": record.get("script_type", "unknown"),
                "status": record.get("status", ""),
                "message": record.get("message", ""),
            })

    notices.sort(key=lambda n: n.get("created_at", ""), reverse=True)
    return {"items": notices}


# ═══════════════════════════════════════════════════════════════════════════
# 2.8  反诈知识库
# ═══════════════════════════════════════════════════════════════════════════

# 诈骗类型描述（从项目知识体系提取）
FRAUD_TYPE_DESCRIPTIONS: dict[str, dict[str, Any]] = {
    "冒充网购客服诈骗": {
        "description": "骗子冒充电商或物流客服，以退款、理赔、取消会员等为由诱导转账或索要验证码。",
        "risk_signals": ["索要验证码", "诱导共享屏幕", "要求下载APP", "引导脱离平台"],
    },
    "虚假购物服务类诈骗": {
        "description": "以低价购物或特殊服务为诱饵，诱导脱离正规平台私下交易，或付款后反复追加收费。",
        "risk_signals": ["脱离平台交易", "付款后追加收费", "低价引流"],
    },
    "冒充公检法人员诈骗": {
        "description": "冒充公安、检察院、法院等工作人员，以涉案、洗钱为由恐吓用户，要求转入所谓'安全账户'。",
        "risk_signals": ["安全账户", "案件威胁", "远程笔录", "禁止联系他人"],
    },
    "冒充领导、熟人类诈骗": {
        "description": "冒充领导、老师或熟人，以紧急转账或帮忙垫付为由骗取钱财。",
        "risk_signals": ["紧急转账要求", "拒绝电话核实", "冒充身份"],
    },
    "冒充银行工作人员诈骗": {
        "description": "以征信异常、账户冻结、百万保障到期等为由，诱导用户转账或提供敏感信息。",
        "risk_signals": ["征信恐吓", "刷流水验证", "安全验证"],
    },
    "网络贷款诈骗": {
        "description": "以无抵押、低利息贷款为诱饵，在放款前以手续费、保证金等名义要求用户缴费。",
        "risk_signals": ["放款前收费", "刷流水要求", "低门槛诱导"],
    },
    "兼职刷单诈骗": {
        "description": "以兼职刷单、点赞返佣为名，先小额返利，后以连单、卡单为由要求垫付大额资金。",
        "risk_signals": ["先垫付", "连单卡单", "高额佣金"],
    },
    "虚假网络投资理财类诈骗": {
        "description": "承诺稳赚不赔、高额回报，诱导用户在虚假平台投资，最终无法提现。",
        "risk_signals": ["稳赚不赔话术", "内幕消息", "账户冻结加金"],
    },
    "网络游戏产品虚假交易类诈骗": {
        "description": "以游戏账号、道具交易为名，诱导玩家脱离正规平台私下交易，再以各种理由骗取费用。",
        "risk_signals": ["私下交易", "注册费解冻费", "绕过平台"],
    },
    "婚恋、交友类诈骗": {
        "description": "在社交或婚恋平台建立感情后，以借钱周转、投资等名义骗取钱财。",
        "risk_signals": ["借钱周转", "手续费解冻", "感情诈骗"],
    },
    "裸聊敲诈类诈骗": {
        "description": "诱导用户进行裸聊并录制视频，以传播私密视频为威胁实施勒索。",
        "risk_signals": ["裸聊诱导", "威胁传播", "通讯录勒索"],
    },
}


@router.get("/knowledge/types")
def knowledge_types() -> dict[str, Any]:
    """获取诈骗类型列表。"""
    # 从 knowledge 数据统计案例数
    case_counts: dict[str, int] = {}
    knowledge_path = Path("data/knowledge/fraud_cases.jsonl")
    if knowledge_path.exists():
        for line in knowledge_path.read_text(encoding="utf-8").strip().splitlines():
            if not line.strip():
                continue
            try:
                case = json.loads(line)
            except json.JSONDecodeError:
                continue
            ft = str(case.get("fraud_type", "")).strip()
            if ft:
                case_counts[ft] = case_counts.get(ft, 0) + 1

    types = []
    for type_id, info in FRAUD_TYPE_DESCRIPTIONS.items():
        types.append({
            "id": type_id,
            "label": type_id,
            "description": info["description"],
            "risk_signals": info["risk_signals"],
            "case_count": case_counts.get(type_id, 0),
        })

    types.sort(key=lambda t: -t["case_count"])
    return {"types": types}


@router.get("/knowledge/tips")
def knowledge_tips() -> dict[str, Any]:
    """获取防骗小贴士。"""
    # 先从 knowledge 库取，没有就返回内置默认
    tips: list[str] = []
    tips_path = Path("data/knowledge/intervention_tips.jsonl")
    if tips_path.exists():
        for line in tips_path.read_text(encoding="utf-8").strip().splitlines():
            if not line.strip():
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            content = str(entry.get("content", "") or entry.get("tip", "")).strip()
            if content:
                tips.append(content)

    if not tips:
        tips = [
            '任何人以"安全账户"、"资金核查"为由要求转账，都是诈骗。',
            '不要向任何人透露短信验证码，包括自称"客服"、"民警"的人。',
            '96110 是全国统一反诈预警劝阻咨询电话。',
            '正规的网购退款会原路返回，不需要你提供验证码或下载其他APP。',
            '公安机关不会通过电话、QQ、微信等方式做远程笔录。',
            '任何要求先垫付、先付款的兼职都是刷单诈骗。',
            '正规贷款不会在放款前收取任何费用。',
            '接到自称熟人的转账请求，务必通过电话或视频核实身份。',
        ]

    return {"tips": tips}
