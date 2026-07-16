from __future__ import annotations

import asyncio
import base64
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, ValidationError

from app.agents.orchestrator_agent import OrchestratorAgent
from app.api.mobile_api import router as mobile_router
from app.schemas.events import DecisionEvent, IngestEvent, IngestResponse, PerceptionEvent
from app.services.perception_ingest_service import PerceptionIngestService

app = FastAPI(title="anti_fraud orchestrator", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── 注册移动端 API 路由 ──
app.include_router(mobile_router)

agent = OrchestratorAgent()
ingest_service = PerceptionIngestService()


# ── 启动时预热 OCR/ASR 模型（避免首次请求超时）──
@app.on_event("startup")
def _warmup_models_on_startup() -> None:
    """在服务启动时对 OCR 和 ASR 模型做一次真实推理，
    强制加载模型权重，这样第一个用户请求不会因模型加载而超时。"""
    import logging
    import tempfile

    logger = logging.getLogger("uvicorn")
    logger.info("预热 OCR/ASR 模型，请稍候...")

    # 预热 OCR：用一张极小的纯黑图片触发真实模型加载
    from PIL import Image
    dummy_img = Image.new("RGB", (64, 64), color=(0, 0, 0))
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
        dummy_path = Path(f.name)
        dummy_img.save(dummy_path)
    try:
        _ocr = ingest_service.ocr_service
        if _ocr.enabled:
            _ocr.analyze_image(str(dummy_path))
            logger.info("OCR 模型预热完成")
    except Exception as exc:
        logger.warning("OCR 预热失败: %s", exc)
    finally:
        dummy_path.unlink(missing_ok=True)

    # 预热 ASR：用一段极短的静音 wav 触发模型加载
    try:
        import struct
        import wave

        asr_dummy = Path(tempfile.gettempdir()) / "_asr_warmup.wav"
        # 生成 0.5 秒 16kHz 16-bit 单声道静音 PCM
        sample_rate = 16000
        duration = 0.5
        n_samples = int(sample_rate * duration)
        with wave.open(str(asr_dummy), "w") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(struct.pack(f"<{n_samples}h", *([0] * n_samples)))

        _asr = ingest_service.asr_service
        if _asr.enabled:
            _asr.transcribe(str(asr_dummy))
            logger.info("ASR 模型预热完成")
        asr_dummy.unlink(missing_ok=True)
    except Exception as exc:
        logger.warning("ASR 预热失败: %s", exc)

    logger.info("模型预热阶段结束")
REPORT_RUNTIME_DIR = Path("reports/runtime").resolve()
UPLOAD_RUNTIME_DIR = Path(".tmp/uploads").resolve()
MAX_UPLOAD_BYTES = 25 * 1024 * 1024

ALLOWED_UPLOAD_SUFFIXES = {
    "image": {".jpg", ".jpeg", ".png", ".webp", ".bmp"},
    "audio": {".mp3", ".wav", ".m4a", ".flac", ".aac", ".ogg"},
}


class UploadedMedia(BaseModel):
    kind: str = Field(pattern="^(image|audio)$")
    filename: str
    content_type: str = ""
    content_base64: str


class FullRunUploadRequest(BaseModel):
    session_id: str
    file: UploadedMedia
    chat_text: str = ""
    visual_tags: list[str] = Field(default_factory=list)
    risk_hints: list[str] = Field(default_factory=list)
    sources: list[str] = Field(default_factory=list)


@app.get("/health")
def health() -> dict[str, Any]:
    models_ready = _check_models_ready()
    return {
        "status": "ok",
        "version": app.version,
        "server_time": datetime.now(timezone.utc).isoformat(),
        "models_ready": models_ready,
    }


def _check_models_ready() -> bool:
    """Check if OCR/ASR services are instantiated and ready."""
    try:
        ocr_ok = bool(ingest_service.ocr_service)
        asr_ok = bool(ingest_service.asr_service)
        return ocr_ok and asr_ok
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Unified error response helper
# ---------------------------------------------------------------------------

@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": True,
            "code": _http_status_to_code(exc.status_code),
            "message": str(exc.detail),
        },
    )


@app.exception_handler(ValidationError)
async def validation_exception_handler(request: Request, exc: ValidationError) -> JSONResponse:
    return JSONResponse(
        status_code=422,
        content={
            "error": True,
            "code": "VALIDATION_ERROR",
            "message": str(exc),
        },
    )


@app.exception_handler(RequestValidationError)
async def request_validation_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    errors = exc.errors()
    messages = [f"{'.'.join(str(loc) for loc in e.get('loc', []))}: {e.get('msg', '')}" for e in errors]
    return JSONResponse(
        status_code=422,
        content={
            "error": True,
            "code": "VALIDATION_ERROR",
            "message": "; ".join(messages),
        },
    )


@app.exception_handler(ValueError)
async def value_error_handler(request: Request, exc: ValueError) -> JSONResponse:
    return JSONResponse(
        status_code=400,
        content={
            "error": True,
            "code": "INVALID_PARAM",
            "message": str(exc),
        },
    )


@app.exception_handler(Exception)
async def generic_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    return JSONResponse(
        status_code=500,
        content={
            "error": True,
            "code": "INTERNAL_ERROR",
            "message": str(exc) if _is_dev() else "服务器内部错误",
        },
    )


def _http_status_to_code(status: int) -> str:
    codes: dict[int, str] = {
        400: "INVALID_PARAM",
        404: "NOT_FOUND",
        413: "FILE_TOO_LARGE",
        422: "BUSINESS_ERROR",
        500: "INTERNAL_ERROR",
    }
    return codes.get(status, "UNKNOWN_ERROR")


def _is_dev() -> bool:
    return True  # 开发阶段始终暴露错误详情


@app.post("/orchestrator/decision", response_model=DecisionEvent)
def orchestrate(event: PerceptionEvent) -> DecisionEvent:
    return agent.run(event)


@app.post("/perception/ingest", response_model=IngestResponse)
def ingest(event: IngestEvent) -> IngestResponse:
    try:
        perception_event, metadata = ingest_service.ingest(event)
    except (ValueError, RuntimeError, ValidationError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return IngestResponse(perception_event=perception_event, metadata=metadata)


@app.post("/agent/full-run")
def full_run(event: IngestEvent) -> dict[str, Any]:
    """Run ingest, Agent decision, persistence, and return the markdown report."""
    try:
        perception_event, ingest_metadata = ingest_service.ingest(event)
        decision = agent.run(perception_event)
    except (ValueError, RuntimeError, ValidationError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return {
        "session_id": decision.session_id,
        "ingest_metadata": ingest_metadata,
        "perception_event": perception_event.model_dump(mode="json"),
        "decision": decision.model_dump(mode="json"),
        "report": _load_report_from_decision(decision),
    }


@app.post("/agent/full-run-upload")
def full_run_upload(request: FullRunUploadRequest) -> dict[str, Any]:
    """Accept a browser-selected file as base64 JSON, then run the full Agent chain."""
    media_path = _save_uploaded_media(request.file, request.session_id)
    raw_refs = {request.file.kind: str(media_path)}
    event = IngestEvent(
        session_id=request.session_id,
        sources=request.sources or [request.file.kind],
        chat_text=request.chat_text,
        visual_tags=request.visual_tags,
        risk_hints=request.risk_hints,
        raw_refs=raw_refs,
    )
    payload = full_run(event)
    payload["upload"] = {
        "kind": request.file.kind,
        "filename": request.file.filename,
        "stored_path": str(media_path),
        "content_type": request.file.content_type,
    }
    return payload


@app.get("/reports/runtime")
def list_runtime_reports(limit: int = 20) -> dict[str, Any]:
    limit = max(1, min(int(limit), 100))
    if not REPORT_RUNTIME_DIR.exists():
        return {"reports": []}

    files = sorted(
        (path for path in REPORT_RUNTIME_DIR.glob("*.md") if path.is_file()),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )[:limit]
    return {
        "reports": [
            {
                "filename": path.name,
                "path": str(path),
                "size": path.stat().st_size,
                "updated_at": path.stat().st_mtime,
            }
            for path in files
        ]
    }


@app.get("/reports/runtime/{filename}")
def get_runtime_report(filename: str) -> dict[str, Any]:
    report_path = _safe_runtime_report_path(filename)
    if not report_path.exists() or not report_path.is_file():
        raise HTTPException(status_code=404, detail="Report not found.")
    return {
        "filename": report_path.name,
        "path": str(report_path),
        "markdown": report_path.read_text(encoding="utf-8"),
    }


# ═══════════════════════════════════════════════════════════════════════════════
# WebSocket — 实时告警推送
# ═══════════════════════════════════════════════════════════════════════════════

RUNTIME_DIR = Path("data/runtime")


@app.websocket("/ws/mobile/alerts")
async def ws_mobile_alerts(websocket: WebSocket) -> None:
    await websocket.accept()
    last_ts = datetime.now(timezone.utc).isoformat()
    try:
        while True:
            events_path = RUNTIME_DIR / "risk_events.jsonl"
            new_alerts: list[dict[str, Any]] = []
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
                    if ts <= last_ts:
                        continue
                    new_alerts.append({
                        "event_id": record.get("identity", {}).get("event_id", ""),
                        "session_id": record.get("identity", {}).get("session_id", ""),
                        "risk_level": risk.get("level", "low"),
                        "risk_score": float(risk.get("score", 0.0)),
                        "script_type": risk.get("script_type", "unknown"),
                        "danger_index": int(risk.get("danger_index", 0)),
                        "timestamp": ts,
                    })
            if new_alerts:
                last_ts = max(a["timestamp"] for a in new_alerts)
                await websocket.send_json({"has_new": True, "new_alerts": new_alerts})
            else:
                await websocket.send_json({"has_new": False, "new_alerts": []})
            await asyncio.sleep(3)
    except WebSocketDisconnect:
        pass


# ═══════════════════════════════════════════════════════════════════════════════
# Internal helpers
# ═══════════════════════════════════════════════════════════════════════════════


def _load_report_from_decision(decision: DecisionEvent) -> dict[str, Any]:
    report_path_raw = str((decision.metadata or {}).get("report_path", "") or "")
    if not report_path_raw:
        return {"available": False, "path": "", "filename": "", "markdown": ""}

    report_path = Path(report_path_raw).resolve()
    try:
        report_path.relative_to(REPORT_RUNTIME_DIR)
    except ValueError as exc:
        raise HTTPException(status_code=500, detail="Report path is outside runtime report directory.") from exc

    if not report_path.exists() or not report_path.is_file():
        return {"available": False, "path": str(report_path), "filename": report_path.name, "markdown": ""}

    return {
        "available": True,
        "path": str(report_path),
        "filename": report_path.name,
        "markdown": report_path.read_text(encoding="utf-8"),
    }


def _safe_runtime_report_path(filename: str) -> Path:
    if not filename.endswith(".md") or Path(filename).name != filename:
        raise HTTPException(status_code=400, detail="Invalid report filename.")

    report_path = (REPORT_RUNTIME_DIR / filename).resolve()
    try:
        report_path.relative_to(REPORT_RUNTIME_DIR)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Invalid report filename.") from exc
    return report_path


def _save_uploaded_media(file: UploadedMedia, session_id: str) -> Path:
    suffix = Path(file.filename).suffix.lower()
    if suffix not in ALLOWED_UPLOAD_SUFFIXES[file.kind]:
        allowed = ", ".join(sorted(ALLOWED_UPLOAD_SUFFIXES[file.kind]))
        raise HTTPException(status_code=400, detail=f"Unsupported {file.kind} file type. Allowed: {allowed}.")

    try:
        content = _decode_base64_payload(file.content_base64)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail=f"Uploaded file exceeds {MAX_UPLOAD_BYTES} bytes.")

    UPLOAD_RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    safe_session = re.sub(r"[^0-9A-Za-z_.-]+", "_", session_id)[:80] or "session"
    filename = f"{safe_session}_{uuid4().hex[:12]}{suffix}"
    path = (UPLOAD_RUNTIME_DIR / filename).resolve()
    try:
        path.relative_to(UPLOAD_RUNTIME_DIR)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Invalid upload filename.") from exc
    path.write_bytes(content)
    return path


def _decode_base64_payload(value: str) -> bytes:
    text = str(value or "").strip()
    if not text:
        raise ValueError("content_base64 is required.")
    if "," in text and text.lower().startswith("data:"):
        text = text.split(",", 1)[1]
    try:
        return base64.b64decode(text, validate=True)
    except Exception as exc:
        raise ValueError("content_base64 is not valid base64.") from exc
