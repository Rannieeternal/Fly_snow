from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from uuid import uuid4

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.agents.orchestrator_agent import OrchestratorAgent
from app.schemas.events import IngestEvent
from app.services.config_loader import DEFAULT_TEMPLATE_PATH
from app.services.perception_ingest_service import PerceptionIngestService


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the complete anti-fraud pipeline: OCR/ASR -> Perception -> Orchestrator."
    )
    parser.add_argument("--config", default=str(DEFAULT_TEMPLATE_PATH), help="Path to runtime config JSON.")
    parser.add_argument("--session-id", default="", help="Session identifier. Auto-generated if omitted.")
    parser.add_argument("--event-id", default="", help="Optional event identifier.")
    parser.add_argument("--image", default="", help="Path or media reference for the input image/frame.")
    parser.add_argument("--audio", default="", help="Path or media reference for the input audio.")
    parser.add_argument("--chat-text", default="", help="Optional chat text supplied directly.")
    parser.add_argument("--ocr-text", default="", help="Optional OCR text supplied directly. Skips OCR when set.")
    parser.add_argument("--asr-text", default="", help="Optional ASR text supplied directly. Skips ASR when set.")
    parser.add_argument("--paddlex-cache-home", default="", help="Optional writable PaddleX cache directory.")
    parser.add_argument("--ocr-device", default="", help="Override OCR device, for example cpu or gpu.")
    parser.add_argument("--ocr-precision", default="", help="Override OCR precision, for example fp32 or fp16.")
    parser.add_argument(
        "--enable-hpi",
        choices=("true", "false"),
        default="false",
        help="Whether to request PaddleOCR HPI when OCR is used.",
    )
    parser.add_argument("--asr-device", default="", help="Override ASR device, for example cpu or cuda:0.")
    parser.add_argument(
        "--visual-tag",
        action="append",
        default=[],
        help="Optional visual tag. Repeat this option to pass multiple tags.",
    )
    parser.add_argument(
        "--risk-hint",
        action="append",
        default=[],
        help="Optional risk hint. Repeat this option to pass multiple hints.",
    )
    parser.add_argument("--warmup", action="store_true", help="Warm up OCR/ASR models before running the pipeline.")
    return parser


def build_payload(args: argparse.Namespace) -> IngestEvent:
    session_id = args.session_id.strip() or f"session_{uuid4().hex[:12]}"
    raw_refs: dict[str, str] = {}
    if args.image.strip():
        raw_refs["image"] = args.image.strip()
    if args.audio.strip():
        raw_refs["audio"] = args.audio.strip()

    payload: dict[str, object] = {
        "session_id": session_id,
        "sources": [],
        "chat_text": args.chat_text.strip(),
        "asr_text": args.asr_text.strip(),
        "ocr_text": args.ocr_text.strip(),
        "visual_tags": [item.strip() for item in args.visual_tag if item.strip()],
        "risk_hints": [item.strip() for item in args.risk_hint if item.strip()],
        "raw_refs": raw_refs,
    }
    if args.event_id.strip():
        payload["event_id"] = args.event_id.strip()
    return IngestEvent(**payload)


def main() -> int:
    args = build_parser().parse_args()
    try:
        ingest_event = build_payload(args)
    except Exception as exc:
        print(
            json.dumps(
                {"error": str(exc), "error_type": exc.__class__.__name__, "stage": "build_payload"},
                ensure_ascii=False,
                indent=2,
            )
        )
        return 2

    try:
        if args.paddlex_cache_home.strip():
            os.environ["PADDLE_PDX_CACHE_HOME"] = args.paddlex_cache_home.strip()
        ingest_service = PerceptionIngestService(config_path=args.config)
        if args.ocr_device.strip():
            ingest_service.ocr_service.enabled = True
            ingest_service.ocr_service.use_gpu = args.ocr_device.strip().startswith("gpu")
            ingest_service.ocr_service.device = args.ocr_device.strip()
            ingest_service.ocr_service.enable_mkldnn = not ingest_service.ocr_service.use_gpu
            ingest_service.ocr_service._client = None
        if args.ocr_precision.strip():
            ingest_service.ocr_service.precision = args.ocr_precision.strip()
            ingest_service.ocr_service._client = None
        ingest_service.ocr_service.enable_hpi = args.enable_hpi == "true"
        ingest_service.ocr_service._client = None
        if args.asr_device.strip():
            ingest_service.asr_service.enabled = True
            ingest_service.asr_service.device = args.asr_device.strip()
            ingest_service.asr_service._client = None
        if args.warmup:
            ingest_service.warmup()
        orchestrator = OrchestratorAgent(config_path=args.config)

        perception_event, metadata = ingest_service.ingest(ingest_event)
        decision = orchestrator.run(perception_event)
    except Exception as exc:
        print(
            json.dumps(
                {
                    "error": str(exc),
                    "error_type": exc.__class__.__name__,
                    "stage": "pipeline_run",
                    "session_id": ingest_event.session_id,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 1

    output = {
        "input": ingest_event.model_dump(mode="json"),
        "runtime_overrides": {
            "paddlex_cache_home": os.environ.get("PADDLE_PDX_CACHE_HOME", ""),
            "ocr_device": ingest_service.ocr_service.device,
            "ocr_precision": ingest_service.ocr_service.precision,
            "enable_hpi": ingest_service.ocr_service.enable_hpi,
            "asr_device": ingest_service.asr_service.device,
        },
        "metadata": metadata,
        "perception_event": perception_event.model_dump(mode="json"),
        "decision": decision.model_dump(mode="json"),
    }
    _write_json(output)
    return 0


def _write_json(payload: dict[str, object]) -> None:
    content = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    sys.stdout.buffer.write(content.encode("utf-8", errors="replace"))


if __name__ == "__main__":
    raise SystemExit(main())
