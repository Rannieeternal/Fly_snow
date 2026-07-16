from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.services.asr_service import ASRService


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run a local ASR smoke test without pytest.")
    parser.add_argument("audio", help="Path to a local audio file.")
    parser.add_argument(
        "--mode",
        choices=("asr", "ingest"),
        default="asr",
        help="Test only ASRService or the full /perception/ingest service path.",
    )
    parser.add_argument(
        "--config",
        default="config/agent_requirements_template.json",
        help="Path to runtime config JSON.",
    )
    parser.add_argument("--device", help="Override ASR device, for example cpu or cuda:0.")
    parser.add_argument("--hub", help="Override FunASR model hub, for example ms.")
    parser.add_argument("--session-id", default="asr_smoke_001", help="Session id for ingest mode.")
    return parser


def apply_overrides(service: ASRService, args: argparse.Namespace) -> None:
    service.enabled = True
    if args.device:
        service.device = args.device
    if args.hub:
        service.hub = args.hub
    service._client = None


def run_asr(args: argparse.Namespace) -> dict[str, Any]:
    service = ASRService(config_path=args.config)
    apply_overrides(service, args)
    text = service.transcribe(args.audio)
    return {
        "mode": "asr",
        "audio": str(Path(args.audio).resolve()),
        "device": service.device,
        "hub": service.hub,
        "text": text,
        "text_length": len(text),
    }


def run_ingest(args: argparse.Namespace) -> dict[str, Any]:
    from app.services.perception_ingest_service import PerceptionIngestService

    service = PerceptionIngestService(config_path=args.config)
    apply_overrides(service.asr_service, args)
    perception_event, metadata = service.ingest(
        {
            "session_id": args.session_id,
            "raw_refs": {"audio": str(Path(args.audio).resolve())},
        }
    )
    return {
        "mode": "ingest",
        "audio": str(Path(args.audio).resolve()),
        "device": service.asr_service.device,
        "hub": service.asr_service.hub,
        "metadata": metadata,
        "perception_event": perception_event.model_dump(mode="json"),
    }


def main() -> int:
    args = build_parser().parse_args()
    audio_path = Path(args.audio)
    if not audio_path.exists():
        print(json.dumps({"error": f"audio file not found: {audio_path}"}, ensure_ascii=False, indent=2))
        return 1

    try:
        result = run_asr(args) if args.mode == "asr" else run_ingest(args)
    except Exception as exc:
        print(
            json.dumps(
                {
                    "error": str(exc),
                    "error_type": exc.__class__.__name__,
                    "audio": str(audio_path.resolve()),
                    "mode": args.mode,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 1

    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
