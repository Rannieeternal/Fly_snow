from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.services.ocr_service import OCRService


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run a local OCR smoke test without pytest.")
    parser.add_argument("image", help="Path to a local image file.")
    parser.add_argument(
        "--config",
        default="config/agent_requirements_template.json",
        help="Path to runtime config JSON.",
    )
    parser.add_argument(
        "--device",
        default="gpu",
        help="Override OCR device, for example cpu or gpu.",
    )
    parser.add_argument(
        "--precision",
        default="fp16",
        help="Override OCR precision, for example fp32 or fp16.",
    )
    parser.add_argument(
        "--enable-hpi",
        choices=("true", "false"),
        default="false",
        help="Whether to request PaddleOCR high-performance inference plugin.",
    )
    return parser


def build_terminal_output(result: dict[str, Any]) -> dict[str, Any]:
    return {
        "scene": result.get("scene"),
        "image_form_factor": result.get("image_form_factor"),
        "ocr_text_normalized": result.get("ocr_text_normalized", ""),
        "chat_ocr_messages_normalized": result.get("chat_ocr_messages_normalized", []),
        "ocr_lines_normalized": result.get("ocr_lines_normalized", []),
        "entities": result.get("entities", {}),
        "structure_confidence": result.get("structure_confidence"),
        "vlm_fallback_recommended": result.get("vlm_fallback_recommended"),
        "fallback_reasons": result.get("fallback_reasons", []),
        "runtime_overrides": {
            "device": result.get("_runtime_device"),
            "precision": result.get("_runtime_precision"),
            "enable_hpi": result.get("_runtime_enable_hpi"),
        },
    }


def main() -> int:
    args = build_parser().parse_args()
    image_path = Path(args.image)
    if not image_path.exists():
        print(json.dumps({"error": f"image file not found: {image_path}"}, ensure_ascii=False, indent=2))
        return 1

    try:
        service = OCRService(config_path=args.config)
        service.enabled = True
        service.use_gpu = args.device.startswith("gpu")
        service.device = args.device
        service.precision = args.precision
        service.enable_hpi = args.enable_hpi == "true"
        service.enable_mkldnn = not service.use_gpu
        service._client = None
        result = service.analyze_image(str(image_path.resolve()))
        result["_runtime_device"] = service.device
        result["_runtime_precision"] = service.precision
        result["_runtime_enable_hpi"] = service.enable_hpi
    except Exception as exc:
        print(
            json.dumps(
                {
                    "error": str(exc),
                    "error_type": exc.__class__.__name__,
                    "image": str(image_path.resolve()),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 1

    print(json.dumps(build_terminal_output(result), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
