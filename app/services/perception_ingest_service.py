from __future__ import annotations

from pathlib import Path
from typing import Any

from app.agents.perception_agent import PerceptionAgent
from app.schemas.events import IngestEvent, PerceptionEvent
from app.services.asr_service import ASRService
from app.services.config_loader import DEFAULT_TEMPLATE_PATH
from app.services.ocr_service import OCRService


class PerceptionIngestService:
    """Enrich raw ingest payloads with OCR/ASR before building a PerceptionEvent."""

    def __init__(
        self,
        config_path: str | Path = DEFAULT_TEMPLATE_PATH,
        perception_agent: PerceptionAgent | None = None,
        ocr_service: OCRService | None = None,
        asr_service: ASRService | None = None,
    ) -> None:
        self.config_path = Path(config_path)
        self.perception_agent = perception_agent or PerceptionAgent(config_path=self.config_path)
        self.ocr_service = ocr_service or OCRService(config_path=self.config_path)
        self.asr_service = asr_service or ASRService(config_path=self.config_path)

    def warmup(self) -> None:
        self.ocr_service.warmup()
        self.asr_service.warmup()

    def ingest(self, payload: IngestEvent | dict[str, Any]) -> tuple[PerceptionEvent, dict[str, Any]]:
        raw = payload.model_dump() if isinstance(payload, IngestEvent) else dict(payload)
        raw_refs = raw.get("raw_refs", {}) or {}
        metadata: dict[str, Any] = {
            "ocr": {"used": False, "status": "skipped"},
            "asr": {"used": False, "status": "skipped"},
            "dual_channel": {
                "ocr_text_provided": bool(str(raw.get("ocr_text", "")).strip()),
                "asr_text_provided": bool(str(raw.get("asr_text", "")).strip()),
            },
            "warnings": [],
        }

        if not str(raw.get("ocr_text", "")).strip():
            image_ref = raw_refs.get("image") or raw_refs.get("frame")
            if image_ref:
                try:
                    ocr_result = self.ocr_service.analyze_image(str(image_ref))
                    normalized_ocr_text = str(ocr_result.get("ocr_text_normalized", "")).strip()
                    fallback_ocr_text = str(ocr_result.get("ocr_text", "")).strip()
                    ocr_text = normalized_ocr_text or fallback_ocr_text
                    augmented_ocr_text = str(
                        ocr_result.get("ocr_text_augmented_normalized")
                        or ocr_result.get("ocr_text_augmented")
                        or ""
                    ).strip()
                    if ocr_text:
                        raw["ocr_text"] = ocr_text
                        if augmented_ocr_text:
                            raw["ocr_text_augmented"] = augmented_ocr_text
                        raw["image_scene"] = ocr_result.get("scene", "general_image")
                        raw["image_form_factor"] = ocr_result.get("image_form_factor", "general_image")
                        raw["chat_ocr_messages"] = ocr_result.get("chat_ocr_messages", [])
                        raw["entities"] = self._merge_entities(raw.get("entities", {}), ocr_result.get("entities", {}))
                        raw["risk_hints"] = self._merge_risk_hints(raw.get("risk_hints", []), ocr_result.get("entities", {}))
                        raw["visual_tags"] = self._merge_visual_tags(
                            raw.get("visual_tags", []),
                            raw.get("image_scene"),
                            raw.get("image_form_factor"),
                        )
                        metadata["ocr"] = {
                            "used": True,
                            "status": "generated",
                            "source_ref": image_ref,
                            "scene": ocr_result.get("scene", "general_image"),
                            "image_form_factor": ocr_result.get("image_form_factor", "general_image"),
                            "chat_message_count": len(ocr_result.get("chat_ocr_messages", [])),
                            "vlm_fallback_recommended": bool(ocr_result.get("vlm_fallback_recommended", False)),
                            "text_source": "ocr_text_normalized" if normalized_ocr_text else "ocr_text",
                            "augmented_text_available": bool(augmented_ocr_text),
                        }
                    else:
                        metadata["ocr"] = {
                            "used": False,
                            "status": "empty",
                            "source_ref": image_ref,
                            "scene": ocr_result.get("scene", "general_image"),
                            "vlm_fallback_recommended": bool(ocr_result.get("vlm_fallback_recommended", False)),
                        }
                except Exception as exc:
                    metadata["ocr"] = {"used": False, "status": "failed", "source_ref": image_ref}
                    metadata["warnings"].append(f"OCR failed: {exc}")
            else:
                metadata["ocr"]["status"] = "missing_raw_ref"
        else:
            metadata["ocr"] = {"used": False, "status": "passthrough"}

        if not str(raw.get("asr_text", "")).strip():
            audio_ref = raw_refs.get("audio")
            if audio_ref:
                try:
                    asr_text = self.asr_service.transcribe(str(audio_ref))
                    if asr_text:
                        raw["asr_text"] = asr_text
                        metadata["asr"] = {"used": True, "status": "generated", "source_ref": audio_ref}
                    else:
                        metadata["asr"] = {"used": False, "status": "empty", "source_ref": audio_ref}
                except Exception as exc:
                    metadata["asr"] = {"used": False, "status": "failed", "source_ref": audio_ref}
                    metadata["warnings"].append(f"ASR failed: {exc}")
            else:
                metadata["asr"]["status"] = "missing_raw_ref"
        else:
            metadata["asr"] = {"used": False, "status": "passthrough"}

        perception_event = self.perception_agent.run(raw)
        return perception_event, metadata

    @staticmethod
    def _merge_visual_tags(existing: Any, image_scene: Any, image_form_factor: Any) -> list[str]:
        tags: list[str] = []
        for value in existing if isinstance(existing, list) else [existing]:
            text = str(value or "").strip()
            if text:
                tags.append(text)

        scene = str(image_scene or "").strip()
        form_factor = str(image_form_factor or "").strip()
        if scene:
            tags.append(scene)
            tags.append(f"{scene}_ui")
            if scene in {"chat_screenshot", "mixed_screenshot"}:
                tags.append("chat_context_ui")
        if form_factor:
            tags.append(form_factor)
            tags.append(f"{form_factor}_ui")
            if form_factor in {"mobile_chat", "desktop_chat"}:
                tags.append("chat_context_ui")

        deduped: list[str] = []
        seen: set[str] = set()
        for tag in tags:
            if tag not in seen:
                seen.add(tag)
                deduped.append(tag)
        return deduped

    @staticmethod
    def _merge_entities(existing: Any, ocr_entities: Any) -> dict[str, list[str]]:
        merged: dict[str, list[str]] = {}

        def _extend(target_key: str, values: Any) -> None:
            if values is None:
                return
            if isinstance(values, list):
                items = [str(item).strip() for item in values if str(item).strip()]
            else:
                items = [str(values).strip()] if str(values).strip() else []
            if not items:
                return
            merged.setdefault(target_key, [])
            merged[target_key].extend(items)

        if isinstance(existing, dict):
            for key, values in existing.items():
                _extend(str(key).strip(), values)

        if isinstance(ocr_entities, dict):
            key_mapping = {
                "links": "link",
                "platforms": "platform",
                "contacts": "account",
            }
            for key, values in ocr_entities.items():
                mapped_key = key_mapping.get(str(key).strip(), str(key).strip())
                _extend(mapped_key, values)

        deduped: dict[str, list[str]] = {}
        for key, values in merged.items():
            seen: set[str] = set()
            unique_values: list[str] = []
            for value in values:
                if value not in seen:
                    seen.add(value)
                    unique_values.append(value)
            if unique_values:
                deduped[key] = unique_values
        return deduped

    @staticmethod
    def _merge_risk_hints(existing: Any, ocr_entities: Any) -> list[str]:
        hints: list[str] = []
        values = existing if isinstance(existing, list) else [existing]
        for value in values:
            text = str(value or "").strip()
            if text:
                hints.append(text)
        if isinstance(ocr_entities, dict):
            for value in ocr_entities.get("risk_keywords", []):
                text = str(value or "").strip()
                if text:
                    hints.append(text)

        deduped: list[str] = []
        seen: set[str] = set()
        for hint in hints:
            if hint not in seen:
                seen.add(hint)
                deduped.append(hint)
        return deduped
