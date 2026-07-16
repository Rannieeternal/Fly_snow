from __future__ import annotations

import os
import re
import tempfile
import unicodedata
import warnings
from statistics import median
from pathlib import Path
from threading import Lock
from typing import Any, ClassVar

from app.services.config_loader import ConfigLoader, DEFAULT_TEMPLATE_PATH
from app.services.media_resolver import MediaResolver

PAYMENT_KEYWORDS = (
    "支付",
    "付款",
    "转账",
    "收款",
    "银行卡",
    "账单",
    "交易单号",
    "支付方式",
    "收款方",
    "零钱",
    "财付通",
    "支付宝",
    "余额",
    "¥",
    "￥",
    "元",
)
FORM_DETAIL_KEYWORDS = (
    "订单详情",
    "订单号",
    "交易单号",
    "商户单号",
    "经营单号",
    "支付时间",
    "创建时间",
    "当前状态",
    "收单机构",
    "支付方式",
    "收款方",
    "账单服务",
)
SYSTEM_NOTICE_KEYWORDS = ("通知", "系统", "提醒", "风险", "警告", "违规", "封禁", "异常", "处理结果")
POPUP_KEYWORDS = ("允许", "取消", "确认", "继续", "稍后", "知道了", "重新", "开启", "权限", "弹窗")
RISK_KEYWORDS = (
    "进群",
    "会费",
    "返佣",
    "提成",
    "垫付",
    "解冻",
    "验证",
    "验证码",
    "链接",
    "下载",
    "转账",
    "付款",
    "刷单",
)
PLATFORM_KEYWORDS = ("微信", "支付宝", "银行卡", "QQ", "Telegram", "淘宝", "京东", "抖音")
CHAT_CONTEXT_KEYWORDS = (
    "撤回",
    "群公告",
    "群文件",
    "@全体成员",
    "在线",
    "发送",
)


class OCRService:
    """PaddleOCR-backed OCR service with separate mobile/desktop chat handling."""

    _shared_clients: ClassVar[dict[tuple[str, ...], Any]] = {}
    _shared_clients_lock: ClassVar[Lock] = Lock()

    def __init__(self, config_path: str | Path = DEFAULT_TEMPLATE_PATH, resolver: MediaResolver | None = None) -> None:
        loader = ConfigLoader(config_path)
        config = loader.section("ingest_service", {}).get("ocr", {})
        cache_config = loader.section("cache", {})
        config_root = Path(config_path).resolve().parent
        default_cache_root = Path(str(cache_config.get("root", config_root.parent / ".cache")))
        default_cache_home = Path(str(cache_config.get("paddlex", default_cache_root / "paddlex")))
        self.enabled = bool(config.get("enabled", False))
        self.backend = str(config.get("backend", "paddleocr"))
        self.lang = str(config.get("lang", "ch"))
        self.use_gpu = bool(config.get("use_gpu", False))
        self.device = str(config.get("device", "gpu" if self.use_gpu else "cpu"))
        self.precision = str(config.get("precision", "fp16" if self.use_gpu else "fp32"))
        self.enable_hpi = bool(config.get("enable_hpi", self.use_gpu))
        self.enable_mkldnn = bool(config.get("enable_mkldnn", not self.use_gpu))
        self.cpu_threads = int(config.get("cpu_threads", 8))
        self.disable_model_source_check = bool(config.get("disable_model_source_check", True))
        self.paddlex_cache_home = str(config.get("cache_home", cache_config.get("paddlex", os.environ.get("PADDLE_PDX_CACHE_HOME", default_cache_home))))
        self.scene_detection_min_boxes = int(config.get("scene_detection_min_boxes", 2))
        self.chat_group_y_gap = int(config.get("chat_group_y_gap", 48))
        self.mobile_chat_max_width = int(config.get("mobile_chat_max_width", 1200))
        self.mobile_portrait_ratio = float(config.get("mobile_portrait_ratio", 1.45))
        self.desktop_min_width = int(config.get("desktop_min_width", 1400))
        self.desktop_overlap_ratio = float(config.get("desktop_overlap_ratio", 0.06))
        self.max_side_limit = int(config.get("max_side_limit", 4000))
        self.desktop_upscale_factor = float(config.get("desktop_upscale_factor", 1.4))
        self.mobile_min_text_length = int(config.get("mobile_min_text_length", 18))
        self.desktop_min_text_length = int(config.get("desktop_min_text_length", 24))
        self.vlm_fallback_text_threshold = int(config.get("vlm_fallback_text_threshold", 12))
        self.resolver = resolver or MediaResolver()
        self._client: Any | None = None

    def warmup(self) -> None:
        if self.enabled:
            self._get_client()

    def extract_text(self, image_ref: str) -> str:
        if not self.enabled:
            return ""

        result = self._run_ocr(image_ref)
        return self._flatten_result(result)

    def analyze_image(self, image_ref: str) -> dict[str, Any]:
        resolved = self.resolver.resolve_to_path(image_ref)
        try:
            width, height = self._get_image_size(resolved.path)
            full_result = self._run_ocr(str(resolved.path))
            full_text = self._flatten_result(full_result)
        finally:
            resolved.cleanup()

        ocr_lines = self._extract_ocr_lines(full_result)
        base_messages = self._extract_chat_messages_from_result(full_result, width)
        scene, scene_reasons = self._detect_scene(full_result, width, full_text, ocr_lines, base_messages)
        structure_confidence = self._score_structure_confidence(base_messages, full_text)
        form_factor = self._detect_form_factor(
            width,
            height,
            messages=base_messages,
            scene=scene,
            structure_confidence=structure_confidence,
        )

        if scene != "chat_screenshot":
            if scene in {"payment_ui", "form_detail", "general_image"} and scene_reasons:
                structure_confidence = min(structure_confidence, 0.18)
            elif scene == "complex_screenshot":
                structure_confidence = min(structure_confidence, 0.1)
            return self._build_output(
                scene=scene,
                form_factor=form_factor,
                ocr_text=full_text,
                chat_messages=[],
                ocr_lines=ocr_lines,
                structure_confidence=structure_confidence,
                vlm_fallback_recommended=(
                    scene in {"complex_screenshot", "mixed_screenshot", "app_popup"}
                    or len(full_text.strip()) < self.vlm_fallback_text_threshold
                ),
                fallback_reasons=scene_reasons,
            )

        if form_factor == "mobile_chat":
            mobile_messages = self._merge_mobile_adjacent_messages(base_messages)
            structure_confidence = self._score_structure_confidence(mobile_messages, full_text)
            fallback_reasons = ["ocr_text_too_short"] if len(full_text.strip()) < self.mobile_min_text_length else []
            return self._build_output(
                scene=scene,
                form_factor=form_factor,
                ocr_text=full_text,
                chat_messages=mobile_messages,
                ocr_lines=ocr_lines,
                structure_confidence=structure_confidence,
                vlm_fallback_recommended=bool(fallback_reasons),
                fallback_reasons=fallback_reasons,
            )

        if form_factor == "desktop_chat":
            return self._analyze_desktop_chat(
                image_ref=image_ref,
                image_width=width,
                form_factor=form_factor,
                full_text=full_text,
                full_messages=base_messages,
                ocr_lines=ocr_lines,
                scene=scene,
            )

        fallback_reasons = ["ocr_text_too_short"] if len(full_text.strip()) < self.vlm_fallback_text_threshold else []
        return self._build_output(
            scene=scene,
            form_factor=form_factor,
            ocr_text=full_text,
            chat_messages=base_messages,
            ocr_lines=ocr_lines,
            structure_confidence=structure_confidence,
            vlm_fallback_recommended=bool(fallback_reasons),
            fallback_reasons=fallback_reasons,
        )

    def _analyze_desktop_chat(
        self,
        image_ref: str,
        image_width: int,
        form_factor: str,
        full_text: str,
        full_messages: list[dict[str, Any]],
        ocr_lines: list[dict[str, Any]],
        scene: str,
    ) -> dict[str, Any]:
        canonical_text = str(full_text or "").strip()
        full_diagnostics = self._collect_structure_diagnostics(full_messages, canonical_text)
        full_confidence = self._score_structure_confidence(full_messages, canonical_text, diagnostics=full_diagnostics)
        prefer_full_messages = self._should_prefer_full_desktop_messages(canonical_text, full_diagnostics, full_confidence)

        crop_messages: list[dict[str, Any]] = []
        crop_text = ""
        if not prefer_full_messages:
            crop_messages, crop_text = self._extract_desktop_side_ocr(image_ref, image_width)

        merged_text = self._merge_texts([canonical_text, crop_text]) if crop_text else canonical_text
        merged_messages = full_messages if prefer_full_messages else self._dedupe_messages([*full_messages, *crop_messages])
        diagnostics = (
            full_diagnostics
            if prefer_full_messages
            else self._collect_structure_diagnostics(merged_messages, merged_text)
        )
        structure_confidence = (
            full_confidence
            if prefer_full_messages
            else self._score_structure_confidence(merged_messages, merged_text, diagnostics=diagnostics)
        )
        fallback_reasons = self._collect_desktop_fallback_reasons(diagnostics)
        force_vlm_fallback = bool(fallback_reasons)
        if force_vlm_fallback:
            structure_confidence = min(structure_confidence, 0.45)

        if len(canonical_text) < self.desktop_min_text_length:
            fallback_reasons.append("ocr_text_too_short")
        if structure_confidence < 0.55:
            fallback_reasons.append("low_structure_confidence")

        primary_text = canonical_text or merged_text
        augmented_text = ""
        if self._should_attach_augmented_desktop_text(canonical_text, merged_text, structure_confidence, fallback_reasons):
            augmented_text = merged_text

        return self._build_output(
            scene=scene,
            form_factor=form_factor,
            ocr_text=primary_text,
            chat_messages=[] if fallback_reasons else merged_messages,
            ocr_lines=ocr_lines,
            structure_confidence=structure_confidence,
            vlm_fallback_recommended=bool(fallback_reasons),
            fallback_reasons=fallback_reasons,
            canonical_ocr_text=canonical_text,
            ocr_text_augmented=augmented_text,
        )

    def _should_prefer_full_desktop_messages(
        self,
        canonical_text: str,
        diagnostics: dict[str, Any],
        structure_confidence: float,
    ) -> bool:
        if len(canonical_text) < self.desktop_min_text_length:
            return False
        if diagnostics["message_count"] < 6:
            return False
        if diagnostics["left_count"] < 2 or diagnostics["right_count"] < 2:
            return False
        if diagnostics["noise_count"] > 0:
            return False
        if diagnostics["duplicate_ratio"] > 0.12:
            return False
        if diagnostics["structured_coverage"] < 0.58:
            return False
        if diagnostics["text_alignment"] < 0.82:
            return False
        return structure_confidence >= 0.72

    def _extract_desktop_side_ocr(self, image_ref: str, image_width: int) -> tuple[list[dict[str, Any]], str]:
        resolved = self.resolver.resolve_to_path(image_ref)
        temp_paths: list[Path] = []
        try:
            image = self._load_image(resolved.path)
            width, height = image.size
            overlap = int(width * self.desktop_overlap_ratio)
            half = width // 2
            crops = [
                {"box": (0, 0, min(width, half + overlap), height), "x_offset": 0},
                {"box": (max(0, half - overlap), 0, width, height), "x_offset": max(0, half - overlap)},
            ]
            collected_messages: list[dict[str, Any]] = []
            texts: list[str] = []
            for spec in crops:
                crop = image.crop(spec["box"])
                processed = self._prepare_crop(crop)
                temp_path = self._save_temp_image(processed)
                temp_paths.append(temp_path)
                result = self._run_ocr(temp_path)
                texts.append(self._flatten_result(result))
                collected_messages.extend(self._extract_chat_messages_from_result(result, image_width, x_offset=spec["x_offset"]))

            return self._dedupe_messages(collected_messages), self._merge_texts(texts)
        finally:
            for path in temp_paths:
                path.unlink(missing_ok=True)
            resolved.cleanup()

    def _run_ocr(self, image_ref: str | Path) -> Any:
        resolved = self.resolver.resolve_to_path(str(image_ref))
        try:
            client = self._get_client()
            if hasattr(client, "predict"):
                return list(client.predict(str(resolved.path)))
            return client.ocr(str(resolved.path))
        finally:
            resolved.cleanup()

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client

        if self.backend != "paddleocr":
            raise ValueError(f"unsupported OCR backend: {self.backend}")

        Path(self.paddlex_cache_home).mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("PADDLE_PDX_CACHE_HOME", self.paddlex_cache_home)
        temp_root = str(Path(self.paddlex_cache_home) / "temp")
        Path(temp_root).mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("TMP", temp_root)
        os.environ.setdefault("TEMP", temp_root)
        os.environ.setdefault("TMPDIR", temp_root)
        if self.disable_model_source_check:
            os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"

        try:
            from paddleocr import PaddleOCR
        except ImportError as exc:
            raise RuntimeError("PaddleOCR is not installed in the current environment.") from exc

        cache_key = self._build_client_cache_key()
        fallback_cache_key = self._build_client_cache_key(enable_hpi=False)
        with self.__class__._shared_clients_lock:
            shared_client = self.__class__._shared_clients.get(cache_key)
            if shared_client is None and self.enable_hpi:
                shared_client = self.__class__._shared_clients.get(fallback_cache_key)
            if shared_client is None:
                try:
                    shared_client = self._create_paddle_ocr_client(PaddleOCR, enable_hpi=self.enable_hpi)
                    self.__class__._shared_clients[cache_key] = shared_client
                except Exception as exc:
                    if not self.enable_hpi or not self._is_hpi_dependency_error(exc):
                        raise
                    warnings.warn(
                        "PaddleOCR high-performance inference plugin is unavailable; falling back to enable_hpi=False.",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                    shared_client = self.__class__._shared_clients.get(fallback_cache_key)
                    if shared_client is None:
                        shared_client = self._create_paddle_ocr_client(PaddleOCR, enable_hpi=False)
                        self.__class__._shared_clients[fallback_cache_key] = shared_client

        self._client = shared_client
        return self._client

    def _build_client_cache_key(self, *, enable_hpi: bool | None = None) -> tuple[str, ...]:
        return (
            self.backend,
            self.lang,
            self.device,
            self.precision,
            str(self.enable_hpi if enable_hpi is None else enable_hpi),
            str(self.enable_mkldnn),
            str(self.cpu_threads),
            str(self.disable_model_source_check),
            self.paddlex_cache_home,
        )

    def _create_paddle_ocr_client(self, paddle_ocr_cls: Any, *, enable_hpi: bool) -> Any:
        return paddle_ocr_cls(
            lang=self.lang,
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
            device=self.device,
            precision=self.precision,
            enable_hpi=enable_hpi,
            enable_mkldnn=self.enable_mkldnn,
            cpu_threads=self.cpu_threads,
        )

    @staticmethod
    def _is_hpi_dependency_error(exc: Exception) -> bool:
        messages = [str(exc)]
        cause = exc.__cause__
        while cause is not None:
            messages.append(str(cause))
            cause = cause.__cause__
        combined = " ".join(part.lower() for part in messages if part)
        return "high-performance inference plugin" in combined or "dependency error occurred during pipeline creation" in combined

    def _detect_scene(
        self,
        result: Any,
        image_width: int,
        ocr_text: str,
        ocr_lines: list[dict[str, Any]],
        messages: list[dict[str, Any]],
    ) -> tuple[str, list[str]]:
        text = self._normalize_text(ocr_text)
        text_length = len(text)
        line_count = len(ocr_lines)
        center_spread_ratio = self._compute_line_center_spread(ocr_lines, image_width)
        single_column_layout = line_count >= 3 and center_spread_ratio <= 0.18
        features = self._collect_scene_features(text, ocr_lines, image_width)
        diagnostics = self._collect_structure_diagnostics(messages, text)
        structure_confidence = self._score_structure_confidence(messages, text, diagnostics=diagnostics)
        strong_chat_structure = self._has_strong_chat_structure(diagnostics, structure_confidence)
        textual_chat_context = features["chat_context_keyword_count"] >= 2
        geometric_chat = self._looks_like_chat_scene(result)
        looks_like_chat = (
            strong_chat_structure
            or textual_chat_context
            or (geometric_chat and features["label_value_pair_count"] <= 1)
        ) and not self._looks_like_document_scene(
            ocr_lines,
            messages,
            image_width,
        )
        chat_overlay_detected = looks_like_chat and not strong_chat_structure and (
            features["label_value_pair_count"] >= 2
            or (single_column_layout and features["ui_keyword_count"] >= 2)
            or (features["payment_score"] >= 3 and features["chat_context_keyword_count"] >= 2)
            or (len(features["payment_keywords"]) >= 1 and features["chat_context_keyword_count"] >= 2 and text_length >= 60)
            or (
                diagnostics["message_count"] >= 6
                and diagnostics["noise_ratio"] >= 0.35
                and diagnostics["dominant_side_ratio"] >= 0.78
            )
        )

        if features["form_score"] >= 3:
            return "form_detail", self._build_form_detail_reasons(features)
        if len(text.strip()) <= self.vlm_fallback_text_threshold:
            return "complex_screenshot", ["ocr_text_too_short"]
        if (
            looks_like_chat
            and strong_chat_structure
            and features["payment_score"] >= 4
            and features["chat_context_keyword_count"] >= 2
            and diagnostics["dominant_side_ratio"] >= 0.75
        ):
            return "mixed_screenshot", ["chat_overlay_detected", "mixed_ui_keywords"]
        if looks_like_chat and not chat_overlay_detected:
            return "chat_screenshot", []
        if chat_overlay_detected and (features["ui_keyword_count"] >= 1 or features["chat_context_keyword_count"] >= 2):
            return "mixed_screenshot", ["chat_overlay_detected", "mixed_ui_keywords"]
        if self._looks_like_payment_ui_scene(features, text_length):
            return "payment_ui", self._build_payment_reasons(features)
        if single_column_layout and text_length >= self.desktop_min_text_length:
            return "general_image", ["single_column_text"]
        return "general_image", []

    def _detect_form_factor(
        self,
        width: int,
        height: int,
        *,
        messages: list[dict[str, Any]] | None = None,
        scene: str = "general_image",
        structure_confidence: float = 0.0,
    ) -> str:
        messages = messages or []
        if scene == "chat_screenshot":
            layout = self._infer_chat_layout(width, height, messages, structure_confidence)
            if layout is not None:
                return layout
        if width <= self.mobile_chat_max_width and height / max(width, 1) >= self.mobile_portrait_ratio:
            return "mobile_chat"
        if width >= self.desktop_min_width:
            return "desktop_chat"
        return "general_image"

    def _infer_chat_layout(
        self,
        width: int,
        height: int,
        messages: list[dict[str, Any]],
        structure_confidence: float,
    ) -> str | None:
        if self._has_wide_split_chat_layout(width, height, messages, structure_confidence):
            return "desktop_chat"
        if width <= self.mobile_chat_max_width and height / max(width, 1) >= self.mobile_portrait_ratio:
            return "mobile_chat"
        if self._looks_like_compact_desktop_chat(width, height, messages, structure_confidence):
            return "desktop_chat"
        return None

    @staticmethod
    def _looks_like_compact_desktop_chat(
        width: int,
        height: int,
        messages: list[dict[str, Any]],
        structure_confidence: float,
    ) -> bool:
        if width < 700:
            return False
        if width < height * 0.9:
            return False
        if structure_confidence < 0.72:
            return False
        if len(messages) < 5:
            return False

        left_count = sum(1 for item in messages if item.get("speaker_side") == "left")
        right_count = sum(1 for item in messages if item.get("speaker_side") == "right")
        return left_count >= 2 and right_count >= 2

    @staticmethod
    def _has_wide_split_chat_layout(
        width: int,
        height: int,
        messages: list[dict[str, Any]],
        structure_confidence: float,
    ) -> bool:
        if width <= 0 or len(messages) < 4 or structure_confidence < 0.6:
            return False
        if height / max(width, 1) >= 1.25:
            return False

        left_messages = [item for item in messages if item.get("speaker_side") == "left"]
        right_messages = [item for item in messages if item.get("speaker_side") == "right"]
        if len(left_messages) < 2 or len(right_messages) < 2:
            return False

        left_max_right = max(int(item.get("bbox", [0, 0, 0, 0])[2]) for item in left_messages)
        right_min_left = min(int(item.get("bbox", [0, 0, 0, 0])[0]) for item in right_messages)
        gutter_ratio = max(0, right_min_left - left_max_right) / width

        left_centers = [((item.get("bbox", [0, 0, 0, 0])[0] + item.get("bbox", [0, 0, 0, 0])[2]) / 2) for item in left_messages]
        right_centers = [((item.get("bbox", [0, 0, 0, 0])[0] + item.get("bbox", [0, 0, 0, 0])[2]) / 2) for item in right_messages]
        center_gap_ratio = max(0.0, median(right_centers) - median(left_centers)) / width

        return gutter_ratio >= 0.08 or center_gap_ratio >= 0.32

    def _extract_chat_messages_from_result(self, result: Any, image_width: int, x_offset: int = 0) -> list[dict[str, Any]]:
        pages = [result] if isinstance(result, dict) else list(result or [])
        entries: list[dict[str, Any]] = []

        for page in pages:
            if not isinstance(page, dict):
                continue

            rec_texts = page.get("rec_texts") or []
            rec_boxes = page.get("rec_boxes")
            if rec_boxes is None:
                continue

            for index, text in enumerate(rec_texts):
                content = str(text).strip()
                if not content or index >= len(rec_boxes):
                    continue
                box = rec_boxes[index]
                left = int(box[0]) + x_offset
                top = int(box[1])
                right = int(box[2]) + x_offset
                bottom = int(box[3])
                center_x = (left + right) / 2
                center_y = (top + bottom) / 2
                entries.append(
                    {
                        "text": content,
                        "bbox": [left, top, right, bottom],
                        "center_x": center_x,
                        "center_y": center_y,
                        "speaker_side": "left" if center_x < image_width / 2 else "right",
                    }
                )

        if not entries:
            return []

        entries.sort(key=lambda item: (item["center_y"], item["center_x"]))
        groups: list[list[dict[str, Any]]] = []
        current: list[dict[str, Any]] = []

        for entry in entries:
            if not current:
                current = [entry]
                continue

            previous = current[-1]
            same_side = entry["speaker_side"] == previous["speaker_side"]
            close_in_y = abs(entry["center_y"] - previous["center_y"]) <= self.chat_group_y_gap
            if same_side and close_in_y:
                current.append(entry)
            else:
                groups.append(current)
                current = [entry]

        if current:
            groups.append(current)

        messages: list[dict[str, Any]] = []
        for order, group in enumerate(groups, start=1):
            group.sort(key=lambda item: item["center_x"])
            texts = [item["text"] for item in group]
            if not texts:
                continue
            left = min(item["bbox"][0] for item in group)
            top = min(item["bbox"][1] for item in group)
            right = max(item["bbox"][2] for item in group)
            bottom = max(item["bbox"][3] for item in group)
            messages.append(
                {
                    "order": order,
                    "speaker_side": group[0]["speaker_side"],
                    "text": " ".join(texts).strip(),
                    "bbox": [left, top, right, bottom],
                    "source": "chat_ocr_full_image",
                }
            )
        return self._dedupe_messages(messages)

    def _extract_ocr_lines(self, result: Any, x_offset: int = 0) -> list[dict[str, Any]]:
        pages = [result] if isinstance(result, dict) else list(result or [])
        lines: list[dict[str, Any]] = []

        for page in pages:
            if not isinstance(page, dict):
                continue

            rec_texts = page.get("rec_texts") or []
            rec_boxes = page.get("rec_boxes")
            if rec_boxes is None:
                continue

            for index, text in enumerate(rec_texts):
                content = str(text).strip()
                if not content or index >= len(rec_boxes):
                    continue
                box = rec_boxes[index]
                lines.append(
                    {
                        "order": len(lines) + 1,
                        "text": content,
                        "bbox": [
                            int(box[0]) + x_offset,
                            int(box[1]),
                            int(box[2]) + x_offset,
                            int(box[3]),
                        ],
                        "source": "full_image_ocr",
                    }
                )

        lines.sort(key=lambda item: (item["bbox"][1], item["bbox"][0]))
        for index, line in enumerate(lines, start=1):
            line["order"] = index
        return lines

    def _build_output(
        self,
        scene: str,
        form_factor: str,
        ocr_text: str,
        chat_messages: list[dict[str, Any]],
        ocr_lines: list[dict[str, Any]],
        structure_confidence: float,
        vlm_fallback_recommended: bool,
        fallback_reasons: list[str],
        canonical_ocr_text: str | None = None,
        ocr_text_augmented: str = "",
    ) -> dict[str, Any]:
        base_text = str(ocr_text or "").strip()
        canonical_text = str(canonical_ocr_text if canonical_ocr_text is not None else base_text).strip()
        normalized_text = self._normalize_text(canonical_text)
        augmented_text = str(ocr_text_augmented or "").strip()
        augmented_normalized = self._normalize_text(augmented_text) if augmented_text else ""
        normalized_messages = self._normalize_chat_messages(chat_messages)
        normalized_lines = self._normalize_ocr_lines(ocr_lines)
        entities = self._extract_entities(normalized_text, normalized_messages, normalized_lines)
        deduped_reasons = list(dict.fromkeys(reason for reason in fallback_reasons if reason))
        return {
            "scene": scene,
            "image_form_factor": form_factor,
            "ocr_text": base_text,
            "ocr_text_canonical": canonical_text,
            "ocr_text_normalized": normalized_text,
            "ocr_text_augmented": augmented_text,
            "ocr_text_augmented_normalized": augmented_normalized,
            "ocr_lines": ocr_lines,
            "ocr_lines_normalized": normalized_lines,
            "chat_ocr_messages": chat_messages,
            "chat_ocr_messages_normalized": normalized_messages,
            "entities": entities,
            "structure_confidence": round(structure_confidence, 3),
            "vlm_fallback_recommended": bool(vlm_fallback_recommended),
            "fallback_reasons": deduped_reasons,
        }

    def _should_attach_augmented_desktop_text(
        self,
        canonical_text: str,
        merged_text: str,
        structure_confidence: float,
        fallback_reasons: list[str],
    ) -> bool:
        if not canonical_text:
            return False
        if not merged_text or merged_text == canonical_text:
            return False
        if len(canonical_text) < self.desktop_min_text_length:
            return True
        if structure_confidence < 0.55:
            return True
        return any(reason in {"low_structured_coverage", "ocr_text_conflict"} for reason in fallback_reasons)

    def _collect_scene_features(
        self,
        normalized_text: str,
        ocr_lines: list[dict[str, Any]],
        image_width: int,
    ) -> dict[str, Any]:
        line_count = len(ocr_lines)
        center_spread_ratio = self._compute_line_center_spread(ocr_lines, image_width)
        single_column_layout = line_count >= 3 and center_spread_ratio <= 0.18
        payment_keywords = [keyword for keyword in PAYMENT_KEYWORDS if keyword in normalized_text]
        form_keywords = [keyword for keyword in FORM_DETAIL_KEYWORDS if keyword in normalized_text]
        notice_keywords = [keyword for keyword in SYSTEM_NOTICE_KEYWORDS if keyword in normalized_text]
        popup_keywords = [keyword for keyword in POPUP_KEYWORDS if keyword in normalized_text]
        chat_context_keywords = [keyword for keyword in CHAT_CONTEXT_KEYWORDS if keyword in normalized_text]
        label_value_pair_count = self._count_label_value_pairs(ocr_lines, image_width)
        long_numeric_count = sum(1 for line in ocr_lines if self._contains_long_numeric_token(str(line.get("text", ""))))
        amount_like_count = sum(1 for line in ocr_lines if self._looks_like_amount_line(str(line.get("text", ""))))
        payment_score = 0
        payment_score += min(3, len(payment_keywords))
        if label_value_pair_count >= 2:
            payment_score += 1
        if long_numeric_count >= 1:
            payment_score += 1
        if amount_like_count >= 1:
            payment_score += 1
        if any(keyword in normalized_text for keyword in ("支付成功", "财付通", "支付宝", "账单")):
            payment_score += 1

        form_score = 0
        if form_keywords:
            form_score += 2
        if label_value_pair_count >= 3:
            form_score += 2
        if long_numeric_count >= 1:
            form_score += 1
        if amount_like_count >= 1:
            form_score += 1

        return {
            "payment_keywords": payment_keywords,
            "form_keywords": form_keywords,
            "notice_keywords": notice_keywords,
            "popup_keywords": popup_keywords,
            "chat_context_keywords": chat_context_keywords,
            "chat_context_keyword_count": len(chat_context_keywords),
            "ui_keyword_count": len(payment_keywords) + len(form_keywords) + len(notice_keywords) + len(popup_keywords),
            "single_column_layout": single_column_layout,
            "label_value_pair_count": label_value_pair_count,
            "long_numeric_count": long_numeric_count,
            "amount_like_count": amount_like_count,
            "payment_score": payment_score,
            "form_score": form_score,
        }

    def _build_payment_reasons(self, features: dict[str, Any]) -> list[str]:
        reasons = ["non_chat_layout", "payment_keywords"]
        if features["single_column_layout"]:
            reasons.append("single_column_text")
        if features["label_value_pair_count"] >= 2:
            reasons.append("label_value_pairs")
        if features["long_numeric_count"] >= 1:
            reasons.append("order_id_like_values")
        if features["amount_like_count"] >= 1:
            reasons.append("amount_detected")
        return reasons

    def _build_form_detail_reasons(self, features: dict[str, Any]) -> list[str]:
        reasons = ["non_chat_layout", "form_detail_keywords"]
        if features["single_column_layout"]:
            reasons.append("single_column_text")
        if features["label_value_pair_count"] >= 3:
            reasons.append("label_value_pairs")
        if features["long_numeric_count"] >= 1:
            reasons.append("long_numeric_fields")
        if features["amount_like_count"] >= 1:
            reasons.append("amount_detected")
        return reasons

    @staticmethod
    def _looks_like_payment_ui_scene(features: dict[str, Any], text_length: int) -> bool:
        if features["payment_score"] < 3:
            return False
        if features["chat_context_keyword_count"] >= 2:
            if text_length > 120:
                return False
            if features["label_value_pair_count"] < 2 and features["amount_like_count"] == 0 and features["long_numeric_count"] == 0:
                return False
        if text_length > 180 and features["amount_like_count"] == 0 and features["long_numeric_count"] == 0:
            return False
        if features["label_value_pair_count"] >= 1:
            return text_length <= 120 or features["amount_like_count"] >= 1 or features["long_numeric_count"] >= 1
        if features["long_numeric_count"] >= 1:
            return True
        if features["amount_like_count"] >= 1:
            return True
        return bool(features["single_column_layout"] and len(features["payment_keywords"]) >= 2 and text_length <= 80)

    def _count_label_value_pairs(self, ocr_lines: list[dict[str, Any]], image_width: int) -> int:
        if image_width <= 0 or len(ocr_lines) < 2:
            return 0
        count = 0
        sorted_lines = sorted(ocr_lines, key=lambda item: (item["bbox"][1], item["bbox"][0]))
        for current, nxt in zip(sorted_lines, sorted_lines[1:]):
            current_box = current.get("bbox") or [0, 0, 0, 0]
            next_box = nxt.get("bbox") or [0, 0, 0, 0]
            same_row = abs(int(current_box[1]) - int(next_box[1])) <= self.chat_group_y_gap
            if not same_row:
                continue
            left, right = (current, nxt) if current_box[0] <= next_box[0] else (nxt, current)
            left_box = left.get("bbox") or [0, 0, 0, 0]
            right_box = right.get("bbox") or [0, 0, 0, 0]
            left_text = self._normalize_text(str(left.get("text", "")))
            right_text = self._normalize_text(str(right.get("text", "")))
            if len(left_text) > 10 or len(right_text) < 2:
                continue
            if int(left_box[0]) > image_width * 0.45 or int(right_box[0]) < image_width * 0.28:
                continue
            if int(right_box[0]) <= int(left_box[2]):
                continue
            value_like = (
                self._contains_long_numeric_token(right_text)
                or len(right_text) >= 2
                or re.search(r"\d{2,}[:/-]\d{1,2}", right_text) is not None
            )
            if not value_like:
                continue
            count += 1
        return count

    @staticmethod
    def _contains_long_numeric_token(text: str) -> bool:
        normalized = unicodedata.normalize("NFKC", str(text or ""))
        return re.search(r"(?<!\d)\d{8,}(?!\d)", normalized) is not None

    @staticmethod
    def _looks_like_amount_line(text: str) -> bool:
        normalized = unicodedata.normalize("NFKC", str(text or ""))
        if re.search(r"¥\s*-?\d+(?:\.\d{1,2})?", normalized):
            return True
        if re.search(r"-?\d+(?:\.\d{1,2})?\s*(?:元|块|万元|万)", normalized):
            return True
        return re.search(r"^-?\d+\.\d{2}$", normalized.strip()) is not None

    def _merge_mobile_adjacent_messages(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if len(messages) < 2:
            return messages

        merged: list[dict[str, Any]] = []
        for message in sorted(messages, key=lambda item: (item["bbox"][1], item["bbox"][0])):
            current = dict(message)
            if merged and self._should_merge_mobile_messages(merged[-1], current):
                merged[-1] = self._merge_message_pair(merged[-1], current)
                continue
            merged.append(current)
        return self._dedupe_messages(merged)

    def _should_merge_mobile_messages(self, previous: dict[str, Any], current: dict[str, Any]) -> bool:
        if previous.get("speaker_side") != current.get("speaker_side"):
            return False

        prev_box = previous.get("bbox") or [0, 0, 0, 0]
        curr_box = current.get("bbox") or [0, 0, 0, 0]
        vertical_gap = int(curr_box[1]) - int(prev_box[3])
        if vertical_gap > max(16, self.chat_group_y_gap // 2):
            return False

        prev_width = max(1, int(prev_box[2]) - int(prev_box[0]))
        curr_width = max(1, int(curr_box[2]) - int(curr_box[0]))
        overlap = max(0, min(int(prev_box[2]), int(curr_box[2])) - max(int(prev_box[0]), int(curr_box[0])))
        overlap_ratio = overlap / max(1, min(prev_width, curr_width))
        edge_tolerance = max(24, int(min(prev_width, curr_width) * 0.35))
        aligned = (
            overlap_ratio >= 0.45
            or abs(int(prev_box[0]) - int(curr_box[0])) <= edge_tolerance
            or abs(int(prev_box[2]) - int(curr_box[2])) <= edge_tolerance
        )
        if not aligned:
            return False

        prev_len = len(self._normalize_text_for_compare(previous.get("text", "")))
        curr_len = len(self._normalize_text_for_compare(current.get("text", "")))
        combined_len = prev_len + curr_len
        return combined_len <= 40 or min(prev_len, curr_len) <= 10

    @staticmethod
    def _merge_message_pair(previous: dict[str, Any], current: dict[str, Any]) -> dict[str, Any]:
        prev_box = previous.get("bbox") or [0, 0, 0, 0]
        curr_box = current.get("bbox") or [0, 0, 0, 0]
        merged_text = " ".join(part.strip() for part in [str(previous.get("text", "")), str(current.get("text", ""))] if part.strip())
        return {
            **previous,
            "text": merged_text,
            "bbox": [
                min(int(prev_box[0]), int(curr_box[0])),
                min(int(prev_box[1]), int(curr_box[1])),
                max(int(prev_box[2]), int(curr_box[2])),
                max(int(prev_box[3]), int(curr_box[3])),
            ],
            "source": previous.get("source") or current.get("source") or "chat_ocr_full_image",
        }

    @staticmethod
    def _dedupe_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        deduped: list[dict[str, Any]] = []
        seen_texts: set[tuple[str, str]] = set()
        for message in sorted(messages, key=lambda item: (item["bbox"][1], item["bbox"][0])):
            key = (message["speaker_side"], " ".join(str(message["text"]).split()))
            if key in seen_texts:
                continue
            seen_texts.add(key)
            deduped.append({**message, "text": key[1]})

        for index, message in enumerate(deduped, start=1):
            message["order"] = index
        return deduped

    @staticmethod
    def _merge_texts(texts: list[str]) -> str:
        merged: list[str] = []
        seen: set[str] = set()
        for text in texts:
            for line in str(text or "").splitlines():
                normalized = line.strip()
                if not normalized or normalized in seen:
                    continue
                seen.add(normalized)
                merged.append(normalized)
        return "\n".join(merged)

    @staticmethod
    def _normalize_text(text: Any) -> str:
        value = unicodedata.normalize("NFKC", str(text or ""))
        value = value.replace("\u3000", " ").replace("\xa0", " ")
        value = re.sub(r"[\u200b-\u200f\u2060\ufeff]", "", value)
        translation = str.maketrans(
            {
                "\uFF0C": ",",
                "\u3002": ".",
                "\uFF1B": ";",
                "\uFF1A": ":",
                "\uFF01": "!",
                "\uFF1F": "?",
                "\uFF08": "(",
                "\uFF09": ")",
                "\u3010": "[",
                "\u3011": "]",
                "\u201C": '"',
                "\u201D": '"',
                "\u2018": "'",
                "\u2019": "'",
                "\uFFE5": "\u00A5",
            }
        )
        value = value.translate(translation)
        value = re.sub(r"[ \t]+", " ", value)
        value = re.sub(r"\s*\n\s*", "\n", value)
        value = re.sub(r"([,.;:!?])\1{1,}", r"\1", value)
        value = re.sub(r"\n{3,}", "\n\n", value)
        return value.strip()

    def _normalize_chat_messages(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        normalized: list[dict[str, Any]] = []
        for message in messages:
            text = self._normalize_text(message.get("text", ""))
            if not text:
                continue
            normalized.append({**message, "text": text})
        return self._dedupe_messages(normalized)

    def _normalize_ocr_lines(self, lines: list[dict[str, Any]]) -> list[dict[str, Any]]:
        normalized: list[dict[str, Any]] = []
        for line in lines:
            text = self._normalize_text(line.get("text", ""))
            if not text:
                continue
            normalized.append({**line, "text": text})
        return normalized

    def _extract_entities(
        self,
        normalized_text: str,
        normalized_messages: list[dict[str, Any]],
        normalized_lines: list[dict[str, Any]],
    ) -> dict[str, list[str]]:
        entity_text = "\n".join(
            part
            for part in [
                normalized_text,
                *[str(message.get("text", "")) for message in normalized_messages],
                *[str(line.get("text", "")) for line in normalized_lines],
            ]
            if part
        )
        entities = {
            "money": self._find_matches(
                r"(?:¥\s*-?\d+(?:\.\d{1,2})?)|(?:-?\d+(?:\.\d{1,2})?\s*(?:元|块|万|万元))|(?<![:\d])-?\d+\.\d{2}(?!\d)",
                entity_text,
            ),
            "links": self._find_matches(r"(?:https?://|www\.)\S+|[A-Za-z0-9-]+\.(?:com|cn|net|cc|top|xyz)\S*", entity_text),
            "contacts": self._find_matches(
                r"(?<!\d)1\d{10}(?!\d)|\b[Qq]{2}[:：]?\s*\d{5,12}\b|微信[:：]?\s*[A-Za-z][A-Za-z0-9_-]{5,}",
                entity_text,
            ),
            "order_ids": self._find_matches(r"(?<!\d)\d{16,}(?!\d)", entity_text),
            "platforms": [keyword for keyword in PLATFORM_KEYWORDS if keyword in entity_text],
            "risk_keywords": [keyword for keyword in RISK_KEYWORDS if keyword in entity_text],
        }
        return {key: value for key, value in entities.items() if value}

    @staticmethod
    def _find_matches(pattern: str, text: str) -> list[str]:
        found = [match.group(0).strip() for match in re.finditer(pattern, text)]
        return list(dict.fromkeys(item for item in found if item))

    def _score_structure_confidence(
        self,
        messages: list[dict[str, Any]],
        ocr_text: str,
        diagnostics: dict[str, Any] | None = None,
    ) -> float:
        if not messages:
            return 0.0

        diagnostics = diagnostics or self._collect_structure_diagnostics(messages, ocr_text)
        message_count = diagnostics["message_count"]
        count_score = min(0.28, message_count / 8 * 0.28)
        side_score = 0.18 if diagnostics["left_count"] and diagnostics["right_count"] else 0.05
        coverage_score = min(0.22, diagnostics["structured_coverage"] / 0.8 * 0.22)
        alignment_score = diagnostics["text_alignment"] * 0.17
        confidence = 0.05 + count_score + side_score + coverage_score + alignment_score
        confidence -= max(0.0, (diagnostics["dominant_side_ratio"] - 0.68) / 0.32) * 0.35
        confidence -= diagnostics["noise_ratio"] * 0.35
        confidence -= diagnostics["duplicate_ratio"] * 0.2
        confidence -= max(0.0, (0.55 - diagnostics["structured_coverage"]) / 0.55) * 0.25
        return max(0.0, min(1.0, confidence))

    def _collect_structure_diagnostics(self, messages: list[dict[str, Any]], ocr_text: str) -> dict[str, Any]:
        normalized_messages = [self._normalize_text_for_compare(item.get("text", "")) for item in messages]
        meaningful_messages = [text for text in normalized_messages if text]
        message_count = len(messages)
        unique_texts = set(meaningful_messages)
        duplicate_ratio = 1 - len(unique_texts) / max(1, len(meaningful_messages))
        noise_count = sum(1 for item in messages if self._is_noise_message(item.get("text", "")))
        left_count = sum(1 for item in messages if item.get("speaker_side") == "left")
        right_count = sum(1 for item in messages if item.get("speaker_side") == "right")
        dominant_side_ratio = max(left_count, right_count) / max(1, message_count)

        normalized_ocr = self._normalize_text_for_compare(ocr_text)
        structured_chars = len("".join(meaningful_messages))
        ocr_chars = len(normalized_ocr)
        structured_coverage = min(1.0, structured_chars / max(1, ocr_chars))
        aligned_messages = sum(1 for text in meaningful_messages if text and text in normalized_ocr)
        text_alignment = aligned_messages / max(1, len(meaningful_messages))

        return {
            "message_count": message_count,
            "noise_count": noise_count,
            "noise_ratio": noise_count / max(1, message_count),
            "duplicate_ratio": duplicate_ratio,
            "left_count": left_count,
            "right_count": right_count,
            "dominant_side_ratio": dominant_side_ratio,
            "structured_coverage": structured_coverage,
            "text_alignment": text_alignment,
            "ocr_chars": ocr_chars,
        }

    def _collect_desktop_fallback_reasons(self, diagnostics: dict[str, Any]) -> list[str]:
        reasons: list[str] = []
        if diagnostics["message_count"] == 0:
            reasons.append("no_structured_messages")
        if diagnostics["noise_count"] > 0:
            reasons.append("noise_detected")
        if diagnostics["message_count"] >= 4 and diagnostics["dominant_side_ratio"] >= 0.85:
            reasons.append("side_imbalance")
        if diagnostics["message_count"] >= 4 and diagnostics["left_count"] <= 1:
            reasons.append("left_messages_too_few")
        if diagnostics["ocr_chars"] >= self.desktop_min_text_length and diagnostics["structured_coverage"] < 0.45:
            reasons.append("low_structured_coverage")
        if diagnostics["message_count"] >= 3 and diagnostics["text_alignment"] < 0.6:
            reasons.append("ocr_text_conflict")
        return reasons

    def _should_force_desktop_vlm_fallback(self, diagnostics: dict[str, Any]) -> bool:
        return bool(self._collect_desktop_fallback_reasons(diagnostics))

    @staticmethod
    def _has_strong_chat_structure(diagnostics: dict[str, Any], structure_confidence: float) -> bool:
        return (
            diagnostics["message_count"] >= 4
            and diagnostics["structured_coverage"] >= 0.55
            and diagnostics["text_alignment"] >= 0.75
            and structure_confidence >= 0.65
        )

    def _looks_like_document_scene(
        self,
        ocr_lines: list[dict[str, Any]],
        messages: list[dict[str, Any]],
        image_width: int,
    ) -> bool:
        if image_width <= 0 or len(ocr_lines) < 5 or len(messages) < 4:
            return False

        diagnostics = self._collect_structure_diagnostics(messages, "\n".join(str(line.get("text", "")) for line in ocr_lines))
        if diagnostics["left_count"] < max(4, diagnostics["message_count"] - 1):
            return False
        if diagnostics["dominant_side_ratio"] < 0.85:
            return False

        left_edges = [int(line["bbox"][0]) for line in ocr_lines if line.get("bbox")]
        if len(left_edges) < 5:
            return False
        anchor_left = min(left_edges)
        left_aligned_ratio = sum(1 for left in left_edges if left - anchor_left <= image_width * 0.06) / max(1, len(left_edges))
        document_marker_count = sum(1 for line in ocr_lines if self._is_document_style_line(line.get("text", "")))
        return left_aligned_ratio >= 0.75 and document_marker_count >= 2

    @staticmethod
    def _compute_line_center_spread(ocr_lines: list[dict[str, Any]], image_width: int) -> float:
        if image_width <= 0 or len(ocr_lines) < 2:
            return 0.0
        centers = [((line["bbox"][0] + line["bbox"][2]) / 2) for line in ocr_lines if line.get("bbox")]
        if len(centers) < 2:
            return 0.0
        return (max(centers) - min(centers)) / max(1, image_width)

    @staticmethod
    def _normalize_text_for_compare(text: Any) -> str:
        return "".join(ch.lower() for ch in str(text) if ch.isalnum())

    @classmethod
    def _is_noise_message(cls, text: Any) -> bool:
        stripped = str(text or "").strip()
        if not stripped:
            return True
        if stripped in {"-", "\u2014", "_", "|", "/", "\\", "~", "\u00B7", ".", ",", ":", ";"}:
            return True
        normalized = cls._normalize_text_for_compare(stripped)
        if not normalized and re.fullmatch(r"[\W_]+", stripped):
            return True
        return False

    @staticmethod
    def _is_document_style_line(text: Any) -> bool:
        stripped = str(text or "").strip()
        if not stripped:
            return False
        if stripped.startswith(("#", "- ", "* ", "> ")):
            return True
        return re.match(r"^\d+(?:\.\d+)*[.)、]\s*\S", stripped) is not None

    def _looks_like_chat_scene(self, result: Any) -> bool:
        pages = [result] if isinstance(result, dict) else list(result or [])
        for page in pages:
            if not isinstance(page, dict):
                continue
            rec_boxes = page.get("rec_boxes")
            if rec_boxes is None or len(rec_boxes) < self.scene_detection_min_boxes:
                continue

            x_centers = [float((box[0] + box[2]) / 2) for box in rec_boxes]
            image_width = max(float(box[2]) for box in rec_boxes) if len(rec_boxes) else 0.0
            min_center = min(x_centers, default=0.0)
            max_center = max(x_centers, default=0.0)
            spread = max_center - min_center
            if image_width and spread >= image_width * 0.35:
                return True
        return False

    @staticmethod
    def _flatten_result(result: Any) -> str:
        texts: list[str] = []
        if isinstance(result, dict):
            result = [result]

        for page in result or []:
            if isinstance(page, dict):
                rec_texts = page.get("rec_texts", [])
                if isinstance(rec_texts, list):
                    for item in rec_texts:
                        text = str(item).strip()
                        if text:
                            texts.append(text)
                continue

            if not isinstance(page, list):
                continue
            for line in page:
                if not isinstance(line, list) or len(line) < 2:
                    continue
                candidate = line[1]
                if isinstance(candidate, (list, tuple)) and candidate:
                    text = str(candidate[0]).strip()
                    if text:
                        texts.append(text)
        return " ".join(texts).strip()

    def _prepare_crop(self, image: Any) -> Any:
        width, height = image.size
        target_width = width
        target_height = height

        if self.desktop_upscale_factor > 1:
            target_width = max(1, int(width * self.desktop_upscale_factor))
            target_height = max(1, int(height * self.desktop_upscale_factor))

        longest_side = max(target_width, target_height)
        if self.max_side_limit > 0 and longest_side > self.max_side_limit:
            scale = self.max_side_limit / longest_side
            target_width = max(1, int(target_width * scale))
            target_height = max(1, int(target_height * scale))

        if target_width == width and target_height == height:
            return image

        return image.resize((target_width, target_height), self._get_resampling_filter())

    @staticmethod
    def _save_temp_image(image: Any) -> Path:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as handle:
            temp_path = Path(handle.name)
        image.save(temp_path)
        return temp_path

    @staticmethod
    def _load_image(path: Path) -> Any:
        try:
            from PIL import Image
        except ImportError as exc:
            raise RuntimeError("Pillow is required for OCR image analysis.") from exc
        return Image.open(path)

    @staticmethod
    def _get_resampling_filter() -> Any:
        try:
            from PIL import Image
        except ImportError as exc:
            raise RuntimeError("Pillow is required for OCR image analysis.") from exc
        return Image.Resampling.LANCZOS

    @staticmethod
    def _get_image_size(path: Path) -> tuple[int, int]:
        try:
            from PIL import Image
        except ImportError as exc:
            raise RuntimeError("Pillow is required for OCR image analysis.") from exc
        with Image.open(path) as image:
            return image.size
