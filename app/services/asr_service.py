from __future__ import annotations

import os
from pathlib import Path
from threading import Lock
from typing import Any, ClassVar

from app.services.config_loader import ConfigLoader, DEFAULT_TEMPLATE_PATH
from app.services.media_resolver import MediaResolver


class ASRService:
    """FunASR-backed ASR service with lazy initialization."""

    _shared_clients: ClassVar[dict[tuple[str, ...], Any]] = {}
    _shared_clients_lock: ClassVar[Lock] = Lock()

    def __init__(self, config_path: str | Path = DEFAULT_TEMPLATE_PATH, resolver: MediaResolver | None = None) -> None:
        loader = ConfigLoader(config_path)
        config = loader.section("ingest_service", {}).get("asr", {})
        cache_config = loader.section("cache", {})
        self.enabled = bool(config.get("enabled", False))
        self.backend = str(config.get("backend", "funasr"))
        self.model_name = str(config.get("model", "paraformer-zh"))
        self.vad_model = str(config.get("vad_model", "fsmn-vad"))
        self.punc_model = str(config.get("punc_model", "ct-punc-c"))
        self.hub = str(config.get("hub", "ms"))
        self.device = str(config.get("device", "cpu"))
        self.ncpu = int(config.get("ncpu", 4))
        self.disable_update = bool(config.get("disable_update", True))
        self.batch_size_s = int(config.get("batch_size_s", 300))
        self.cache_root = str(cache_config.get("root", ""))
        self.huggingface_cache = str(cache_config.get("huggingface", ""))
        self.modelscope_cache = str(cache_config.get("modelscope", ""))
        self.resolver = resolver or MediaResolver()
        self._client: Any | None = None

    def warmup(self) -> None:
        if self.enabled:
            self._get_client()

    def transcribe(self, audio_ref: str) -> str:
        if not self.enabled:
            return ""

        resolved = self.resolver.resolve_to_path(audio_ref)
        try:
            client = self._get_client()
            result = client.generate(input=str(resolved.path), batch_size_s=self.batch_size_s)
            return self._flatten_result(result)
        finally:
            resolved.cleanup()

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client

        if self.backend != "funasr":
            raise ValueError(f"unsupported ASR backend: {self.backend}")

        self._apply_cache_environment()

        try:
            from funasr import AutoModel
        except ImportError as exc:
            raise RuntimeError("FunASR is not installed in the current environment.") from exc

        cache_key = self._build_client_cache_key()
        with self.__class__._shared_clients_lock:
            shared_client = self.__class__._shared_clients.get(cache_key)
            if shared_client is None:
                shared_client = AutoModel(
                    model=self.model_name,
                    vad_model=self.vad_model,
                    punc_model=self.punc_model,
                    hub=self.hub,
                    device=self.device,
                    ncpu=self.ncpu,
                    disable_update=self.disable_update,
                )
                self.__class__._shared_clients[cache_key] = shared_client

        self._client = shared_client
        return self._client

    def _build_client_cache_key(self) -> tuple[str, ...]:
        return (
            self.backend,
            self.model_name,
            self.vad_model,
            self.punc_model,
            self.hub,
            self.device,
            str(self.ncpu),
            str(self.disable_update),
            self.huggingface_cache,
            self.modelscope_cache,
        )

    def _apply_cache_environment(self) -> None:
        cache_paths = {
            "HF_HOME": self.huggingface_cache,
            "MODELSCOPE_CACHE": self.modelscope_cache,
        }
        for env_name, cache_path in cache_paths.items():
            if not cache_path:
                continue
            Path(cache_path).mkdir(parents=True, exist_ok=True)
            os.environ.setdefault(env_name, cache_path)

    @staticmethod
    def _flatten_result(result: Any) -> str:
        if isinstance(result, dict):
            text = result.get("text", "")
            return str(text).strip()

        texts: list[str] = []
        for item in result or []:
            if isinstance(item, dict):
                text = str(item.get("text", "")).strip()
                if text:
                    texts.append(text)
        return " ".join(texts).strip()
