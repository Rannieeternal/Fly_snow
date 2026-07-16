from __future__ import annotations

import base64
import mimetypes
import tempfile
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path


@dataclass(slots=True)
class ResolvedMedia:
    path: Path
    temporary: bool = False

    def cleanup(self) -> None:
        if self.temporary:
            self.path.unlink(missing_ok=True)


class MediaResolver:
    """Resolve local paths, file URLs, http URLs, and data URIs into local files."""

    def resolve_to_path(self, ref: str) -> ResolvedMedia:
        ref = str(ref or "").strip()
        if not ref:
            raise ValueError("media reference is empty")

        if self._is_windows_absolute_path(ref):
            path = Path(ref)
            if not path.exists():
                raise FileNotFoundError(f"media path not found: {path}")
            return ResolvedMedia(path=path, temporary=False)

        parsed = urllib.parse.urlparse(ref)
        if parsed.scheme in ("", None):
            path = Path(ref)
            if not path.exists():
                raise FileNotFoundError(f"media path not found: {path}")
            return ResolvedMedia(path=path, temporary=False)

        if parsed.scheme == "file":
            path = Path(urllib.request.url2pathname(parsed.path))
            if not path.exists():
                raise FileNotFoundError(f"media path not found: {path}")
            return ResolvedMedia(path=path, temporary=False)

        if parsed.scheme in {"http", "https"}:
            suffix = Path(parsed.path).suffix or self._guess_suffix_from_url(ref) or ".bin"
            with urllib.request.urlopen(ref, timeout=20) as response:
                data = response.read()
            return self._write_temp_file(data, suffix)

        if parsed.scheme == "data":
            header, encoded = ref.split(",", 1)
            suffix = self._guess_suffix_from_data_uri(header)
            data = base64.b64decode(encoded) if ";base64" in header else urllib.parse.unquote_to_bytes(encoded)
            return self._write_temp_file(data, suffix)

        raise ValueError(f"unsupported media reference scheme: {parsed.scheme}")

    @staticmethod
    def _write_temp_file(data: bytes, suffix: str) -> ResolvedMedia:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as handle:
            handle.write(data)
            temp_path = Path(handle.name)
        return ResolvedMedia(path=temp_path, temporary=True)

    @staticmethod
    def _guess_suffix_from_url(url: str) -> str:
        content_type, _ = mimetypes.guess_type(url)
        return mimetypes.guess_extension(content_type or "") or ""

    @staticmethod
    def _guess_suffix_from_data_uri(header: str) -> str:
        media_type = header.split(":", 1)[1].split(";", 1)[0] if ":" in header else ""
        return mimetypes.guess_extension(media_type) or ".bin"

    @staticmethod
    def _is_windows_absolute_path(ref: str) -> bool:
        return len(ref) >= 3 and ref[1] == ":" and ref[2] in ("\\", "/")
