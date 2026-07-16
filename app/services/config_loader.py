from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Any


DEFAULT_TEMPLATE_PATH = Path('config/agent_requirements_template.json')


class ConfigLoader:
    """Load and expose the stage-1 requirements template as runtime config."""

    def __init__(self, config_path: str | Path = DEFAULT_TEMPLATE_PATH) -> None:
        self.config_path = Path(config_path)
        self._config = self._load()

    def _load(self) -> dict[str, Any]:
        raw = self.config_path.read_text(encoding='utf-8-sig')
        return json.loads(raw)

    @property
    def config(self) -> dict[str, Any]:
        return deepcopy(self._config)

    def section(self, key: str, default: Any | None = None) -> Any:
        return deepcopy(self._config.get(key, default))
