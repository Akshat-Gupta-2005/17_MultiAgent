"""
Config loading. Single source of truth for every assumption in the project.

Nothing in the risk engine hardcodes a threshold, a risk weight, or a stress
percentage — it all comes from config.yaml through here.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "config.yaml"


@lru_cache(maxsize=8)
def load_config(path: str | Path = CONFIG_PATH) -> dict[str, Any]:
    """Load and cache config.yaml. Cached so repeated calls are free."""
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def database_path(cfg: dict | None = None) -> Path:
    cfg = cfg or load_config()
    return PROJECT_ROOT / cfg["output"]["database_path"]
