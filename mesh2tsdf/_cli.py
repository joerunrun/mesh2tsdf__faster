"""Shared CLI utilities for benchmark and apply scripts."""

import json
from pathlib import Path
from typing import Any


def load_config(path: str | Path) -> dict[str, Any]:
    """Load and parse a JSON config file."""
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with open(config_path, "r", encoding="utf-8") as f:
        return json.load(f)


def resolve_path(base: Path, relative_or_absolute: str) -> Path:
    """Resolve a path that may be relative to a base directory."""
    p = Path(relative_or_absolute)
    if p.is_absolute():
        return p
    return (base / p).resolve()


def get_tuning_params(config: dict[str, Any], defaults: dict[str, Any] | None = None) -> dict[str, Any]:
    """Extract tuning parameters from a config dict, applying defaults."""
    from ._tsdf import DEFAULT_TUNING_PARAMS

    base = dict(DEFAULT_TUNING_PARAMS) if defaults is None else dict(defaults)
    tuning = config.get("tuning", {})
    for key in base:
        if key in tuning:
            base[key] = tuning[key]
    return base
