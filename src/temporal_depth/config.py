"""Small, strict YAML/JSON configuration loader shared by command-line tools."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml


def load_config(path: Path | None) -> dict[str, Any]:
    if path is None:
        return {}
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file does not exist: {path}.")
    suffix = path.suffix.lower()
    if suffix in {".yaml", ".yml"}:
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    elif suffix == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
    else:
        raise ValueError(f"Unsupported configuration format {suffix!r}: {path}.")
    if payload is None:
        return {}
    if not isinstance(payload, dict):
        raise ValueError(f"Configuration root must be a mapping: {path}.")
    return payload


__all__ = ["load_config"]
