"""Lightweight config loading helpers for ConfidenceNet scripts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional


def load_config(path: Optional[Path]) -> Dict[str, Any]:
    if path is None:
        return {}
    if not path.exists():
        raise SystemExit(f"Config not found: {path}")
    suffix = path.suffix.lower()
    if suffix in (".yaml", ".yml"):
        try:
            import yaml
        except ImportError as exc:
            raise SystemExit("PyYAML is required for YAML configs: pip install pyyaml") from exc
        payload = yaml.safe_load(path.read_text())
    elif suffix == ".json":
        payload = json.loads(path.read_text())
    else:
        raise SystemExit(f"Unsupported config format: {path}")
    if payload is None:
        return {}
    if not isinstance(payload, dict):
        raise SystemExit("Config must be a mapping (YAML/JSON object at the top level).")
    return payload


__all__ = ["load_config"]
