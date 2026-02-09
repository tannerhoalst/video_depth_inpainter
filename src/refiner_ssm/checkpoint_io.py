from __future__ import annotations

import inspect
import pathlib
from pathlib import Path
from typing import Any, Iterable, cast

import torch


def safe_load_checkpoint(path: Path, *, trusted_types: Iterable[type] = ()) -> dict[str, Any]:
    load_kwargs: dict[str, Any] = {"map_location": "cpu"}
    if "weights_only" in inspect.signature(torch.load).parameters:
        # Training checkpoints include non-tensor Python objects.
        load_kwargs["weights_only"] = False

    safe_types = [*trusted_types, pathlib.PosixPath, pathlib.WindowsPath]
    if hasattr(torch.serialization, "safe_globals"):
        with torch.serialization.safe_globals(safe_types):
            return cast(dict[str, Any], torch.load(path, **load_kwargs))
    return cast(dict[str, Any], torch.load(path, **load_kwargs))


__all__ = ["safe_load_checkpoint"]
