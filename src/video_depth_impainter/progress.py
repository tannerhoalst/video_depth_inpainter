"""Terminal-aware progress-bar layout shared by all model trainers."""

from __future__ import annotations

import os
import sys
from typing import Any

_DEFAULT_CAPTURED_COLUMNS = 100
_MAX_COLUMNS = 120


def progress_layout(stream: Any = None) -> dict[str, object]:
    """Return tqdm sizing that cannot overflow a captured terminal line."""
    output = sys.stderr if stream is None else stream
    if output.isatty():
        return {"dynamic_ncols": True}

    try:
        columns = int(os.environ.get("TQDM_NCOLS", str(_DEFAULT_CAPTURED_COLUMNS)))
    except ValueError:
        columns = _DEFAULT_CAPTURED_COLUMNS
    return {
        "dynamic_ncols": False,
        "ncols": min(max(1, columns), _MAX_COLUMNS),
    }

