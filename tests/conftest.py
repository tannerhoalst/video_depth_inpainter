from __future__ import annotations

import os
from pathlib import Path

# TileLang defaults to ~/.tilelang, which is not writable in hermetic runners. Set this before
# test modules import Mamba; user-provided paths still take precedence.
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_TILELANG_CACHE = _PROJECT_ROOT / ".pytest_cache" / "tilelang"
os.environ.setdefault("TILELANG_CACHE_DIR", str(_TILELANG_CACHE))
os.environ.setdefault("TILELANG_TMP_DIR", str(_TILELANG_CACHE / "tmp"))
