from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"


def test_vscode_markdown_math_uses_supported_delimiters() -> None:
    settings = json.loads((ROOT / ".vscode" / "settings.json").read_text(encoding="utf-8"))
    assert settings["markdown.math.enabled"] is True

    unsupported = (r"\(", r"\)", r"\[", r"\]")
    for path in sorted(DOCS.rglob("*.md")):
        source = path.read_text(encoding="utf-8")
        for delimiter in unsupported:
            assert delimiter not in source, f"{path} uses unsupported math delimiter {delimiter!r}"
        assert source.count("$$") % 2 == 0, f"{path} has an unclosed display-math block"

        in_fence = False
        in_display_math = False
        for line_number, line in enumerate(source.splitlines(), start=1):
            if line.lstrip().startswith("```"):
                in_fence = not in_fence
                continue
            if in_fence:
                continue
            if line.strip() == "$$":
                in_display_math = not in_display_math
                continue
            if not in_display_math:
                assert line.count("$") % 2 == 0, (
                    f"{path}:{line_number} has an unclosed inline-math delimiter"
                )
        assert not in_fence, f"{path} has an unclosed fenced code block"
        assert not in_display_math, f"{path} has an unclosed display-math block"
