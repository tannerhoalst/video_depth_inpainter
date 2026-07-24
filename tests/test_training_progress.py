from __future__ import annotations

import re
from io import StringIO
from pathlib import Path
from types import SimpleNamespace

import pytest
from tqdm import tqdm
from video_depth_impainter.progress import progress_layout


def test_progress_layout_tracks_an_attached_terminal() -> None:
    stream = SimpleNamespace(isatty=lambda: True)

    assert progress_layout(stream) == {"dynamic_ncols": True}


@pytest.mark.parametrize(
    ("configured", "expected"),
    [
        ("79", 79),
        ("999", 120),
        ("invalid", 100),
    ],
)
def test_progress_layout_bounds_captured_output(
    configured: str,
    expected: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TQDM_NCOLS", configured)
    stream = SimpleNamespace(isatty=lambda: False)

    assert progress_layout(stream) == {
        "dynamic_ncols": False,
        "ncols": expected,
    }


def test_oversized_postfix_stays_within_one_physical_line(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TQDM_NCOLS", "48")
    stream = StringIO()
    with tqdm(total=2, file=stream, mininterval=0, **progress_layout(stream)) as progress:
        progress.set_postfix({"oversized_metric": "x" * 200}, refresh=False)
        progress.update(1)
        progress.update(1)

    rendered_segments = [segment for segment in re.split(r"[\r\n]", stream.getvalue()) if segment]
    assert rendered_segments
    assert max(map(len, rendered_segments)) <= 48


@pytest.mark.parametrize(
    "script",
    [
        "scripts/confidence/train_confidence_net.py",
        "scripts/refiner_ssm/train_ssm_refiner_streaming.py",
        "scripts/inpainter/train_real.py",
    ],
)
def test_every_model_trainer_uses_shared_progress_layout(script: str) -> None:
    source = Path(script).read_text(encoding="utf-8")

    assert "from video_depth_impainter.progress import progress_layout" in source
    assert "**progress_layout()" in source
