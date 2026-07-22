from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator


@dataclass(frozen=True)
class GeometryChunk:
    """A disjoint pair core plus the frame context used to optimize it."""

    core_start: int
    core_stop: int
    context_start: int
    context_stop: int


def iter_geometry_chunks(
    start: int,
    stop: int,
    *,
    chunk_frames: int,
    context: int,
) -> Iterator[GeometryChunk]:
    """Partition every adjacent pair exactly once with bounded frame context."""
    if start < 0 or stop <= start:
        raise ValueError("A shot must be a non-empty half-open frame interval.")
    if context < 0:
        raise ValueError("context must be non-negative.")
    core_pair_count = chunk_frames - 2 * context - 1
    if core_pair_count < 1:
        raise ValueError("chunk_frames must exceed 2 * context + 1.")

    pair_stop = stop - 1
    core_start = start
    while core_start < pair_stop:
        core_stop = min(core_start + core_pair_count, pair_stop)
        yield GeometryChunk(
            core_start=core_start,
            core_stop=core_stop,
            context_start=max(start, core_start - context),
            context_stop=min(stop, core_stop + context + 1),
        )
        core_start = core_stop


__all__ = ["GeometryChunk", "iter_geometry_chunks"]
