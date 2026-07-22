import pytest
from geometry_engine.chunking import iter_geometry_chunks


def test_chunking_covers_every_pair_once_with_bounded_context() -> None:
    chunks = list(iter_geometry_chunks(7, 1007, chunk_frames=128, context=8))

    sources = [
        source
        for chunk in chunks
        for source in range(chunk.core_start, chunk.core_stop)
    ]
    assert sources == list(range(7, 1006))
    assert all(chunk.context_stop - chunk.context_start <= 128 for chunk in chunks)
    assert all(chunk.context_start <= chunk.core_start for chunk in chunks)
    assert all(chunk.context_stop >= chunk.core_stop + 1 for chunk in chunks)


def test_chunking_handles_one_frame_shot_without_work() -> None:
    assert list(iter_geometry_chunks(4, 5, chunk_frames=16, context=2)) == []


def test_chunking_rejects_an_unusable_memory_window() -> None:
    with pytest.raises(ValueError, match="exceed"):
        list(iter_geometry_chunks(0, 10, chunk_frames=17, context=8))
