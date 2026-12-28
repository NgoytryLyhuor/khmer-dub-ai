from __future__ import annotations

from dubbing.media.chunker import make_chunks


def test_make_chunks_has_overlap_and_covers_duration():
    chunks = make_chunks(duration_seconds=600, chunk_minutes=5, overlap_seconds=10)
    assert chunks[0].start_seconds == 0
    assert chunks[-1].end_seconds == 600
    # second chunk should start before first ends (overlap)
    assert len(chunks) >= 2
    assert chunks[1].start_seconds < chunks[0].end_seconds


def test_make_chunks_small_tail_merges():
    chunks = make_chunks(duration_seconds=305, chunk_minutes=5, overlap_seconds=10, min_chunk_seconds=30)
    assert chunks[-1].end_seconds == 305
    # no tiny tail chunk
    assert (chunks[-1].end_seconds - chunks[-1].start_seconds) >= 30
