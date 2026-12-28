from __future__ import annotations

import math
from dataclasses import dataclass

from dubbing.models import ChunkSpec


def make_chunks(
    duration_seconds: float,
    chunk_minutes: float = 8.0,
    overlap_seconds: float = 15.0,
    min_chunk_seconds: float = 30.0,
) -> list[ChunkSpec]:
    if duration_seconds <= 0:
        return []
    chunk_len = max(min_chunk_seconds, float(chunk_minutes) * 60.0)
    overlap = max(0, min(overlap_seconds, chunk_len // 2))
    step = max(0.1, chunk_len - overlap)

    chunks: list[ChunkSpec] = []
    start = 0.0
    idx = 0
    while start < duration_seconds:
        end = min(duration_seconds, start + chunk_len)
        # If the tail is tiny, merge into previous chunk.
        if chunks and (duration_seconds - start) < min_chunk_seconds:
            prev = chunks[-1]
            chunks[-1] = ChunkSpec(
                chunk_index=prev.chunk_index,
                start_seconds=prev.start_seconds,
                end_seconds=duration_seconds,
                overlap_seconds=prev.overlap_seconds,
            )
            break
        chunks.append(ChunkSpec(chunk_index=idx, start_seconds=start, end_seconds=end, overlap_seconds=overlap if idx > 0 else 0))
        idx += 1
        if end >= duration_seconds:
            break
        start += step
    return chunks


def is_in_overlap(global_time: float, chunk: ChunkSpec, prev_chunk: ChunkSpec | None) -> bool:
    if prev_chunk is None:
        return False
    overlap_start = chunk.start_seconds
    overlap_end = min(chunk.end_seconds, prev_chunk.end_seconds)
    return overlap_start <= global_time < overlap_end


def clamp_to_chunk(global_start: float, global_end: float, chunk: ChunkSpec) -> tuple[float, float] | None:
    start = max(global_start, chunk.start_seconds)
    end = min(global_end, chunk.end_seconds)
    if end <= start:
        return None
    # Return chunk-local seconds.
    return start - chunk.start_seconds, end - chunk.start_seconds
