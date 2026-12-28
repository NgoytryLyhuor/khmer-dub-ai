from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dubbing.models import Utterance
from dubbing.utils import read_json


@dataclass
class DiarizedSegment:
    speaker_key: str
    start: float
    end: float
    confidence: float | None = None


def load_diarization_json(path: Path | str) -> list[DiarizedSegment]:
    data = read_json(path, default=[])
    segments: list[DiarizedSegment] = []
    for item in data:
        segments.append(
            DiarizedSegment(
                speaker_key=str(item.get("speaker_id") or item.get("speaker_key") or "SPEAKER_UNKNOWN"),
                start=float(item.get("start", 0.0)),
                end=float(item.get("end", 0.0)),
                confidence=float(item["confidence"]) if item.get("confidence") is not None else None,
            )
        )
    return segments


def assign_speakers_to_asr(
    asr_segments: list[dict[str, Any]],
    diarization: list[DiarizedSegment],
    default_speaker: str = "SPEAKER_000",
) -> list[Utterance]:
    """Assign a speaker per ASR segment using max time overlap. Conservative and auditable."""
    utterances: list[Utterance] = []
    for i, seg in enumerate(asr_segments):
        start = float(seg.get("start", 0.0))
        end = float(seg.get("end", start))
        best_speaker = default_speaker
        best_overlap = 0.0
        second_overlap = 0.0
        for d in diarization:
            overlap = max(0.0, min(end, d.end) - max(start, d.start))
            if overlap > best_overlap:
                second_overlap = best_overlap
                best_overlap = overlap
                best_speaker = d.speaker_key
            elif overlap > second_overlap:
                second_overlap = overlap
        needs_review = best_overlap <= 0.0 or (second_overlap > 0 and second_overlap / max(best_overlap, 1e-6) > 0.75)
        utterances.append(
            Utterance(
                id=f"UTT_{i+1:06d}",
                job_id=str(seg.get("job_id", "")),
                chunk_id=seg.get("chunk_id"),
                utterance_index=i + 1,
                speaker_key=best_speaker,
                start_seconds=start,
                end_seconds=end,
                source_text=str(seg.get("text", "")).strip(),
                source_lang=str(seg.get("language", "zh")),
                confidence=float(seg["confidence"]) if seg.get("confidence") is not None else None,
                overlap=False,
                needs_review=needs_review,
            )
        )
    return utterances


def reconcile_speakers_by_similarity(
    existing: dict[str, list[float]],
    new_embeddings: dict[str, list[float]],
    threshold: float = 0.78,
) -> dict[str, str]:
    """Map new chunk-local speaker keys to existing global speaker keys by cosine similarity.

    Returns mapping {new_key: global_key}. Unmatched speakers should be assigned new global keys by caller.
    """
    def cosine(a: list[float], b: list[float]) -> float:
        if not a or not b or len(a) != len(b):
            return -1.0
        dot = sum(x*y for x, y in zip(a, b))
        na = sum(x*x for x in a) ** 0.5
        nb = sum(y*y for y in b) ** 0.5
        if na == 0 or nb == 0:
            return -1.0
        return dot / (na * nb)

    mapping: dict[str, str] = {}
    used_global: set[str] = set()
    for new_key, emb in new_embeddings.items():
        best_key = None
        best_score = -1.0
        for gkey, gemb in existing.items():
            if gkey in used_global:
                continue
            score = cosine(emb, gemb)
            if score > best_score:
                best_score = score
                best_key = gkey
        if best_key is not None and best_score >= threshold:
            mapping[new_key] = best_key
            used_global.add(best_key)
    return mapping
