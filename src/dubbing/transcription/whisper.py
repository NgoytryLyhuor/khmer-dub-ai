from __future__ import annotations

from pathlib import Path
from typing import Any

from dubbing.utils import atomic_write_json


def transcribe_audio(
    audio_path: Path | str,
    model_name: str = "medium",
    language: str = "zh",
    beam_size: int = 5,
    vad_filter: bool = True,
    word_timestamps: bool = True,
    device: str = "auto",
    compute_type: str = "int8",
) -> dict[str, Any]:
    """Transcribe audio with faster-whisper. Returns dict with segments."""
    from faster_whisper import WhisperModel  # lazy import

    model = WhisperModel(model_name, device=device, compute_type=compute_type)
    segments_iter, info = model.transcribe(
        str(audio_path),
        language=language,
        beam_size=beam_size,
        vad_filter=vad_filter,
        word_timestamps=word_timestamps,
    )
    segments: list[dict[str, Any]] = []
    for seg in segments_iter:
        segments.append(
            {
                "start": float(seg.start),
                "end": float(seg.end),
                "text": (seg.text or "").strip(),
                "confidence": float(getattr(seg, "avg_logprob", 0.0) or 0.0),
                "words": [
                    {"start": float(w.start), "end": float(w.end), "word": w.word, "probability": float(getattr(w, "probability", 0.0) or 0.0)}
                    for w in (getattr(seg, "words", None) or [])
                ],
            }
        )
    return {
        "language": getattr(info, "language", language),
        "language_probability": float(getattr(info, "language_probability", 0.0) or 0.0),
        "duration": float(getattr(info, "duration", 0.0) or 0.0),
        "segments": segments,
    }


def save_transcript(result: dict[str, Any], path: Path | str) -> Path:
    return atomic_write_json(path, result)
