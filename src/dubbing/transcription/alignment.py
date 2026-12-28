from __future__ import annotations

from pathlib import Path
from typing import Any


def align_words(audio_path: Path | str, segments: list[dict[str, Any]], language: str = "zh") -> list[dict[str, Any]]:
    """Optional alignment hook.

    WhisperX/Chinese alignment can be integrated here when a compatible model is installed.
    Current implementation is a safe no-op that preserves existing timestamps.
    """
    return segments
