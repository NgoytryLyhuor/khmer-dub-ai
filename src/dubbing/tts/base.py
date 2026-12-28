from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Protocol


class TTSProvider(Protocol):
    name: str

    def synthesize(self, text: str, output_path: Path, voice: str, rate: str = "+0%", pitch: str = "+0Hz") -> Path:
        ...


def tts_cache_key(text: str, voice: str, rate: str, pitch: str, provider: str, version: str = "v1") -> str:
    raw = "|".join([provider, version, voice, rate, pitch, text.strip()])
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()
