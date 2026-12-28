from __future__ import annotations

from pathlib import Path

from dubbing.tts.base import tts_cache_key


class TTSCache:
    def __init__(self, root: Path):
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)

    def path_for(self, text: str, voice: str, rate: str, pitch: str, provider: str, version: str = "v1", ext: str = ".mp3") -> Path:
        key = tts_cache_key(text, voice, rate, pitch, provider, version)
        return self.root / provider / voice / f"{key}{ext}"

    def get(self, *args, **kwargs) -> Path | None:
        p = self.path_for(*args, **kwargs)
        return p if p.exists() else None
