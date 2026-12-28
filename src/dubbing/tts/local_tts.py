from __future__ import annotations

from pathlib import Path


class LocalTTSProvider:
    """Placeholder for a validated local Khmer TTS model.

    This keeps the provider interface pluggable. Do not claim production quality until
    a specific local model is evaluated on real Khmer samples.
    """
    name = "local_tts"

    def __init__(self, model_path: str | None = None):
        self.model_path = model_path

    def synthesize(self, text: str, output_path: Path, voice: str, rate: str = "+0%", pitch: str = "+0Hz") -> Path:
        raise NotImplementedError(
            "Local Khmer TTS provider is not configured. Evaluate a local Khmer model and implement this adapter."
        )
