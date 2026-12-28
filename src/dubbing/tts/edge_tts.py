from __future__ import annotations

import asyncio
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Optional

import edge_tts

from dubbing.utils import ensure_dir


@dataclass
class TTSResult:
    path: Path
    voice: str
    text: str
    duration_seconds: float | None = None


async def synthesize_edge_tts(
    text: str,
    output_path: Path | str,
    voice: str = "km-KH-SreymomNeural",
    rate: str = "+0%",
    pitch: str = "+0Hz",
) -> Path:
    output_path = Path(output_path)
    ensure_dir(output_path.parent)
    tmp = output_path.with_suffix(".tmp.mp3")
    communicate = edge_tts.Communicate(text=text, voice=voice, rate=rate, pitch=pitch)
    await communicate.save(str(tmp))
    tmp.replace(output_path)
    return output_path


def synthesize_edge_tts_sync(
    text: str,
    output_path: Path | str,
    voice: str = "km-KH-SreymomNeural",
    rate: str = "+0%",
    pitch: str = "+0Hz",
) -> Path:
    return asyncio.run(synthesize_edge_tts(text, output_path, voice=voice, rate=rate, pitch=pitch))


async def list_edge_voices(locale_prefix: str | None = "km") -> list[dict[str, Any]]:
    voices = await edge_tts.list_voices()
    if locale_prefix:
        voices = [v for v in voices if str(v.get("Locale", "")).lower().startswith(locale_prefix.lower()) or str(v.get("ShortName", "")).lower().startswith(locale_prefix.lower())]
    return voices


async def validate_edge_voices_async(voice_names: Iterable[str]) -> tuple[bool, list[str]]:
    available = {str(v.get("ShortName", "")) for v in await edge_tts.list_voices()}
    requested = [v for v in voice_names if v]
    missing = [v for v in requested if v not in available]
    return (len(missing) == 0), missing


def validate_edge_voices(voice_names: Iterable[str]) -> tuple[bool, list[str]]:
    return asyncio.run(validate_edge_voices_async(voice_names))
