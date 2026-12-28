from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


def slugify(text: str) -> str:
    text = re.sub(r"[^A-Za-z0-9._-]+", "-", text).strip("-")
    return text[:80] or "job"


def file_fingerprint(path: Path) -> str:
    # Fast fingerprint: size + mtime + first/last chunk hash for large files.
    st = path.stat()
    h = hashlib.sha256()
    h.update(str(st.st_size).encode())
    h.update(str(int(st.st_mtime)).encode())
    with path.open("rb") as f:
        h.update(f.read(1024 * 1024))
        if st.st_size > 2 * 1024 * 1024:
            f.seek(max(0, st.st_size - 1024 * 1024))
            h.update(f.read(1024 * 1024))
    return h.hexdigest()


def config_fingerprint(data: Any) -> str:
    raw = json.dumps(data, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def text_hash(*parts: str) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(p.encode("utf-8"))
        h.update(b"\0")
    return h.hexdigest()


class MediaInfo(BaseModel):
    path: str
    duration_seconds: float
    format_name: str | None = None
    size_bytes: int | None = None
    video_codec: str | None = None
    width: int | None = None
    height: int | None = None
    fps: float | None = None
    audio_codec: str | None = None
    audio_sample_rate: int | None = None
    audio_channels: int | None = None
    start_time_seconds: float = 0.0
    raw: dict[str, Any] = Field(default_factory=dict)


class ChunkSpec(BaseModel):
    chunk_index: int
    start_seconds: float
    end_seconds: float
    overlap_seconds: float

    @property
    def duration_seconds(self) -> float:
        return max(0.0, self.end_seconds - self.start_seconds)


class Utterance(BaseModel):
    id: str
    job_id: str
    chunk_id: str | None = None
    utterance_index: int
    speaker_key: str | None = None
    start_seconds: float
    end_seconds: float
    source_text: str = ""
    source_lang: str = "zh"
    confidence: float | None = None
    overlap: bool = False
    needs_review: bool = False


class TranslationItem(BaseModel):
    utterance_id: str
    speaker_key: str | None = None
    source_text: str
    translated_text: str
    start_seconds: float
    end_seconds: float
    notes: str | None = None
