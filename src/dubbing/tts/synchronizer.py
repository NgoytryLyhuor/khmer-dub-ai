from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dubbing.media.extractor import probe_duration_seconds
from dubbing.utils import atomic_write_json, read_json, run_cmd


@dataclass
class SyncDecision:
    utterance_id: str
    source_duration: float
    tts_duration: float
    stretch_factor: float
    status: str  # ok | padded | stretched | needs_review
    note: str = ""


def compute_stretch_factor(source_duration: float, tts_duration: float, max_stretch: float = 1.25, min_stretch: float = 0.85) -> tuple[float, str, str]:
    if source_duration <= 0 or tts_duration <= 0:
        return 1.0, "needs_review", "invalid duration"
    ratio = tts_duration / source_duration  # >1 means TTS longer than slot
    if 0.95 <= ratio <= 1.05:
        return 1.0, "ok", ""
    if ratio > 1.0:
        # Need to speed up (atempo > 1)
        factor = min(ratio, max_stretch)
        if ratio <= max_stretch + 0.05:
            return factor, "stretched", "sped up to fit"
        return max_stretch, "needs_review", f"too long (needs {ratio:.2f}x, cap {max_stretch:.2f}x)"
    else:
        # TTS shorter than slot. Keep natural speed and pad with silence.
        return 1.0, "padded", "shorter than slot; pad with silence"


def atempo_filters(factor: float) -> list[str]:
    # ffmpeg atempo supports 0.5..2.0 per filter; chain for extremes.
    if factor <= 0 or abs(factor - 1.0) < 0.001:
        return []
    factors: list[float] = []
    remaining = factor
    while remaining > 2.0:
        factors.append(2.0)
        remaining /= 2.0
    while remaining < 0.5:
        factors.append(0.5)
        remaining /= 0.5
    factors.append(remaining)
    return [f"atempo={f:.5f}" for f in factors]


def time_stretch_audio(input_path: Path | str, output_path: Path | str, factor: float) -> Path:
    input_path = Path(input_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    filters = atempo_filters(factor)
    if not filters:
        # just copy/convert
        cmd = ["ffmpeg", "-y", "-v", "error", "-i", str(input_path), "-c:a", "pcm_s16le", str(output_path)]
    else:
        cmd = ["ffmpeg", "-y", "-v", "error", "-i", str(input_path), "-filter:a", ",".join(filters), "-c:a", "pcm_s16le", str(output_path)]
    run_cmd(cmd)
    return output_path


def pad_or_trim_to_duration(input_path: Path | str, output_path: Path | str, target_seconds: float, sample_rate: int = 48000, channels: int = 2) -> Path:
    input_path = Path(input_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Pad with silence to target; do not trim speech unless explicitly requested.
    # We use apad and then atrim to exact length.
    filt = f"apad=whole_dur={target_seconds:.3f},atrim=0:{target_seconds:.3f},asetpts=N/SR/TB"
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-i", str(input_path),
        "-af", filt,
        "-ar", str(sample_rate), "-ac", str(channels),
        "-c:a", "pcm_s16le",
        str(output_path),
    ]
    run_cmd(cmd)
    return output_path


def fit_utterance_audio(
    input_path: Path | str,
    output_path: Path | str,
    source_start: float,
    source_end: float,
    max_stretch: float = 1.25,
    min_stretch: float = 0.85,
    sample_rate: int = 48000,
    channels: int = 2,
) -> SyncDecision:
    input_path = Path(input_path)
    output_path = Path(output_path)
    src_dur = max(0.0, source_end - source_start)
    tts_dur = probe_duration_seconds(input_path)
    factor, status, note = compute_stretch_factor(src_dur, tts_dur, max_stretch=max_stretch, min_stretch=min_stretch)

    work = output_path.with_suffix(".stretch.wav")
    if abs(factor - 1.0) > 0.001:
        time_stretch_audio(input_path, work, factor)
    else:
        # normalize format
        run_cmd(["ffmpeg", "-y", "-v", "error", "-i", str(input_path), "-ar", str(sample_rate), "-ac", str(channels), "-c:a", "pcm_s16le", str(work)])

    # For padded/ok/stretched within cap, pad to slot to keep placement stable.
    # For needs_review (too long), keep stretched max version but do not truncate words; mark review.
    final_dur = probe_duration_seconds(work)
    if status in {"ok", "padded", "stretched"}:
        pad_or_trim_to_duration(work, output_path, src_dur, sample_rate=sample_rate, channels=channels)
    else:
        # needs_review: keep as-is (no truncation) and let mixer place at start; flag.
        if work != output_path:
            work.replace(output_path)
    if work.exists() and work != output_path:
        work.unlink(missing_ok=True)

    return SyncDecision(
        utterance_id=Path(input_path).stem,
        source_duration=src_dur,
        tts_duration=tts_dur,
        stretch_factor=factor,
        status=status,
        note=note,
    )
