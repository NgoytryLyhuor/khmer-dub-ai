from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Sequence

from dubbing.models import ChunkSpec


class FFmpegError(RuntimeError):
    pass


def _run(cmd: Sequence[str]) -> None:
    proc = subprocess.run(list(cmd), capture_output=True, text=True)
    if proc.returncode != 0:
        # Keep stderr short-ish but useful.
        err = (proc.stderr or "").strip()
        if len(err) > 4000:
            err = err[-4000:]
        raise FFmpegError(f"FFmpeg failed ({proc.returncode}): {' '.join(cmd)}\n{err}")


def extract_audio(
    input_video: Path | str,
    output_wav: Path | str,
    sample_rate: int = 48000,
    channels: int = 2,
) -> Path:
    input_video = Path(input_video)
    output_wav = Path(output_wav)
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    tmp = output_wav.with_suffix(".tmp.wav")
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-i", str(input_video),
        "-vn",
        "-ac", str(channels),
        "-ar", str(sample_rate),
        "-c:a", "pcm_s16le",
        str(tmp),
    ]
    _run(cmd)
    tmp.replace(output_wav)
    return output_wav


def extract_chunk_audio(
    input_audio: Path | str,
    output_wav: Path | str,
    chunk: ChunkSpec,
    sample_rate: int = 48000,
    channels: int = 2,
) -> Path:
    input_audio = Path(input_audio)
    output_wav = Path(output_wav)
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    tmp = output_wav.with_suffix(".tmp.wav")
    # Use -ss after -i for accurate seek in extracted wav.
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-i", str(input_audio),
        "-ss", f"{chunk.start_seconds:.3f}",
        "-t", f"{chunk.duration_seconds:.3f}",
        "-ac", str(channels),
        "-ar", str(sample_rate),
        "-c:a", "pcm_s16le",
        str(tmp),
    ]
    _run(cmd)
    tmp.replace(output_wav)
    return output_wav


def probe_duration_seconds(path: Path | str) -> float:
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise FFmpegError(proc.stderr.strip())
    try:
        return float((proc.stdout or "0").strip())
    except ValueError:
        return 0.0


def make_silence(output_wav: Path | str, duration_seconds: float, sample_rate: int = 48000, channels: int = 2) -> Path:
    output_wav = Path(output_wav)
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    tmp = output_wav.with_suffix(".tmp.wav")
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "lavfi",
        "-i", f"anullsrc=r={sample_rate}:cl={'stereo' if channels == 2 else 'mono'}",
        "-t", f"{max(0.0, duration_seconds):.3f}",
        "-c:a", "pcm_s16le",
        str(tmp),
    ]
    _run(cmd)
    tmp.replace(output_wav)
    return output_wav
