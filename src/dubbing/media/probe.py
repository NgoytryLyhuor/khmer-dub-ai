from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path
from typing import Any

from dubbing.models import MediaInfo


def _run_json(cmd: list[str]) -> dict[str, Any]:
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed ({proc.returncode}): {' '.join(cmd)}\n{proc.stderr.strip()}")
    return json.loads(proc.stdout)


def _to_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None or value == "N/A":
            return default
        return float(value)
    except Exception:
        return default


def _parse_fps(rate: str | None) -> float | None:
    if not rate or rate in {"0/0", "N/A"}:
        return None
    if "/" in rate:
        num, den = rate.split("/", 1)
        den_f = _to_float(den, 0.0)
        if den_f == 0:
            return None
        return _to_float(num, 0.0) / den_f
    val = _to_float(rate, 0.0)
    return val or None


def probe_media(path: Path | str) -> MediaInfo:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)

    cmd = [
        "ffprobe", "-v", "error",
        "-show_format", "-show_streams",
        "-of", "json",
        str(path),
    ]
    data = _run_json(cmd)
    fmt = data.get("format", {})
    streams = data.get("streams", [])

    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)

    duration = _to_float(fmt.get("duration"))
    if duration <= 0 and video:
        duration = _to_float(video.get("duration"))
    if duration <= 0 and audio:
        duration = _to_float(audio.get("duration"))

    # Start time can be non-zero; keep it.
    start_time = _to_float(fmt.get("start_time"), 0.0)

    return MediaInfo(
        path=str(path),
        duration_seconds=duration,
        format_name=fmt.get("format_name"),
        size_bytes=int(_to_float(fmt.get("size"), 0.0)) or None,
        video_codec=(video or {}).get("codec_name"),
        width=(video or {}).get("width"),
        height=(video or {}).get("height"),
        fps=_parse_fps((video or {}).get("avg_frame_rate") or (video or {}).get("r_frame_rate")),
        audio_codec=(audio or {}).get("codec_name"),
        audio_sample_rate=int(_to_float((audio or {}).get("sample_rate"), 0.0)) or None,
        audio_channels=(audio or {}).get("channels"),
        start_time_seconds=start_time,
        raw=data,
    )


def format_duration(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    h = seconds // 3600
    m = (seconds % 3600) // 60
    s = seconds % 60
    return f"{h:02d}:{m:02d}:{s:02d}"
