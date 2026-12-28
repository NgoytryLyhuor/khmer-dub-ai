from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

from dubbing.media.extractor import probe_duration_seconds
from dubbing.utils import run_cmd


def build_dialogue_track(
    utterance_audios: Sequence[dict],
    total_duration: float,
    output_path: Path | str,
    sample_rate: int = 48000,
    channels: int = 2,
) -> Path:
    """Mix per-utterance audio files onto a timeline (global seconds) using ffmpeg.

    utterance_audios: [{path, start_seconds, gain_db?}]
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not utterance_audios:
        # silent track
        cmd = [
            "ffmpeg", "-y", "-v", "error",
            "-f", "lavfi", "-i", f"anullsrc=r={sample_rate}:cl={'stereo' if channels==2 else 'mono'}",
            "-t", f"{max(0.1,total_duration):.3f}", "-c:a", "pcm_s16le", str(output_path),
        ]
        run_cmd(cmd)
        return output_path

    cmd: list[str] = ["ffmpeg", "-y", "-v", "error"]
    for item in utterance_audios:
        cmd += ["-i", str(item["path"])]

    filters: list[str] = []
    mix_inputs: list[str] = []
    for idx, item in enumerate(utterance_audios):
        delay_ms = max(0, int(round(float(item.get("start_seconds", 0.0)) * 1000)))
        gain = float(item.get("gain_db", 0.0))
        # adelay needs per-channel values; for stereo give same.
        if channels == 2:
            delay = f"{delay_ms}|{delay_ms}"
        else:
            delay = str(delay_ms)
        label = f"a{idx}"
        filters.append(f"[{idx}:a]volume={gain}dB,adelay={delay},asetpts=N/SR/TB[{label}]")
        mix_inputs.append(f"[{label}]")

    n = len(utterance_audios)
    # amix duration=longest ensures delayed clips are all included; apad guarantees the
    # dialogue track spans the full timeline so final mux audio is never truncated short.
    filters.append(
        f"{''.join(mix_inputs)}amix=inputs={n}:duration=longest:normalize=0:dropout_transition=0,"
        f"apad=whole_dur={max(0.1,total_duration):.3f},atrim=0:{max(0.1,total_duration):.3f},asetpts=N/SR/TB[out]"
    )
    cmd += [
        "-filter_complex", ";".join(filters),
        "-map", "[out]",
        "-ar", str(sample_rate), "-ac", str(channels),
        "-c:a", "pcm_s16le",
        str(output_path),
    ]
    run_cmd(cmd)
    return output_path


def mix_dialogue_with_background(
    dialogue_path: Path | str,
    background_path: Path | str | None,
    output_path: Path | str,
    mode: str = "voiceover",
    dialogue_gain_db: float = 0.0,
    background_gain_db: float = -10.0,
    ducking_enabled: bool = True,
    sample_rate: int = 48000,
    channels: int = 2,
) -> Path:
    """Mix dialogue with background/original audio.

    mode:
      - replace_dialogue: use background only (e.g. demucs accompaniment) + dialogue
      - voiceover: keep original/background lower + dialogue
      - original_plus_dub: keep original + dialogue (less reduction)
    """
    dialogue_path = Path(dialogue_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if background_path is None or not Path(background_path).exists():
        # just normalize dialogue
        cmd = ["ffmpeg", "-y", "-v", "error", "-i", str(dialogue_path), "-ar", str(sample_rate), "-ac", str(channels), "-c:a", "pcm_s16le", str(output_path)]
        run_cmd(cmd)
        return output_path

    background_path = Path(background_path)
    bg_gain = background_gain_db
    if mode == "original_plus_dub":
        bg_gain = min(bg_gain, -6.0)
    elif mode == "replace_dialogue":
        # accompaniment is already separated; keep modestly lower
        bg_gain = min(bg_gain, -6.0)

    # Dialogue track defines the authoritative timeline length; pad/trim the mix to match it.
    timeline = max(0.1, probe_duration_seconds(dialogue_path))
    tail = f"amix=inputs=2:duration=first:normalize=0:dropout_transition=0,apad=whole_dur={timeline:.3f},atrim=0:{timeline:.3f},alimiter=limit=0.95[out]"
    # Basic ducking using sidechaincompress when enabled.
    if ducking_enabled:
        filter_complex = (
            f"[0:a]volume={dialogue_gain_db}dB,aresample={sample_rate},aformat=sample_fmts=s16:channel_layouts={'stereo' if channels==2 else 'mono'}[dlg];"
            f"[1:a]volume={bg_gain}dB,aresample={sample_rate},aformat=sample_fmts=s16:channel_layouts={'stereo' if channels==2 else 'mono'}[bg];"
            f"[bg][dlg]sidechaincompress=threshold=0.05:ratio=8:attack=50:release=300:makeup=1[bgduck];"
            f"[bgduck][dlg]{tail}"
        )
    else:
        filter_complex = (
            f"[0:a]volume={dialogue_gain_db}dB,aresample={sample_rate}[dlg];"
            f"[1:a]volume={bg_gain}dB,aresample={sample_rate}[bg];"
            f"[bg][dlg]{tail}"
        )

    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-i", str(dialogue_path),
        "-i", str(background_path),
        "-filter_complex", filter_complex,
        "-map", "[out]",
        "-ar", str(sample_rate), "-ac", str(channels),
        "-c:a", "pcm_s16le",
        str(output_path),
    ]
    run_cmd(cmd)
    return output_path
