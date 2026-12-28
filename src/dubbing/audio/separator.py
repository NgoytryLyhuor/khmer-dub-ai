from __future__ import annotations

from pathlib import Path
from typing import Optional

from dubbing.utils import run_cmd


def separate_vocals_demucs(
    input_audio: Path | str,
    output_dir: Path | str,
    model: str = "htdemucs",
    device: str = "cpu",
    shifts: int = 1,
    overlap: float = 0.25,
) -> dict[str, Optional[Path]]:
    """Run Demucs separation. Returns dict with vocals/accompaniment paths when available.

    This is optional and depends on demucs + torch being installed.
    """
    input_audio = Path(input_audio)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        "python", "-m", "demucs.separate",
        "-n", model,
        "--two-stems", "vocals",
        "-d", device,
        "--shifts", str(shifts),
        "--overlap", str(overlap),
        "-o", str(output_dir),
        str(input_audio),
    ]
    run_cmd(cmd, timeout=None)

    track = input_audio.stem
    base = output_dir / model / track
    vocals = base / "vocals.wav"
    no_vocals = base / "no_vocals.wav"
    stable_vocals = output_dir / "vocals.wav"
    stable_acc = output_dir / "accompaniment.wav"
    if vocals.exists():
        stable_vocals.write_bytes(vocals.read_bytes())
    if no_vocals.exists():
        stable_acc.write_bytes(no_vocals.read_bytes())
    return {
        "vocals": stable_vocals if stable_vocals.exists() else (vocals if vocals.exists() else None),
        "accompaniment": stable_acc if stable_acc.exists() else (no_vocals if no_vocals.exists() else None),
        "raw_dir": base if base.exists() else None,
    }


def lookup_demucs_accompaniment(output_dir: Path | str, model: str, audio_stem: str) -> Optional[Path]:
    p = Path(output_dir) / "accompaniment.wav"
    if p.exists():
        return p
    p2 = Path(output_dir) / model / audio_stem / "no_vocals.wav"
    return p2 if p2.exists() else None
