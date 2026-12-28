from __future__ import annotations

from pathlib import Path
from typing import Any


def diarize_audio(audio_path: Path | str, hf_token: str | None = None, min_speakers: int | None = None, max_speakers: int | None = None) -> list[dict[str, Any]]:
    """Run pyannote diarization. Requires pyannote.audio and model access/token.

    Returns list of {speaker_id,start,end}.
    """
    # Lazy imports so base CLI works without heavy deps.
    from pyannote.audio import Pipeline  # type: ignore
    import os

    token = hf_token or os.environ.get("HF_TOKEN")
    try:
        pipeline = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1", token=token)
    except TypeError:
        # Older pyannote.audio releases use use_auth_token.
        pipeline = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1", use_auth_token=token)
    # try move to GPU if available
    try:
        import torch
        if torch.cuda.is_available():
            pipeline.to(torch.device("cuda"))
    except Exception:
        pass

    kwargs: dict[str, Any] = {}
    if min_speakers is not None:
        kwargs["min_speakers"] = min_speakers
    if max_speakers is not None:
        kwargs["max_speakers"] = max_speakers
    diarization = pipeline(str(audio_path), **kwargs)

    out: list[dict[str, Any]] = []
    for turn, _, speaker in diarization.itertracks(yield_label=True):
        out.append({"speaker_id": str(speaker), "start": float(turn.start), "end": float(turn.end)})
    out.sort(key=lambda x: (x["start"], x["end"]))
    return out
