"""Mocked-AI end-to-end pipeline tests.

These tests prove the *pipeline wiring*, FFmpeg media operations, SQLite checkpoints and
resume behavior with deterministic fake AI providers. They do NOT prove that real ASR,
diarization, Demucs, translation APIs or Khmer TTS quality work.
"""
from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import pytest

from dubbing.cli.commands import run_pipeline
from dubbing.config import load_settings
from dubbing.media.probe import probe_media
from dubbing.pipeline.orchestrator import (
    create_or_get_job,
    stage_chunk,
    stage_extract,
    stage_preflight,
)
from dubbing.pipeline.project import get_db, get_job_paths
from dubbing.utils import read_json

from .test_media_pipeline import ensure_sample_video, make_work_config


class FakeTranslator:
    name = "fake_translator"

    def translate_batch(self, items: list[dict[str, Any]], context: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        # Return exact IDs/order like the real JSON-validated providers.
        out = []
        for item in items:
            out.append({
                "utterance_id": item["utterance_id"],
                "speaker_key": item.get("speaker_key"),
                "source_text": item["source_text"],
                "translated_text": "សួស្តី" if "你好" in item["source_text"] else "សូមអរគុណ",
                "start_seconds": item["start_seconds"],
                "end_seconds": item["end_seconds"],
            })
        return out


def fake_transcribe_audio(audio_path: Path | str, **kwargs) -> dict[str, Any]:
    # Two short utterances per chunk with deterministic local timestamps.
    return {
        "language": "zh",
        "language_probability": 0.99,
        "duration": 2.5,
        "device": "cpu",
        "segments": [
            {"start": 0.2, "end": 1.2, "text": "你好", "confidence": -0.1, "words": []},
            {"start": 2.0, "end": 3.0, "text": "谢谢", "confidence": -0.1, "words": []},
        ],
    }


def fake_diarize_audio(audio_path: Path | str, **kwargs) -> list[dict[str, Any]]:
    return [
        {"speaker_id": "SPEAKER_00", "start": 0.0, "end": 1.5},
        {"speaker_id": "SPEAKER_01", "start": 1.5, "end": 3.2},
    ]


def fake_synthesize_edge_tts_sync(text: str, output_path: Path | str, voice: str = "km-KH-SreymomNeural", rate: str = "+0%", pitch: str = "+0Hz") -> Path:
    """Generate a real MP3 of short duration using FFmpeg (no network Edge-TTS call)."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "lavfi", "-i", "sine=frequency=430:duration=0.9",
        "-c:a", "libmp3lame", "-ar", "24000", "-ac", "1", str(output_path),
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    return output_path


@pytest.fixture
def mocked_ai(monkeypatch):
    import dubbing.transcription.whisper as whisper_mod
    import dubbing.audio.diarization as diar_mod
    import dubbing.pipeline.stages_translate_tts as stt_mod

    monkeypatch.setattr(whisper_mod, "transcribe_audio", fake_transcribe_audio)
    monkeypatch.setattr(diar_mod, "diarize_audio", fake_diarize_audio)
    monkeypatch.setattr(stt_mod, "_get_translator", lambda settings, base_dir=Path("."): FakeTranslator())
    monkeypatch.setattr(stt_mod, "validate_edge_voices", lambda voice_names: (True, []))
    monkeypatch.setattr(stt_mod, "synthesize_edge_tts_sync", fake_synthesize_edge_tts_sync)


def test_mocked_full_pipeline_and_resume(tmp_path: Path, mocked_ai):
    sample = ensure_sample_video()
    work = tmp_path / "proj"
    make_work_config(work)
    settings = load_settings(work / "config")
    cfg_path = work / "config" / "settings.yaml"
    cfg_path.write_text(cfg_path.read_text(encoding="utf-8").replace("subtitle_mode: none", "subtitle_mode: soft"), encoding="utf-8")

    report = run_pipeline(video=str(sample), config_dir="config", job_id="e2e_mocked", base_dir=work)
    assert Path(report["output_video"]).exists()
    assert Path(report["khmer_srt"]).exists()

    db = get_db(settings, work)
    job = db.get_job("e2e_mocked")
    assert job["status"] == "COMPLETED"
    for stage in ("preflight", "extract_audio", "chunk", "transcribe", "diarize", "translate", "tts", "mix", "subtitles", "export"):
        assert db.stage_completed("e2e_mocked", stage), f"stage {stage} not completed"

    paths = get_job_paths(settings, "e2e_mocked", work)
    utterances = read_json(paths.transcripts_dir / "utterances.json")
    assert len(utterances) >= 2
    starts = [u["start_seconds"] for u in utterances]
    assert starts == sorted(starts)
    assert utterances[0]["start_seconds"] >= 0.0
    assert all(u["speaker_key"] != "SPEAKER_000" for u in utterances)

    translations = read_json(paths.translations_dir / "translated.json")
    assert translations and all("សួស្តី" in t["translated_text"] or "សូមអរគុណ" in t["translated_text"] for t in translations)

    manifest = read_json(paths.meta_dir / "tts_manifest.json")
    assert manifest and all(Path(m["tts_audio_path"]).exists() for m in manifest)
    assert all(m["sync_status"] in {"ok", "padded", "stretched", "needs_review"} for m in manifest)

    srt = Path(report["khmer_srt"]).read_text(encoding="utf-8")
    assert "សួស្តី" in srt
    assert "-->" in srt

    src_info = probe_media(sample)
    out_info = probe_media(report["output_video"])
    assert abs(src_info.duration_seconds - out_info.duration_seconds) < 0.5
    assert out_info.audio_codec == "aac"
    assert report["validation"]["duration_delta_seconds"] < 0.5
    assert any(s.get("codec_type") == "subtitle" for s in out_info.raw.get("streams", []))

    # Resume after interruption: all heavy stages must be skipped via SQLite checkpoints.
    import dubbing.transcription.whisper as whisper_mod
    monkeypatch = pytest.MonkeyPatch()
    def boom(*args, **kwargs):
        raise AssertionError("ASR should not re-run on resume")
    monkeypatch.setattr(whisper_mod, "transcribe_audio", boom)
    try:
        report2 = run_pipeline(video=str(sample), config_dir="config", job_id="e2e_mocked", base_dir=work)
    finally:
        monkeypatch.undo()
    assert Path(report2["output_video"]).exists()
    assert get_db(settings, work).get_job("e2e_mocked")["status"] == "COMPLETED"


def test_hard_subtitle_burn_in_export(tmp_path: Path, mocked_ai):
    sample = ensure_sample_video()
    work = tmp_path / "proj"
    make_work_config(work)
    cfg_path = work / "config" / "settings.yaml"
    cfg_path.write_text(cfg_path.read_text(encoding="utf-8").replace("subtitle_mode: none", "subtitle_mode: hard"), encoding="utf-8")
    report = run_pipeline(video=str(sample), config_dir="config", job_id="hardsub", base_dir=work)
    out = probe_media(report["output_video"])
    assert out.video_codec == "h264"
    assert abs(out.duration_seconds - probe_media(sample).duration_seconds) < 0.5
    assert out.audio_codec == "aac"


def test_diarization_failure_is_loud_no_silent_fallback(tmp_path: Path, monkeypatch):
    sample = ensure_sample_video()
    work = tmp_path / "proj"
    make_work_config(work)
    import dubbing.transcription.whisper as whisper_mod
    import dubbing.audio.diarization as diar_mod
    monkeypatch.setattr(whisper_mod, "transcribe_audio", fake_transcribe_audio)

    def deny(*args, **kwargs):
        raise RuntimeError("pyannote model access denied (HF token required)")

    monkeypatch.setattr(diar_mod, "diarize_audio", deny)
    with pytest.raises(RuntimeError, match="model access denied"):
        run_pipeline(video=str(sample), config_dir="config", job_id="diar_fail", base_dir=work)

    settings = load_settings(work / "config")
    db = get_db(settings, work)
    assert db.get_job("diar_fail")["status"] == "FAILED"
    stage = db.get_stage("diar_fail", "diarize", scope="chunk", scope_id="diar_fail_chunk_0000")
    assert stage and stage["status"] == "FAILED"
    paths = get_job_paths(settings, "diar_fail", work)
    assert not (paths.final_dir / "final_khmer_dubbed.mp4").exists()
    # No SPEAKER_000 fallback should be present in speakers table.
    assert all(s["speaker_key"] != "SPEAKER_000" for s in db.list_speakers("diar_fail"))


def test_cache_checksum_and_config_fingerprint_validation(tmp_path: Path):
    sample = ensure_sample_video()
    work = tmp_path / "proj"
    make_work_config(work)
    settings = load_settings(work / "config")
    jid = create_or_get_job(settings, sample, work, job_id="cachejob")
    stage_preflight(settings, jid, sample, work)
    ex1 = stage_extract(settings, jid, sample, work)
    assert ex1["skipped"] is False
    ex2 = stage_extract(settings, jid, sample, work)
    assert ex2["skipped"] is True

    # Corrupt cached WAV -> must re-extract.
    Path(ex2["audio_path"]).write_bytes(b"corrupted audio data")
    ex3 = stage_extract(settings, jid, sample, work)
    assert ex3["skipped"] is False

    chunks1 = stage_chunk(settings, jid, sample, work)
    assert len(chunks1) >= 2
    # Corrupt a chunk -> must regenerate that chunk only.
    target = Path(chunks1[0]["audio_path"])
    target.write_bytes(b"bad")
    chunks2 = stage_chunk(settings, jid, sample, work)
    assert len(chunks2) == len(chunks1)
    assert target.stat().st_size > 44

    # Changing config must NOT silently reuse stale cache.
    cfg_path = work / "config" / "settings.yaml"
    cfg_path.write_text(cfg_path.read_text(encoding="utf-8").replace("background_gain_db: -10", "background_gain_db: -12"), encoding="utf-8")
    with pytest.raises(RuntimeError, match="config fingerprint mismatch"):
        create_or_get_job(load_settings(work / "config"), sample, work, job_id="cachejob")
    assert get_db(settings, work).get_job("cachejob")["status"] == "NEEDS_REVIEW"
