from __future__ import annotations

import subprocess
from pathlib import Path

from dubbing.audio.mixer import build_dialogue_track, mix_dialogue_with_background
from dubbing.config import load_settings
from dubbing.media.chunker import make_chunks
from dubbing.media.extractor import make_silence, probe_duration_seconds
from dubbing.media.probe import probe_media
from dubbing.pipeline.orchestrator import create_or_get_job, stage_preflight, stage_extract, stage_chunk
from dubbing.pipeline.project import get_db, get_job_paths
from dubbing.subtitles.srt import SRTEntry, render_srt


def ffprobe_duration(path: Path) -> float:
    cmd = ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(path)]
    p = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return float(p.stdout.strip())


def ensure_sample_video() -> Path:
    """Generate a tiny synthetic video with audio; never commit binary media."""
    root = Path(__file__).resolve().parents[2]
    fx = root / "tests" / "fixtures"
    fx.mkdir(parents=True, exist_ok=True)
    video = fx / "sample.mp4"
    if video.exists() and ffprobe_duration(video) > 5:
        return video
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "lavfi", "-i", "testsrc=size=320x240:rate=15",
        "-f", "lavfi", "-i", "sine=frequency=440:duration=6",
        "-t", "6",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(video),
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    return video


def make_work_config(work: Path, voice_validation: bool = False) -> None:
    (work / "config").mkdir(parents=True, exist_ok=True)
    (work / "config" / "settings.yaml").write_text(f"""
project:
  data_dir: ./data
  output_dir: ./output
  log_dir: ./logs
audio:
  chunk_minutes: 0.04
  chunk_overlap_seconds: 0.5
  sample_rate: 16000
  channels: 1
separation:
  enabled: false
  mode: voiceover
mixing:
  background_gain_db: -10
tts:
  validate_voices_on_start: {str(voice_validation).lower()}
  max_retries: 1
export:
  video_codec: copy
  audio_codec: aac
  audio_bitrate: 64k
  subtitle_mode: none
""", encoding="utf-8")
    (work / "config" / "voices.yaml").write_text(
        "voices: {male: {provider: edge_tts, voice: km-KH-PisethNeural}, female: {provider: edge_tts, voice: km-KH-SreymomNeural}}\n",
        encoding="utf-8",
    )
    (work / "config" / "models.yaml").write_text("providers: {}\n", encoding="utf-8")


def test_ffmpeg_extract_chunk_and_export_timestamps(tmp_path: Path):
    sample = ensure_sample_video()
    work = tmp_path / "proj"
    make_work_config(work)

    settings = load_settings(work / "config")
    jid = create_or_get_job(settings, sample, base_dir=work, job_id="testjob")
    info = stage_preflight(settings, jid, sample, base_dir=work)
    assert info["duration_seconds"] > 0

    ex = stage_extract(settings, jid, sample, base_dir=work)
    src_audio = Path(ex["audio_path"])
    assert src_audio.exists() and src_audio.stat().st_size > 44

    chunks = stage_chunk(settings, jid, sample, base_dir=work)
    assert len(chunks) >= 2
    assert chunks[0]["start_seconds"] == 0.0
    assert abs(chunks[-1]["end_seconds"] - info["duration_seconds"]) < 0.5
    assert chunks[1]["start_seconds"] < chunks[0]["end_seconds"]  # overlap exists

    paths = get_job_paths(settings, jid, base_dir=work)
    mixed = paths.work_dir / "mixed.wav"
    make_silence(mixed, info["duration_seconds"], sample_rate=16000, channels=1)
    out = paths.final_dir / "final_khmer_dubbed.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-v", "error", "-i", str(sample), "-i", str(mixed),
        "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac",
        "-t", str(info["duration_seconds"]), str(out),
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    assert out.exists()
    assert abs(ffprobe_duration(sample) - ffprobe_duration(out)) < 0.5


def test_sqlite_checkpoint_resume_skips_completed(tmp_path: Path):
    sample = ensure_sample_video()
    work = tmp_path / "proj"
    make_work_config(work)
    settings = load_settings(work / "config")
    job_id = "resumejob"
    create_or_get_job(settings, sample, base_dir=work, job_id=job_id)
    stage_preflight(settings, job_id, sample, base_dir=work)
    stage_extract(settings, job_id, sample, base_dir=work)
    chunks1 = stage_chunk(settings, job_id, sample, base_dir=work)
    ex2 = stage_extract(settings, job_id, sample, base_dir=work)
    chunks2 = stage_chunk(settings, job_id, sample, base_dir=work)
    assert ex2.get("skipped") is True
    assert len(chunks1) == len(chunks2)
    db = get_db(settings, base_dir=work)
    assert db.stage_completed(job_id, "extract_audio")
    assert db.stage_completed(job_id, "chunk")


def test_audio_mixing_and_khmer_srt(tmp_path: Path):
    src = tmp_path / "bg.wav"
    tone = tmp_path / "tone.wav"
    dlg = tmp_path / "dialogue.wav"
    mixed = tmp_path / "mixed.wav"
    make_silence(src, 3.0, sample_rate=16000, channels=1)
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "sine=f=330:d=0.5", "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", str(tone)], check=True, capture_output=True)
    build_dialogue_track([{"path": tone, "start_seconds": 1.0}], 3.0, dlg, sample_rate=16000, channels=1)
    assert abs(probe_duration_seconds(dlg) - 3.0) < 0.05
    mix_dialogue_with_background(dlg, src, mixed, mode="voiceover", background_gain_db=-10, ducking_enabled=True, sample_rate=16000, channels=1)
    assert abs(probe_duration_seconds(mixed) - 3.0) < 0.1

    srt = render_srt([SRTEntry(1, 1.0, 2.5, "សួស្តី បង")], max_chars=42, max_lines=2)
    assert "00:00:01,000 --> 00:00:02,500" in srt
    assert "សួស្តី បង" in srt


def test_chunk_timestamps_global_continuity():
    chunks = make_chunks(125.0, chunk_minutes=1.0, overlap_seconds=5.0, min_chunk_seconds=10.0)
    assert chunks[0].start_seconds == 0.0
    assert chunks[-1].end_seconds == 125.0
    for a, b in zip(chunks, chunks[1:]):
        assert b.start_seconds < a.end_seconds  # overlap
