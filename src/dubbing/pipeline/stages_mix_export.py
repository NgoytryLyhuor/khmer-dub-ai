from __future__ import annotations

from pathlib import Path

from rich.console import Console

from dubbing.audio.mixer import build_dialogue_track, mix_dialogue_with_background
from dubbing.config import Settings
from dubbing.media.probe import probe_media
from dubbing.pipeline.project import get_db, get_job_paths
from dubbing.subtitles.srt import SRTEntry, render_srt
from dubbing.utils import atomic_write_json, read_json, run_cmd

console = Console()


def stage_mix(settings: Settings, job_id: str, video_path: Path, base_dir: Path = Path(".")) -> dict:
    db = get_db(settings, base_dir)
    paths = get_job_paths(settings, job_id, base_dir)
    media = probe_media(video_path)
    manifest = read_json(paths.meta_dir / "tts_manifest.json", default=[]) or []
    utterance_audios = []
    skipped_failed = 0
    for item in manifest:
        p = item.get("tts_audio_path")
        if p and Path(p).exists():
            utterance_audios.append({"path": p, "start_seconds": float(item.get("start_seconds", 0.0)), "gain_db": settings.mixing.dialogue_gain_db})
        elif item.get("sync_status") == "failed" or item.get("tts_error"):
            skipped_failed += 1

    db.set_stage(job_id, "mix", "RUNNING", message=f"{len(utterance_audios)} dialogue clips, {skipped_failed} failed TTS skipped")
    if skipped_failed:
        db.log("warning", f"{skipped_failed} utterances had failed/missing TTS and were omitted from the mix", job_id=job_id)
        console.print(f"[yellow]Warning: {skipped_failed} failed/missing TTS clips omitted from dialogue track.[/yellow]")
    if not utterance_audios:
        db.set_stage(job_id, "mix", "FAILED", message="No valid TTS clips to mix")
        raise RuntimeError("No valid TTS clips available for mixing. Run TTS stage and check errors.")
    dialogue_track = paths.work_dir / "dialogue.wav"
    build_dialogue_track(utterance_audios, total_duration=media.duration_seconds, output_path=dialogue_track, sample_rate=settings.audio.sample_rate, channels=settings.audio.channels)

    # Background source selection:
    # - original_plus_dub keeps the full original soundtrack (including Chinese speech).
    # - replace_dialogue and voiceover prefer Demucs accompaniment so Chinese vocals do
    #   not bleed through; they fall back to original audio when separation is unavailable.
    bg = None
    if settings.separation.mode != "original_plus_dub":
        for c in [paths.separated_dir / "accompaniment.wav", paths.separated_dir / "no_vocals.wav", paths.audio_dir / "accompaniment.wav"]:
            if c.exists():
                bg = c
                break
    if bg is None:
        bg = paths.audio_dir / "source.wav"

    mixed = paths.work_dir / "mixed.wav"
    mix_dialogue_with_background(
        dialogue_track,
        bg,
        mixed,
        mode=settings.separation.mode,
        dialogue_gain_db=0.0,
        background_gain_db=settings.mixing.background_gain_db,
        ducking_enabled=settings.mixing.ducking_enabled,
        sample_rate=settings.audio.sample_rate,
        channels=settings.audio.channels,
    )
    status = "NEEDS_REVIEW" if skipped_failed else "COMPLETED"
    db.set_stage(job_id, "mix", status, message=f"{mixed} ({skipped_failed} skipped TTS)")
    return {"dialogue_track": str(dialogue_track), "mixed_audio": str(mixed), "background": str(bg) if bg else None, "skipped_failed_tts": skipped_failed}


def stage_subtitles(settings: Settings, job_id: str, base_dir: Path = Path(".")) -> dict:
    db = get_db(settings, base_dir)
    paths = get_job_paths(settings, job_id, base_dir)
    translated = read_json(paths.translations_dir / "translated.json", default=[]) or []
    utterances = read_json(paths.transcripts_dir / "utterances.json", default=[]) or []
    by_id = {u.get("id"): u for u in utterances}

    entries = []
    for i, t in enumerate(translated, start=1):
        u = by_id.get(t.get("utterance_id"), {})
        start = float(t.get("start_seconds", u.get("start_seconds", 0.0)))
        end = float(t.get("end_seconds", u.get("end_seconds", start)))
        entries.append(SRTEntry(index=i, start_seconds=start, end_seconds=end, text=str(t.get("translated_text", "")).strip()))
    kh_srt = render_srt(entries, max_chars=settings.subtitles.max_chars_per_line, max_lines=settings.subtitles.max_lines)
    kh_path = paths.subtitles_dir / "khmer.srt"
    kh_path.write_text(kh_srt, encoding="utf-8")

    zh_entries = []
    for i, u in enumerate(utterances, start=1):
        zh_entries.append(SRTEntry(index=i, start_seconds=float(u.get("start_seconds", 0.0)), end_seconds=float(u.get("end_seconds", 0.0)), text=str(u.get("source_text", ""))))
    zh_path = paths.subtitles_dir / "chinese.srt"
    zh_path.write_text(render_srt(zh_entries, max_chars=60, max_lines=2), encoding="utf-8")

    bi_entries = []
    for i, t in enumerate(translated, start=1):
        u = by_id.get(t.get("utterance_id"), {})
        start = float(t.get("start_seconds", u.get("start_seconds", 0.0)))
        end = float(t.get("end_seconds", u.get("end_seconds", start)))
        txt = (str(t.get("translated_text", "")).strip() + "\n" + str(u.get("source_text", "")).strip()).strip()
        bi_entries.append(SRTEntry(index=i, start_seconds=start, end_seconds=end, text=txt))
    bi_path = paths.subtitles_dir / "bilingual.srt"
    bi_path.write_text(render_srt(bi_entries, max_chars=60, max_lines=2), encoding="utf-8")

    db.set_stage(job_id, "subtitles", "COMPLETED", message=str(kh_path))
    return {"khmer_srt": str(kh_path), "chinese_srt": str(zh_path), "bilingual_srt": str(bi_path)}


def stage_export(settings: Settings, job_id: str, video_path: Path, base_dir: Path = Path(".")) -> dict:
    db = get_db(settings, base_dir)
    paths = get_job_paths(settings, job_id, base_dir)
    mixed = paths.work_dir / "mixed.wav"
    if not mixed.exists():
        raise RuntimeError("Mixed audio not found. Run mix stage first.")
    out_video = paths.final_dir / "final_khmer_dubbed.mp4"
    out_audio = paths.final_dir / "final_khmer_audio.m4a"
    kh_srt = paths.subtitles_dir / "khmer.srt"

    db.set_stage(job_id, "export", "RUNNING", message="muxing")

    run_cmd(["ffmpeg", "-y", "-v", "error", "-i", str(mixed), "-c:a", "aac", "-b:a", settings.export.audio_bitrate, str(out_audio)])

    burn_in = settings.export.subtitle_mode == "hard" or settings.subtitles.burn_in
    soft_sub = (not burn_in and settings.export.subtitle_mode == "soft" and kh_srt.exists())
    video_codec = settings.export.video_codec
    cmd = ["ffmpeg", "-y", "-v", "error", "-i", str(video_path), "-i", str(mixed)]
    if soft_sub:
        cmd += ["-i", str(kh_srt)]
    if burn_in:
        if not kh_srt.exists():
            db.set_stage(job_id, "export", "FAILED", message="Hard subtitle burn-in requested but khmer.srt is missing")
            raise RuntimeError("Hard subtitle burn-in requested but khmer.srt is missing.")
        # -vf requires video re-encoding; copy mode cannot be used with filters.
        video_codec = "libx264"
        vf_path = str(kh_srt.resolve()).replace("\\", "/").replace(":", "\\:").replace("'", "\\'")
        cmd += ["-vf", f"subtitles='{vf_path}':force_style='FontName={settings.subtitles.font_name}'"]
    cmd += [
        "-map", "0:v:0",
        "-map", "1:a:0",
        "-c:v", video_codec,
        "-c:a", settings.export.audio_codec,
        "-b:a", settings.export.audio_bitrate,
        "-t", str(probe_media(video_path).duration_seconds),
    ]
    if soft_sub:
        cmd += ["-map", "2:0", "-c:s", "mov_text", "-metadata:s:s:0", "language=khm"]
    cmd += [str(out_video)]
    run_cmd(cmd)

    final_srt = paths.final_dir / "final_khmer.srt"
    if kh_srt.exists():
        final_srt.write_text(kh_srt.read_text(encoding="utf-8"), encoding="utf-8")

    # Validate output with ffprobe (duration + audio stream presence).
    src_info = probe_media(video_path)
    out_info = probe_media(out_video)
    duration_delta = abs(float(src_info.duration_seconds) - float(out_info.duration_seconds))
    if not out_info.audio_codec:
        db.set_stage(job_id, "export", "FAILED", message="Exported video has no audio stream")
        raise RuntimeError("Export validation failed: exported video has no audio stream")
    if duration_delta > 0.5:
        db.set_stage(job_id, "export", "FAILED", message=f"Duration mismatch {duration_delta:.3f}s")
        raise RuntimeError(f"Export validation failed: duration delta {duration_delta:.3f}s exceeds 0.5s")
    report = {
        "job_id": job_id,
        "input_video": str(video_path),
        "output_video": str(out_video),
        "output_audio": str(out_audio),
        "khmer_srt": str(final_srt) if final_srt.exists() else None,
        "validation": {
            "input_duration_seconds": src_info.duration_seconds,
            "output_duration_seconds": out_info.duration_seconds,
            "duration_delta_seconds": duration_delta,
            "output_audio_codec": out_info.audio_codec,
            "output_video_codec": out_info.video_codec,
        },
    }
    atomic_write_json(paths.final_dir / "report.json", report)
    from dubbing.utils import sha256_file
    db.record_output(job_id, "video", str(out_video), checksum=sha256_file(out_video))
    if final_srt.exists():
        db.record_output(job_id, "srt", str(final_srt), checksum=sha256_file(final_srt))
    db.set_stage(job_id, "export", "COMPLETED", message=f"{out_video} (delta={duration_delta:.3f}s)")
    db.upsert_job_status(job_id, "COMPLETED")
    return report
