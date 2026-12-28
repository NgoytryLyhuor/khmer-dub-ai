from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from dubbing.config import load_settings, ensure_project_dirs
from dubbing.doctor import print_report, run_doctor
from dubbing.pipeline.orchestrator import (
    create_or_get_job,
    inspect_video,
    stage_chunk,
    stage_diarize,
    stage_extract,
    stage_preflight,
    stage_separate,
    stage_transcribe,
)
from dubbing.pipeline.stages_translate_tts import stage_translate, stage_tts
from dubbing.pipeline.stages_mix_export import stage_export, stage_mix, stage_subtitles
from dubbing.pipeline.project import get_db, get_job_paths, load_voices_config
from dubbing.utils import read_json

app = typer.Typer(help="Khmer AI dubbing CLI (local-first)")
console = Console()


def _settings(config_dir: str = "config"):
    return load_settings(config_dir)


def run_pipeline(
    video: str,
    config_dir: str = "config",
    job_id: Optional[str] = None,
    limit_chunks: Optional[int] = None,
    skip_separation: bool = False,
    skip_diarization: bool = False,
    skip_translation: bool = False,
    skip_tts: bool = False,
    skip_mix: bool = False,
    skip_export: bool = False,
    base_dir: Path = Path("."),
) -> dict:
    """Internal pipeline runner (callable from code/tests)."""
    base_dir = Path(base_dir)
    settings = _settings(base_dir / config_dir)
    ensure_project_dirs(settings, base_dir)
    video_path = Path(video).resolve()
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    jid = create_or_get_job(settings, video_path, base_dir, job_id=job_id)
    db = get_db(settings, base_dir)
    db.upsert_job_status(jid, "RUNNING")
    console.print(f"[bold]Job:[/bold] {jid}")
    console.print(f"[bold]Video:[/bold] {video_path}")

    try:
        stage_preflight(settings, jid, video_path, base_dir)
        stage_extract(settings, jid, video_path, base_dir)
        chunks = stage_chunk(settings, jid, video_path, base_dir)
        console.print(f"Chunks: {len(chunks)}")

        if skip_separation:
            db.set_stage(jid, "separate", "NEEDS_REVIEW", message="Skipped by user")
            console.print("[yellow]Skipping separation by request.[/yellow]")
        else:
            stage_separate(settings, jid, base_dir)

        stage_transcribe(settings, jid, base_dir, limit_chunks=limit_chunks)

        if skip_diarization:
            console.print("[yellow]Skipping diarization by request (--skip-diarization). Using SPEAKER_000 fallback (explicit).[/yellow]")
            db.upsert_speaker(jid, "SPEAKER_000", display_name="Speaker 0", voice_provider="edge_tts",
                              voice_name=load_voices_config(base_dir / "config").get("voices", {}).get("female", {}).get("voice", "km-KH-SreymomNeural"))
            db.set_stage(jid, "diarize", "NEEDS_REVIEW", message="Skipped by user; explicit single-speaker fallback")
            paths = get_job_paths(settings, jid, base_dir)
            utterances = read_json(paths.transcripts_dir / "utterances.json", default=[]) or []
            for utt in utterances:
                utt["speaker_key"] = "SPEAKER_000"
                db.upsert_utterance(utt)
            from dubbing.utils import atomic_write_json
            atomic_write_json(paths.transcripts_dir / "utterances.json", utterances)
        else:
            stage_diarize(settings, jid, base_dir, limit_chunks=limit_chunks)

        if not skip_translation:
            stage_translate(settings, jid, base_dir, limit=limit_chunks * 50 if limit_chunks else None)
        if not skip_tts:
            stage_tts(settings, jid, base_dir, limit=limit_chunks * 50 if limit_chunks else None)
        if not skip_mix:
            stage_mix(settings, jid, video_path, base_dir)
        stage_subtitles(settings, jid, base_dir)
        report = {"job_id": jid, "video": str(video_path)}
        if not skip_export:
            report = stage_export(settings, jid, video_path, base_dir)
            console.print("[green]Export completed.[/green]")
            console.print_json(json.dumps(report, ensure_ascii=False))
        else:
            db.upsert_job_status(jid, "COMPLETED")
            console.print("[green]Pipeline completed (export skipped).[/green]")
        return report
    except Exception as e:
        db.upsert_job_status(jid, "FAILED", error=str(e))
        db.add_error(str(e), job_id=jid, stage="pipeline")
        raise


@app.command()
def doctor(config_dir: str = "config"):
    """Check system dependencies and hardware."""
    settings = _settings(config_dir)
    ensure_project_dirs(settings)
    report = run_doctor(Path(settings.project.data_dir))
    print_report(report)


@app.command("inspect")
def inspect_cmd(video: str):
    """Inspect a video file with ffprobe."""
    info = inspect_video(Path(video))
    console.print_json(json.dumps(info, ensure_ascii=False))


@app.command()
def run(
    video: str,
    config_dir: str = "config",
    job_id: Optional[str] = typer.Option(None, help="Custom job id"),
    limit_chunks: Optional[int] = typer.Option(None, help="Process only first N chunks (preview/debug)"),
    skip_separation: bool = typer.Option(False, help="Skip Demucs separation"),
    skip_diarization: bool = typer.Option(False, help="Skip diarization (EXPLICIT single-speaker fallback)"),
    skip_translation: bool = typer.Option(False, help="Skip translation stage"),
    skip_tts: bool = typer.Option(False, help="Skip TTS stage"),
    skip_mix: bool = typer.Option(False, help="Skip mixing stage"),
    skip_export: bool = typer.Option(False, help="Skip final export"),
):
    """Run the dubbing pipeline for a video."""
    try:
        run_pipeline(video=video, config_dir=config_dir, job_id=job_id, limit_chunks=limit_chunks,
                     skip_separation=skip_separation, skip_diarization=skip_diarization,
                     skip_translation=skip_translation, skip_tts=skip_tts, skip_mix=skip_mix, skip_export=skip_export)
    except Exception as e:
        console.print(f"[red]Pipeline failed:[/red] {e}")
        raise typer.Exit(code=1)


@app.command()
def preview(
    video: str,
    start: float = 0.0,
    duration: float = 180.0,
    config_dir: str = "config",
):
    """Create a quick preview project for the first N seconds (uses clip copy)."""
    import subprocess, uuid
    settings = _settings(config_dir)
    ensure_project_dirs(settings)
    src = Path(video).resolve()
    if not src.exists():
        raise typer.BadParameter(f"Video not found: {src}")
    previews_dir = Path(settings.project.output_dir) / "previews"
    previews_dir.mkdir(parents=True, exist_ok=True)
    clip = previews_dir / f"{src.stem}_preview_{int(start)}_{int(duration)}.mp4"
    if not clip.exists():
        cmd = ["ffmpeg", "-y", "-v", "error", "-ss", str(start), "-t", str(duration), "-i", str(src), "-c", "copy", str(clip)]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            cmd = ["ffmpeg", "-y", "-v", "error", "-ss", str(start), "-t", str(duration), "-i", str(src), "-c:v", "libx264", "-c:a", "aac", str(clip)]
            proc2 = subprocess.run(cmd, capture_output=True, text=True)
            if proc2.returncode != 0:
                raise typer.BadParameter(f"Failed to create preview clip: {proc2.stderr[-500:]}")
    console.print(f"Preview clip: {clip}")
    jid = f"preview_{src.stem[:20]}_{uuid.uuid4().hex[:6]}"
    # Preview defaults: skip separation for speed; diarization/translation/tts depend on installed deps/keys.
    run_pipeline(video=str(clip), config_dir=config_dir, job_id=jid, limit_chunks=2, skip_separation=True)


@app.command()
def status(job_id: str, config_dir: str = "config"):
    """Show job status."""
    settings = _settings(config_dir)
    db = get_db(settings)
    job = db.get_job(job_id)
    if not job:
        raise typer.BadParameter(f"Job not found: {job_id}")
    console.print_json(json.dumps(job, ensure_ascii=False))
    with db.session() as conn:
        rows = conn.execute("SELECT stage, scope, scope_id, status, message, updated_at FROM processing_stages WHERE job_id=? ORDER BY updated_at DESC LIMIT 50", (job_id,)).fetchall()
    table = Table(title=f"Stages for {job_id}")
    table.add_column("stage"); table.add_column("scope"); table.add_column("status"); table.add_column("message")
    for r in rows:
        table.add_row(str(r["stage"]), f"{r['scope']}:{r['scope_id']}", str(r["status"]), str((r["message"] or "")[:120]))
    console.print(table)


@app.command()
def resume(job_id: str, config_dir: str = "config"):
    """Resume an interrupted job."""
    settings = _settings(config_dir)
    db = get_db(settings)
    job = db.get_job(job_id)
    if not job:
        raise typer.BadParameter(f"Job not found: {job_id}")
    video = job["input_video"]
    console.print(f"Resuming {job_id} with video {video}")
    run_pipeline(video=video, config_dir=config_dir, job_id=job_id)


@app.command()
def speakers(job_id: str, config_dir: str = "config", set_voice: Optional[str] = typer.Option(None, help="Format SPEAKER_001=km-KH-PisethNeural"), gender: Optional[str] = typer.Option(None, help="male|female when used with --set-voice")):
    """List or update speaker mappings."""
    settings = _settings(config_dir)
    db = get_db(settings)
    if set_voice:
        if "=" not in set_voice:
            raise typer.BadParameter("Use --set-voice SPEAKER_001=km-KH-PisethNeural")
        spk, voice = set_voice.split("=", 1)
        db.upsert_speaker(job_id, spk.strip(), voice_provider="edge_tts", voice_name=voice.strip(), gender_hint=gender, is_locked=True)
        console.print(f"Updated {spk} -> {voice}")
    rows = db.list_speakers(job_id)
    table = Table(title=f"Speakers for {job_id}")
    table.add_column("speaker"); table.add_column("name"); table.add_column("gender"); table.add_column("voice"); table.add_column("locked")
    for r in rows:
        table.add_row(str(r["speaker_key"]), str(r.get("display_name") or ""), str(r.get("gender_hint") or ""), str(r.get("voice_name") or ""), str(r.get("is_locked")))
    console.print(table)


@app.command()
def review(job_id: str, config_dir: str = "config"):
    """Show translation/TTS items needing review."""
    settings = _settings(config_dir)
    paths = get_job_paths(settings, job_id)
    translated = read_json(paths.translations_dir / "translated.json", default=[]) or []
    manifest = read_json(paths.meta_dir / "tts_manifest.json", default=[]) or []
    needs = [m for m in manifest if m.get("sync_status") in {"needs_review", "failed"}]
    console.print(f"Translated items: {len(translated)}")
    console.print(f"Needs review/failed TTS: {len(needs)}")
    for item in needs[:50]:
        console.print_json(json.dumps({
            "utterance_id": item.get("utterance_id"),
            "speaker_key": item.get("speaker_key"),
            "source_text": item.get("source_text"),
            "translated_text": item.get("translated_text"),
            "sync_status": item.get("sync_status"),
            "tts_error": item.get("tts_error"),
        }, ensure_ascii=False))


@app.command()
def export(job_id: str, video: Optional[str] = None, config_dir: str = "config"):
    """Export final video for an existing job."""
    settings = _settings(config_dir)
    db = get_db(settings)
    job = db.get_job(job_id)
    if not job and not video:
        raise typer.BadParameter("Job not found; provide --video")
    video_path = Path(video or job["input_video"])
    report = stage_export(settings, job_id, video_path)
    console.print_json(json.dumps(report, ensure_ascii=False))


def main():
    app()


if __name__ == "__main__":
    main()
