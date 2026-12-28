from __future__ import annotations

import asyncio
import uuid
from pathlib import Path
from typing import Any

from rich.console import Console

from dubbing.audio.speaker_manager import load_diarization_json
from dubbing.config import Settings
from dubbing.media.chunker import make_chunks
from dubbing.media.extractor import extract_audio, extract_chunk_audio
from dubbing.media.probe import probe_media, format_duration
from dubbing.models import file_fingerprint, config_fingerprint
from dubbing.pipeline.project import get_db, get_job_paths
from dubbing.utils import atomic_write_json, read_json, sha256_file

console = Console()


def _new_job_id(video_path: Path) -> str:
    stamp = uuid.uuid4().hex[:8]
    return f"job_{video_path.stem[:24]}_{stamp}"


def create_or_get_job(settings: Settings, video_path: Path, base_dir: Path = Path("."), job_id: str | None = None) -> str:
    db = get_db(settings, base_dir)
    video_path = video_path.resolve()
    job_id = job_id or _new_job_id(video_path)
    existing = db.get_job(job_id)
    input_fp = file_fingerprint(video_path)
    cfg_fp = config_fingerprint(settings.model_dump())
    if not existing:
        db.create_job(
            job_id=job_id,
            input_video=str(video_path),
            status="PENDING",
            profile=settings.hardware.profile,
            input_fingerprint=input_fp,
            config_fingerprint=cfg_fp,
        )
    else:
        if existing.get("input_fingerprint") and existing["input_fingerprint"] != input_fp:
            db.upsert_job_status(job_id, "NEEDS_REVIEW", error="Input video fingerprint changed; create a new job or explicitly reconcile cache.")
            raise RuntimeError(f"Job {job_id} input fingerprint mismatch. The source video changed. Create a new job to avoid corrupt reuse.")
        if existing.get("config_fingerprint") and existing["config_fingerprint"] != cfg_fp:
            db.upsert_job_status(job_id, "NEEDS_REVIEW", error="Config fingerprint changed; cached results may be stale.")
            db.log("warning", "Config fingerprint mismatch; refusing to reuse stale cache.", job_id=job_id,
                   data={"old": existing.get("config_fingerprint"), "new": cfg_fp})
            raise RuntimeError(
                f"Job {job_id} config fingerprint mismatch. The settings changed since this job was created. "
                "Create a new job to avoid reusing incompatible cached artifacts."
            )
    return job_id


def inspect_video(video_path: Path) -> dict[str, Any]:
    info = probe_media(video_path)
    return info.model_dump()


def stage_preflight(settings: Settings, job_id: str, video_path: Path, base_dir: Path = Path(".")) -> dict[str, Any]:
    db = get_db(settings, base_dir)
    paths = get_job_paths(settings, job_id, base_dir)
    db.set_stage(job_id, "preflight", "RUNNING", message="Inspecting media")
    info = probe_media(video_path)
    atomic_write_json(paths.meta_dir / "media_info.json", info.model_dump())
    import shutil
    free_gb = shutil.disk_usage(paths.root).free / (1024**3)
    min_gb = max(10.0, (info.size_bytes or 0) / (1024**3) * 3)
    if free_gb < min_gb:
        db.set_stage(job_id, "preflight", "FAILED", message=f"Low disk space: {free_gb:.1f}GB free, need ~{min_gb:.1f}GB")
        raise RuntimeError(f"Insufficient disk space: {free_gb:.1f}GB free, need about {min_gb:.1f}GB")
    if not info.audio_codec:
        db.set_stage(job_id, "preflight", "FAILED", message="No audio stream found")
        raise RuntimeError("Input video has no audio stream.")
    db.set_stage(job_id, "preflight", "COMPLETED", message=f"duration={format_duration(info.duration_seconds)} audio={info.audio_codec}")
    return info.model_dump()


def stage_extract(settings: Settings, job_id: str, video_path: Path, base_dir: Path = Path(".")) -> dict[str, Any]:
    db = get_db(settings, base_dir)
    paths = get_job_paths(settings, job_id, base_dir)
    source_audio = paths.audio_dir / "source.wav"
    recorded = db.get_output(job_id, "source_audio")
    if (db.stage_completed(job_id, "extract_audio") and source_audio.exists()
            and source_audio.stat().st_size > 44 and recorded and recorded.get("checksum")
            and sha256_file(source_audio) == recorded["checksum"]):
        return {"audio_path": str(source_audio), "skipped": True}
    if recorded and recorded.get("checksum") and source_audio.exists():
        db.log("warning", "Cached source.wav checksum mismatch; re-extracting", job_id=job_id)
        console.print("[yellow]Cached source audio checksum mismatch; re-extracting.[/yellow]")
    db.set_stage(job_id, "extract_audio", "RUNNING", message="Extracting source audio")
    extract_audio(video_path, source_audio, sample_rate=settings.audio.sample_rate, channels=settings.audio.channels)
    db.record_output(job_id, "source_audio", str(source_audio), checksum=sha256_file(source_audio))
    db.set_stage(job_id, "extract_audio", "COMPLETED", message=str(source_audio))
    return {"audio_path": str(source_audio), "skipped": False}


def stage_chunk(settings: Settings, job_id: str, video_path: Path, base_dir: Path = Path(".")) -> list[dict[str, Any]]:
    db = get_db(settings, base_dir)
    paths = get_job_paths(settings, job_id, base_dir)
    info = probe_media(video_path)
    chunk_len = max(1.0, float(settings.audio.chunk_minutes) * 60.0)
    min_tail = min(30.0, max(1.0, chunk_len / 3.0))
    chunks = make_chunks(info.duration_seconds, chunk_minutes=settings.audio.chunk_minutes,
                         overlap_seconds=settings.audio.chunk_overlap_seconds, min_chunk_seconds=min_tail)
    db.set_stage(job_id, "chunk", "RUNNING", message=f"{len(chunks)} chunks")
    source_audio = paths.audio_dir / "source.wav"
    existing_chunks = {r["chunk_index"]: r for r in db.list_chunks(job_id)}
    out = []
    for c in chunks:
        chunk_id = f"{job_id}_chunk_{c.chunk_index:04d}"
        chunk_audio = paths.chunks_dir / f"{chunk_id}.wav"
        existing_chunk = existing_chunks.get(c.chunk_index)
        spec_matches = (
            existing_chunk is not None
            and abs(float(existing_chunk.get("start_seconds", -1)) - c.start_seconds) < 0.001
            and abs(float(existing_chunk.get("end_seconds", -1)) - c.end_seconds) < 0.001
            and abs(float(existing_chunk.get("overlap_seconds", -1)) - c.overlap_seconds) < 0.001
        )
        checksum_valid = bool(
            existing_chunk and existing_chunk.get("checksum")
            and chunk_audio.exists() and sha256_file(chunk_audio) == existing_chunk["checksum"]
        )
        if not (db.stage_completed(job_id, "chunk_audio", scope="chunk", scope_id=chunk_id)
                and chunk_audio.exists() and chunk_audio.stat().st_size > 44 and spec_matches and checksum_valid):
            db.set_stage(job_id, "chunk_audio", "RUNNING", scope="chunk", scope_id=chunk_id, message="extracting chunk")
            extract_chunk_audio(source_audio, chunk_audio, c, sample_rate=settings.audio.sample_rate, channels=settings.audio.channels)
            db.set_stage(job_id, "chunk_audio", "COMPLETED", scope="chunk", scope_id=chunk_id)
            checksum = sha256_file(chunk_audio)
        else:
            checksum = existing_chunk["checksum"]
        db.upsert_chunk(chunk_id, job_id, c.chunk_index, c.start_seconds, c.end_seconds, c.overlap_seconds, str(chunk_audio), "COMPLETED", checksum=checksum)
        out.append({"chunk_id": chunk_id, **c.model_dump(), "audio_path": str(chunk_audio)})
    atomic_write_json(paths.meta_dir / "chunks.json", out)
    db.set_stage(job_id, "chunk", "COMPLETED", message=f"{len(chunks)} chunks")
    return out


def stage_separate(settings: Settings, job_id: str, base_dir: Path = Path(".")) -> dict[str, Any]:
    """Optional Demucs separation. On failure, records error and falls back to original audio when configured."""
    from dubbing.audio.separator import separate_vocals_demucs

    db = get_db(settings, base_dir)
    paths = get_job_paths(settings, job_id, base_dir)
    source_audio = paths.audio_dir / "source.wav"
    vocals = paths.separated_dir / "vocals.wav"
    accompaniment = paths.separated_dir / "accompaniment.wav"

    if not settings.separation.enabled:
        db.set_stage(job_id, "separate", "COMPLETED", message="Separation disabled by config")
        return {"enabled": False, "vocals": None, "accompaniment": None}

    if db.stage_completed(job_id, "separate") and vocals.exists() and accompaniment.exists():
        return {"enabled": True, "skipped": True, "vocals": str(vocals), "accompaniment": str(accompaniment)}

    demucs_device = "cpu"
    if settings.hardware.prefer_gpu:
        try:
            import torch  # type: ignore
            if torch.cuda.is_available():
                demucs_device = "cuda"
        except Exception:
            pass

    db.set_stage(job_id, "separate", "RUNNING", message=f"Demucs model={settings.separation.model} device={demucs_device}")
    try:
        result = separate_vocals_demucs(
            input_audio=source_audio,
            output_dir=paths.separated_dir,
            model=settings.separation.model,
            device=demucs_device,
            shifts=settings.separation.shifts,
            overlap=settings.separation.overlap,
        )
        if not result.get("accompaniment") or not Path(result["accompaniment"]).exists():
            raise RuntimeError("Demucs completed but accompaniment file was not produced")
        db.set_stage(job_id, "separate", "COMPLETED", message=str(result.get("accompaniment")))
        return {"enabled": True, "skipped": False, **{k: str(v) if v else None for k, v in result.items()}}
    except Exception as e:
        db.add_error(str(e), job_id=job_id, stage="separate")
        if settings.separation.keep_original_on_failure:
            db.set_stage(job_id, "separate", "NEEDS_REVIEW", message=f"Separation failed, fallback to original audio: {e}")
            console.print(f"[yellow]Demucs separation failed; falling back to original audio:[/yellow] {e}")
            return {"enabled": True, "failed": True, "error": str(e), "vocals": None, "accompaniment": None}
        db.set_stage(job_id, "separate", "FAILED", message=str(e))
        raise


def _load_chunk_manifest(paths) -> list[dict[str, Any]]:
    return read_json(paths.meta_dir / "chunks.json", default=[]) or []


def stage_transcribe(settings: Settings, job_id: str, base_dir: Path = Path("."), limit_chunks: int | None = None) -> list[dict[str, Any]]:
    from dubbing.transcription.whisper import transcribe_audio, save_transcript

    db = get_db(settings, base_dir)
    paths = get_job_paths(settings, job_id, base_dir)
    chunks = _load_chunk_manifest(paths)
    if limit_chunks is not None:
        chunks = chunks[:limit_chunks]
    all_segments: list[dict[str, Any]] = []
    for ch in chunks:
        chunk_id = ch["chunk_id"]
        out_path = paths.transcripts_dir / f"{chunk_id}.json"
        if db.stage_completed(job_id, "transcribe", scope="chunk", scope_id=chunk_id) and out_path.exists():
            result = read_json(out_path)
        else:
            db.set_stage(job_id, "transcribe", "RUNNING", scope="chunk", scope_id=chunk_id, message="ASR")
            asr_kwargs = dict(
                audio_path=ch["audio_path"],
                model_name=settings.asr.model,
                language=settings.asr.language,
                beam_size=settings.asr.beam_size,
                vad_filter=settings.asr.vad_filter,
                word_timestamps=settings.asr.word_timestamps,
            )
            result = None
            if settings.hardware.prefer_gpu:
                try:
                    result = transcribe_audio(**asr_kwargs, device="cuda", compute_type=settings.asr.compute_type_gpu)
                    result["device"] = "cuda"
                except Exception as e:
                    db.add_error(f"GPU ASR failed, falling back to CPU: {e}", job_id=job_id, stage="transcribe", scope_id=chunk_id)
                    db.log("warning", "GPU ASR failed; falling back to CPU", job_id=job_id, data={"error": str(e)})
                    console.print(f"[yellow]GPU ASR failed ({e}); falling back to CPU.[/yellow]")
            if result is None:
                result = transcribe_audio(**asr_kwargs, device="cpu", compute_type=settings.asr.compute_type_cpu)
                result["device"] = "cpu"
            save_transcript(result, out_path)
            db.set_stage(job_id, "transcribe", "COMPLETED", scope="chunk", scope_id=chunk_id)
        chunk_start = float(ch["start_seconds"])
        chunk_end = float(ch.get("end_seconds", chunk_start + 1e9))
        for seg in result.get("segments", []):
            gstart = min(chunk_end, float(seg["start"]) + chunk_start)
            gend = min(chunk_end, float(seg["end"]) + chunk_start)
            if gend <= gstart:
                continue
            # Dedupe overlap: skip segments whose midpoint falls inside previous chunk's overlap region.
            if ch.get("chunk_index", 0) > 0 and float(ch.get("overlap_seconds", 0)) > 0:
                local_mid = (float(seg["start"]) + float(seg["end"])) / 2.0
                if local_mid < float(ch["overlap_seconds"]):
                    continue
            all_segments.append({
                "job_id": job_id,
                "chunk_id": chunk_id,
                "start": gstart,
                "end": gend,
                "text": (seg.get("text") or "").strip(),
                "confidence": seg.get("confidence"),
                "language": result.get("language", settings.asr.language),
            })
    all_segments.sort(key=lambda x: (x["start"], x["end"]))
    utterances = []
    for seg in all_segments:
        if not seg.get("text"):
            continue
        utterances.append({
            "id": "",
            "job_id": job_id,
            "chunk_id": seg["chunk_id"],
            "utterance_index": 0,
            "speaker_key": "SPEAKER_000",
            "start_seconds": seg["start"],
            "end_seconds": seg["end"],
            "source_text": seg["text"],
            "source_lang": seg.get("language", "zh"),
            "confidence": seg.get("confidence"),
            "overlap": 0,
            "needs_review": 0,
        })
    # Reindex and persist. IMPORTANT: do not DELETE utterances here; deleting cascades to
    # translations/tts_assets and breaks resume/checkpoint integrity.
    for i, utt in enumerate(utterances, start=1):
        utt["utterance_index"] = i
        utt["id"] = f"UTT_{i:06d}"
        db.upsert_utterance(utt)
    # Remove orphan utterances that are no longer in the rebuilt set ONLY when there are no
    # downstream completed translations/assets for them.
    keep_ids = {u["id"] for u in utterances}
    with db.session() as conn:
        rows = conn.execute("SELECT id FROM utterances WHERE job_id=?", (job_id,)).fetchall()
        for row in rows:
            uid = row["id"]
            if uid in keep_ids:
                continue
            has_translation = conn.execute("SELECT 1 FROM translations WHERE utterance_id=? LIMIT 1", (uid,)).fetchone()
            has_tts = conn.execute("SELECT 1 FROM tts_assets WHERE utterance_id=? LIMIT 1", (uid,)).fetchone()
            if not has_translation and not has_tts:
                conn.execute("DELETE FROM utterances WHERE id=?", (uid,))
            else:
                # Keep orphan but mark for review to avoid data loss.
                conn.execute("UPDATE utterances SET needs_review=1, updated_at=? WHERE id=?", (__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat(), uid))
    atomic_write_json(paths.transcripts_dir / "utterances.json", utterances)
    db.set_stage(job_id, "transcribe", "COMPLETED", message=f"{len(utterances)} utterances")
    return utterances


def stage_diarize(settings: Settings, job_id: str, base_dir: Path = Path("."), limit_chunks: int | None = None) -> list[dict[str, Any]]:
    """Diarize audio and assign speakers. Fails loudly when diarization fails (no silent fallback)."""
    from dubbing.audio.diarization import diarize_audio

    db = get_db(settings, base_dir)
    paths = get_job_paths(settings, job_id, base_dir)
    chunks = _load_chunk_manifest(paths)
    if limit_chunks is not None:
        chunks = chunks[:limit_chunks]
    all_segments: list[dict[str, Any]] = []
    for ch in chunks:
        chunk_id = ch["chunk_id"]
        out_path = paths.transcripts_dir / f"{chunk_id}.diarization.json"
        if db.stage_completed(job_id, "diarize", scope="chunk", scope_id=chunk_id) and out_path.exists():
            segs = read_json(out_path, default=[])
        else:
            db.set_stage(job_id, "diarize", "RUNNING", scope="chunk", scope_id=chunk_id)
            try:
                segs = diarize_audio(ch["audio_path"], min_speakers=settings.diarization.min_speakers, max_speakers=settings.diarization.max_speakers)
                atomic_write_json(out_path, segs)
                db.set_stage(job_id, "diarize", "COMPLETED", scope="chunk", scope_id=chunk_id)
            except Exception as e:
                db.add_error(str(e), job_id=job_id, stage="diarize", scope_id=chunk_id)
                db.set_stage(job_id, "diarize", "FAILED", scope="chunk", scope_id=chunk_id, message=str(e))
                console.print(f"[red]Diarization failed for {chunk_id}:[/red] {e}")
                console.print("[yellow]No silent single-speaker fallback applied. Fix diarization deps/model access or run with --skip-diarization explicitly.[/yellow]")
                raise
        for s in segs:
            # Namespace speaker IDs by chunk to avoid accidental cross-chunk collisions when no reconciliation.
            local_id = str(s.get("speaker_id", "SPEAKER_001"))
            global_id = f"{chunk_id}__{local_id}"  # conservative: no false merges across chunks
            all_segments.append({"speaker_id": global_id, "local_speaker_id": local_id, "chunk_id": chunk_id,
                                 "start": float(s["start"]) + float(ch["start_seconds"]), "end": float(s["end"]) + float(ch["start_seconds"])})

    all_segments.sort(key=lambda x: (x["start"], x["end"]))
    atomic_write_json(paths.transcripts_dir / "diarization.json", all_segments)
    utterances = read_json(paths.transcripts_dir / "utterances.json", default=[]) or []
    diar = load_diarization_json(paths.transcripts_dir / "diarization.json")
    for utt in utterances:
        start = float(utt["start_seconds"]); end = float(utt["end_seconds"])
        best = "SPEAKER_UNASSIGNED"; best_overlap = 0.0
        for d in diar:
            ov = max(0.0, min(end, d.end) - max(start, d.start))
            if ov > best_overlap:
                best_overlap = ov; best = d.speaker_key
        utt["speaker_key"] = best
        utt["needs_review"] = 1 if best_overlap <= 0 else int(utt.get("needs_review", 0))
        db.upsert_utterance(utt)
        db.upsert_speaker(job_id, best, display_name=best)
    atomic_write_json(paths.transcripts_dir / "utterances.json", utterances)
    db.set_stage(job_id, "diarize", "COMPLETED", message=f"{len(all_segments)} diarization segments (chunk-namespaced; reconciliation pending)")
    console.print("[yellow]Cross-chunk speaker identity reconciliation is NOT implemented; "
                  "speaker IDs are namespaced per chunk and utterances with no overlap are flagged needs_review.[/yellow]")
    return utterances
