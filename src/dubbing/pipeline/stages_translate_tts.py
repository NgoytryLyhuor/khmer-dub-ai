from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import Any

from rich.console import Console

from dubbing.audio.mixer import build_dialogue_track, mix_dialogue_with_background
from dubbing.config import Settings
from dubbing.media.probe import probe_media
from dubbing.pipeline.project import get_db, get_job_paths, load_voices_config
from dubbing.subtitles.srt import SRTEntry, render_srt
from dubbing.translation.context import SimpleContextBuilder
from dubbing.translation.deepseek import DeepSeekTranslator
from dubbing.translation.gemini import GeminiTranslator
from dubbing.tts.base import tts_cache_key
from dubbing.tts.edge_tts import synthesize_edge_tts_sync, validate_edge_voices
from dubbing.tts.synchronizer import fit_utterance_audio, SyncDecision
from dubbing.media.extractor import probe_duration_seconds
from dubbing.utils import atomic_write_json, read_json, run_cmd, sha256_file

console = Console()


def _get_translator(settings: Settings, base_dir: Path = Path(".")):
    from dubbing.pipeline.project import load_models_config
    provider = (settings.translation.provider or "gemini").lower()
    models_cfg = load_models_config(Path(base_dir) / "config")
    prov_cfg = (models_cfg.get("providers") or {}).get(provider) or {}
    model = prov_cfg.get("model") or os.environ.get(f"{provider.upper()}_MODEL")
    endpoint = None
    if provider == "deepseek":
        endpoint = os.environ.get("DEEPSEEK_ENDPOINT") or prov_cfg.get("endpoint")
        if endpoint and not endpoint.rstrip("/").endswith("/chat/completions"):
            endpoint = endpoint.rstrip("/") + "/chat/completions"
    common = dict(timeout=settings.translation.timeout_seconds, temperature=settings.translation.temperature)
    if provider == "deepseek":
        return DeepSeekTranslator(model=model, endpoint=endpoint, **common)
    return GeminiTranslator(model=model, **common)


def stage_translate(settings: Settings, job_id: str, base_dir: Path = Path("."), limit: int | None = None) -> list[dict[str, Any]]:
    db = get_db(settings, base_dir)
    paths = get_job_paths(settings, job_id, base_dir)
    utterances = read_json(paths.transcripts_dir / "utterances.json", default=[]) or []
    if limit is not None:
        utterances = utterances[:limit]
    if not utterances:
        db.set_stage(job_id, "translate", "COMPLETED", message="no utterances")
        return []

    translator = _get_translator(settings, base_dir)
    ctx_builder = SimpleContextBuilder()
    batch_size = max(1, settings.translation.batch_size)
    translated: list[dict[str, Any]] = read_json(paths.translations_dir / "translated.json", default=[]) or []
    done_ids = {t.get("utterance_id") for t in translated if t.get("translated_text")}

    # index by id for context
    all_items = utterances
    for start in range(0, len(all_items), batch_size):
        batch = all_items[start:start + batch_size]
        # skip completed
        pending = [u for u in batch if u["id"] not in done_ids]
        if not pending:
            continue
        db.set_stage(job_id, "translate", "RUNNING", scope="batch", scope_id=f"{start}", message=f"items {start}-{start+len(batch)-1}")
        items = [{
            "utterance_id": u["id"],
            "speaker_key": u.get("speaker_key"),
            "source_text": u.get("source_text", ""),
            "start_seconds": u.get("start_seconds"),
            "end_seconds": u.get("end_seconds"),
        } for u in pending]
        # Past context ends before this batch; upcoming context starts after this batch.
        context = ctx_builder.build_for_batch(all_items, start, start + len(batch), window=settings.translation.context_window)

        last_err = None
        for attempt in range(1, settings.translation.max_retries + 1):
            try:
                result_items = translator.translate_batch(items, context=context)
                # merge
                for r in result_items:
                    db.upsert_translation(r["utterance_id"], translator.name, "km", r.get("translated_text", ""), "COMPLETED")
                    # update local record
                    existing = next((x for x in translated if x.get("utterance_id") == r["utterance_id"]), None)
                    rec = {**r}
                    if existing:
                        existing.update(rec)
                    else:
                        translated.append(rec)
                    done_ids.add(r["utterance_id"])
                atomic_write_json(paths.translations_dir / "translated.json", translated)
                db.set_stage(job_id, "translate", "COMPLETED", scope="batch", scope_id=f"{start}")
                last_err = None
                break
            except Exception as e:
                last_err = e
                db.add_error(str(e), job_id=job_id, stage="translate", scope_id=f"batch:{start}:attempt:{attempt}")
                if attempt < settings.translation.max_retries:
                    import time
                    time.sleep(min(2 ** attempt, 20))
        if last_err is not None:
            db.set_stage(job_id, "translate", "FAILED", scope="batch", scope_id=f"{start}", message=str(last_err))
            raise last_err

    # ensure order
    order = {u["id"]: i for i, u in enumerate(all_items)}
    translated.sort(key=lambda x: order.get(x.get("utterance_id"), 10**9))
    atomic_write_json(paths.translations_dir / "translated.json", translated)
    db.set_stage(job_id, "translate", "COMPLETED", message=f"{len(translated)} items")
    return translated


def _voice_for_speaker(settings: Settings, speaker_key: str | None, voices_cfg: dict[str, Any], db, job_id: str) -> dict[str, str]:
    # Check DB assignment first
    if speaker_key:
        for sp in db.list_speakers(job_id):
            if sp.get("speaker_key") == speaker_key and sp.get("voice_name"):
                return {
                    "provider": sp.get("voice_provider") or settings.tts.provider,
                    "voice": sp["voice_name"],
                    "rate": settings.tts.rate,
                    "pitch": settings.tts.pitch,
                }
    # Simple heuristic: default male/female alternating not safe; use configured defaults.
    # Default to female voice unless speaker explicitly marked male.
    male = voices_cfg.get("voices", {}).get("male", {})
    female = voices_cfg.get("voices", {}).get("female", {})
    # look up gender hint
    if speaker_key:
        for sp in db.list_speakers(job_id):
            if sp.get("speaker_key") == speaker_key and (sp.get("gender_hint") or "").lower() == "male":
                return {"provider": male.get("provider", "edge_tts"), "voice": male.get("voice", "km-KH-PisethNeural"), "rate": male.get("rate", settings.tts.rate), "pitch": male.get("pitch", settings.tts.pitch)}
    return {"provider": female.get("provider", "edge_tts"), "voice": female.get("voice", "km-KH-SreymomNeural"), "rate": female.get("rate", settings.tts.rate), "pitch": female.get("pitch", settings.tts.pitch)}


def stage_tts(settings: Settings, job_id: str, base_dir: Path = Path("."), limit: int | None = None) -> list[dict[str, Any]]:
    db = get_db(settings, base_dir)
    paths = get_job_paths(settings, job_id, base_dir)
    voices_cfg = load_voices_config(Path(base_dir) / "config")
    translated = read_json(paths.translations_dir / "translated.json", default=[]) or []
    if limit is not None:
        translated = translated[:limit]
    if not translated:
        db.set_stage(job_id, "tts", "COMPLETED", message="no translations to synthesize")
        return []

    # Validate configured/default Edge-TTS voices before processing.
    if settings.tts.validate_voices_on_start and settings.tts.provider == "edge_tts":
        voice_candidates = set()
        for gender in ("male", "female"):
            v = voices_cfg.get("voices", {}).get(gender, {}).get("voice")
            if v:
                voice_candidates.add(v)
        for sp in db.list_speakers(job_id):
            if sp.get("voice_name"):
                voice_candidates.add(sp["voice_name"])
        try:
            ok, missing = validate_edge_voices(voice_candidates)
            if not ok:
                raise RuntimeError(f"Configured Edge-TTS voices not available: {missing}")
        except RuntimeError:
            raise
        except Exception as e:
            db.log("warning", f"Edge-TTS voice validation could not reach service: {e}", job_id=job_id)
            console.print(f"[yellow]Edge-TTS voice validation unavailable (network?): {e}[/yellow]")

    results = []
    failed_count = 0
    for item in translated:
        utt_id = item["utterance_id"]
        text = (item.get("translated_text") or "").strip()
        speaker_key = item.get("speaker_key")
        if not text:
            continue
        voice_cfg = _voice_for_speaker(settings, speaker_key, voices_cfg, db, job_id)
        provider = voice_cfg.get("provider", "edge_tts")
        voice = voice_cfg["voice"]
        rate = voice_cfg.get("rate", "+0%")
        pitch = voice_cfg.get("pitch", "+0Hz")
        key = tts_cache_key(text, voice, rate, pitch, provider)
        raw_path = paths.tts_dir / "raw" / f"{utt_id}_{key[:12]}.mp3"
        fit_path = paths.tts_dir / "fit" / f"{utt_id}.wav"
        existing = db.get_tts_asset(utt_id, provider, voice, key)
        if existing and existing.get("status") == "COMPLETED" and existing.get("audio_path") and Path(existing["audio_path"]).exists():
            cached = Path(existing["audio_path"])
            checksum = existing.get("checksum")
            if checksum is None:
                checksum = sha256_file(cached)
                db.upsert_tts_asset(utt_id, provider, voice, key, str(cached), existing.get("duration_seconds"), existing.get("stretch_factor"), existing.get("sync_status"), "COMPLETED", checksum=checksum)
            if sha256_file(cached) == checksum and probe_duration_seconds(cached) > 0:
                results.append({**item, "tts_audio_path": str(cached), "sync_status": existing.get("sync_status"), "stretch_factor": existing.get("stretch_factor"), "cached": True})
                continue
            db.log("warning", "TTS cache checksum/duration mismatch; regenerating", job_id=job_id, data={"utterance_id": utt_id, "path": str(cached)})
        db.set_stage(job_id, "tts", "RUNNING", scope="utterance", scope_id=utt_id)
        last_err = None
        for attempt in range(1, settings.tts.max_retries + 1):
            try:
                raw_path.parent.mkdir(parents=True, exist_ok=True)
                fit_path.parent.mkdir(parents=True, exist_ok=True)
                synthesize_edge_tts_sync(text, raw_path, voice=voice, rate=rate, pitch=pitch)
                decision = fit_utterance_audio(
                    raw_path, fit_path,
                    source_start=float(item.get("start_seconds", 0.0)),
                    source_end=float(item.get("end_seconds", 0.0)),
                    max_stretch=settings.tts.max_stretch,
                    min_stretch=settings.tts.min_stretch,
                    sample_rate=settings.audio.sample_rate,
                    channels=settings.audio.channels,
                )
                checksum = sha256_file(fit_path)
                db.upsert_tts_asset(utt_id, provider, voice, key, str(fit_path), decision.tts_duration, decision.stretch_factor, decision.status, "COMPLETED", checksum=checksum)
                db.set_stage(job_id, "tts", "COMPLETED", scope="utterance", scope_id=utt_id, message=decision.status)
                results.append({**item, "tts_audio_path": str(fit_path), "sync_status": decision.status, "stretch_factor": decision.stretch_factor, "tts_duration": decision.tts_duration, "cached": False})
                last_err = None
                break
            except Exception as e:
                last_err = e
                db.add_error(str(e), job_id=job_id, stage="tts", scope_id=utt_id)
                if attempt < settings.tts.max_retries:
                    import time
                    time.sleep(min(2 ** attempt, 20))
        if last_err is not None:
            failed_count += 1
            db.set_stage(job_id, "tts", "FAILED", scope="utterance", scope_id=utt_id, message=str(last_err))
            results.append({**item, "tts_error": str(last_err), "sync_status": "failed"})
    atomic_write_json(paths.meta_dir / "tts_manifest.json", results)
    if failed_count:
        db.set_stage(job_id, "tts", "NEEDS_REVIEW", message=f"{len(results)} items, {failed_count} failed")
    else:
        db.set_stage(job_id, "tts", "COMPLETED", message=f"{len(results)} items")
    return results
