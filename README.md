# Khmer AI Dubbing (local-first)

Local Windows-first pipeline for Chinese drama → Khmer-dubbed video.

> Audit status: **working CLI/media/state scaffold with mocked-AI end-to-end verification**. Real Chinese ASR, pyannote diarization, Demucs separation, LLM translation, and Khmer TTS are wired but **not fully validated end-to-end on real Chinese drama in this workspace**. See "Verified status" below for exact evidence and limitations.

## What is implemented

| Stage / feature | Status | Notes |
|---|---|---|
| Project layout `src/dubbing/...`, YAML + Pydantic config | Implemented, tested | `settings.yaml`, `models.yaml`, `voices.yaml`, `.env.example` |
| `doctor` (Python/FFmpeg/FFprobe/disk/GPU/optional ML libs) | Implemented, tested | Also checks cuBLAS loadability, not just GPU detection |
| FFprobe inspection, FFmpeg extract + overlapped chunking | Implemented, tested | Arg-list subprocess calls; global timestamp offsets |
| SQLite checkpoints, job/chunk/stage/speaker/utterance/TTS/error tables | Implemented, tested | Additive migrations (`tts_assets.checksum`, `chunks.checksum`) |
| Crash resume + cache validation | Implemented, tested | SHA-256 checksums for source audio, chunks, TTS WAVs; input + config fingerprints (mismatch refuses stale cache) |
| Faster-Whisper ASR wrapper (lazy import) | Implemented, partially tested | Real CPU `tiny` inference verified; GPU decode fails here (cuBLAS missing) → explicit CPU fallback with error log |
| Demucs separation stage (`stage_separate`) | Implemented, untested | Optional; requires `torch` + `demucs`; configurable fallback to original audio with `NEEDS_REVIEW` |
| Pyannote diarization wrapper + stage | Implemented, untested | Requires `torch` + `pyannote.audio` + HF token/model access; **failure raises and records `FAILED`, never silently falls back** |
| Speaker assignment by max overlap | Implemented, tested (mocked) | Chunk-namespaced IDs `<chunk_id>__<local_id>`; `needs_review` flagged when no overlap |
| Cross-chunk speaker reconciliation | **Not implemented** | `reconcile_speakers_by_similarity` helper exists but is never called |
| Gemini / DeepSeek translation adapters + strict JSON validation | Implemented, untested with real APIs | Requires API key; batch context windows + ID/order/text validation |
| Edge-TTS Khmer adapter + voice validation | Implemented, partially tested | 309 voices listed; `km-KH-PisethNeural`, `km-KH-SreymomNeural` verified; real `'សួស្តី'` MP3 synthesized (11,232 bytes, 1.872s) |
| TTS cache checksum/duration validation + atempo/pad sync | Implemented, tested (mocked) | Flags `needs_review` when stretch exceeds configured cap |
| Dialogue timeline mix + background mix modes + ducking | Implemented, tested | Exact-duration padding; modes `voiceover` / `replace_dialogue` / `original_plus_dub` |
| Khmer / Chinese / bilingual SRT generation | Implemented, tested | Timestamps clamped to global chunk ranges |
| Final MP4 export (video copy or libx264 burn-in, AAC audio, optional soft subs) | Implemented, tested | ffprobe validation: audio present, duration delta ≤ 0.5s, output checksum recorded |
| CLI: `doctor`, `inspect`, `run`, `preview`, `status`, `resume`, `speakers`, `review`, `export` | Implemented | `run` catches errors, marks job `FAILED`, exits 1 |
| Forced alignment (`transcription/alignment.py`) | **Placeholder (no-op)** | Not used by pipeline |
| Local TTS (`tts/local_tts.py`) | **Placeholder** | Raises `NotImplementedError` |
| `checkpoint.py`, `recovery.py`, `scheduler.py`, `subtitles/formatter.py`, `desktop/` | **Placeholders / not wired** | CLI-first; no PySide6 UI |
| Overlapping dialogue resolution & music preservation quality | **Not implemented** | Overlapping clips are mixed additively; no time-shift/de-overlap or spectral music preservation beyond Demucs |

## Verified status (this workspace, 2026-12-28)

- Environment: Python `3.13.0`, `ffmpeg`/`ffprobe 9.0.2-full_build-www.gyan.dev`, NVIDIA `GeForce MX550` (2048 MiB), 188.7 GB free.
- Installed: `ctranslate2 4.9.1`, `faster-whisper 1.2.1`, `edge-tts 7.3.1`, `numpy 2.5.5`, `soundfile 0.14.0`, `librosa 1.1.0`, `pydantic 2.14.4`, `typer 0.30.1`, `httpx 0.28.1`.
- **Missing**: `torch`, `torchaudio`, `pyannote.audio`, `demucs`, `PySide6`. No translation API keys configured.
- Real ASR inference: `faster-whisper tiny` on `cpu/int8` transcribed a real synthesized English speech clip correctly. `cuda/float16` loaded the model but `transcribe()` failed with `RuntimeError: Library cublas64_12.dll is not found or cannot be loaded`. **GPU inference is NOT working here**; CTranslate2's `get_cuda_device_count() == 1` only proves device visibility.
- Python 3.13 compatibility: core CLI/media/SQLite/Edge-TTS/Faster-Whisper CPU work. **Python 3.11 is recommended** for the full ML stack (`torch`, `pyannote.audio`, `demucs`) because 3.13 wheels are less reliable.
- Test suite: `python -m pytest -q` → **20 passed** (9 original unit tests + 11 added tests), including:
  - `tests/integration/test_media_pipeline.py` (4 tests): real FFmpeg extract/chunk/export duration checks, SQLite checkpoint/resume, audio mixing + Khmer SRT, global chunk timestamp continuity.
  - `tests/integration/test_mocked_e2e.py` (4 tests): full pipeline with deterministic fake ASR/diarization/translation/TTS, DB stage completion, soft + hard subtitle export, resume without re-running ASR, loud diarization failure with no silent `SPEAKER_000` fallback, checksum/config fingerprint invalidation.
  - `tests/unit/test_context_and_validation.py` (3 tests): batch context window, JSON validation, garbage rejection.
- These tests prove **pipeline wiring, FFmpeg media handling, SQLite checkpoints/resume, and export validation**. They do **not** prove real ASR/diarization/translation quality on Chinese drama.

## Requirements

- Windows 10/11 (core FFmpeg stages are cross-platform)
- Python 3.11 recommended (3.13 works for the tested CPU/core path)
- FFmpeg + FFprobe on PATH

## Install

```powershell
cd D:\1.me\khmer-dub-ai
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e .[dev]
```

Optional ML features (verify PyTorch/CUDA/CTranslate2 compatibility before mixing versions):

```powershell
pip install faster-whisper edge-tts
pip install torch --index-url https://download.pytorch.org/whl/cu121   # choose the CUDA build matching your driver
pip install pyannote.audio demucs
```

Notes:
- A CUDA-capable `torch` alone is not enough: CTranslate2/Faster-Whisper GPU decode also needs matching CUDA runtime DLLs (e.g. `cublas64_12.dll`). `python -m dubbing doctor` checks this.
- Pyannote speaker diarization requires Hugging Face model access/token (`HF_TOKEN`).

## Configure

```powershell
Copy-Item .env.example .env
```

Set `GEMINI_API_KEY` (Gemini translation), `DEEPSEEK_API_KEY` (DeepSeek translation), and `HF_TOKEN` (pyannote) as needed. `.env` is gitignored.

## CLI usage

```powershell
python -m dubbing doctor
python -m dubbing inspect "D:\Videos\drama.mp4"
python -m dubbing preview "D:\Videos\drama.mp4" --start 0 --duration 180
python -m dubbing run "D:\Videos\drama.mp4"
python -m dubbing run "D:\Videos\drama.mp4" --skip-diarization   # explicit single-speaker opt-in only
python -m dubbing status JOB_ID
python -m dubbing resume JOB_ID
python -m dubbing speakers JOB_ID
python -m dubbing speakers JOB_ID --set-voice SPEAKER_001=km-KH-PisethNeural --gender male
python -m dubbing review JOB_ID
python -m dubbing export JOB_ID
```

## Output layout

Per job under `data/projects/<job_id>/`:
- `audio/source.wav`, `chunks/*.wav`
- `transcripts/` ASR/diarization/utterances JSON
- `translations/translated.json`
- `tts/raw/`, `tts/fit/`
- `subtitles/khmer.srt`, `chinese.srt`, `bilingual.srt`
- `work/dialogue.wav`, `work/mixed.wav`
- `final/final_khmer_dubbed.mp4`, `final/final_khmer.srt`, `final/report.json`

SQLite state: `data/database/dubbing.sqlite3`.

## Safety / processing rules

- Local-first: media stays local; only translation text is sent to the selected LLM provider.
- No API keys in code/logs; use `.env`.
- FFmpeg called via argument lists (no shell string injection).
- Chunked processing; no full 4-hour audio loaded into RAM by design.
- Checkpoints stored in SQLite with SHA-256 checksums and input/config fingerprints; stale cache is rejected instead of silently reused.
- Diarization errors raise and mark the job `FAILED`; single-speaker fallback only occurs with explicit `--skip-diarization`.
- TTS/stretching flags over-limit lines as `needs_review` instead of truncating speech.

## Known limitations (honest)

- Not validated end-to-end on a real Chinese drama (no Chinese ASR/diarization/API credentials/GPU decode in this workspace).
- Cross-chunk speaker identity reconciliation is not implemented; speaker IDs are chunk-namespaced.
- Overlapping dialogue is not de-overlapped; clips are mixed additively and flagged for review when diarization overlap is zero.
- Demucs separation quality and background-music preservation are untested here.
- Forced alignment is a no-op placeholder; PySide6 desktop UI and the `checkpoint.py`/`recovery.py`/`scheduler.py`/`formatter.py` modules are not wired.
- No automatic hard-subtitle OCR/removal; only optional burn-in/soft-subtitle export is implemented.
- Edge-TTS is online and rate-limited; use conservative concurrency.

## Recommended next phase

1. Use Python 3.11 + compatible `torch`/CUDA 12.x, `pyannote.audio`, and `demucs`; verify GPU decode with actual `WhisperModel.transcribe()` before enabling `prefer_gpu`.
2. Run a real short Chinese drama clip through ASR → diarization → translation → Khmer TTS to measure accuracy and timing.
3. Implement cross-chunk speaker reconciliation using diarization embeddings + `reconcile_speakers_by_similarity`.
4. Implement overlapping-dialogue resolution (time-shift / ducking / trim with review flags) and verify background music preservation.
5. Add translation review/edit workflow, glossary/character config wiring, and a PySide6 desktop UI if needed.
