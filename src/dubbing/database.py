from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Optional


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


SCHEMA_SQL = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    input_video TEXT NOT NULL,
    input_fingerprint TEXT,
    config_fingerprint TEXT,
    status TEXT NOT NULL,
    profile TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    error TEXT
);

CREATE TABLE IF NOT EXISTS chunks (
    id TEXT PRIMARY KEY,
    job_id TEXT NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL,
    start_seconds REAL NOT NULL,
    end_seconds REAL NOT NULL,
    overlap_seconds REAL NOT NULL,
    audio_path TEXT,
    checksum TEXT,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE(job_id, chunk_index)
);

CREATE TABLE IF NOT EXISTS processing_stages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id TEXT NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
    stage TEXT NOT NULL,
    scope TEXT NOT NULL DEFAULT 'job',
    scope_id TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL,
    attempt INTEGER NOT NULL DEFAULT 0,
    message TEXT,
    started_at TEXT,
    finished_at TEXT,
    updated_at TEXT NOT NULL,
    UNIQUE(job_id, stage, scope, scope_id)
);

CREATE TABLE IF NOT EXISTS speakers (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id TEXT NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
    speaker_key TEXT NOT NULL,
    display_name TEXT,
    gender_hint TEXT,
    voice_provider TEXT,
    voice_name TEXT,
    is_locked INTEGER NOT NULL DEFAULT 0,
    metadata_json TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE(job_id, speaker_key)
);

CREATE TABLE IF NOT EXISTS utterances (
    id TEXT PRIMARY KEY,
    job_id TEXT NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
    chunk_id TEXT REFERENCES chunks(id) ON DELETE SET NULL,
    utterance_index INTEGER NOT NULL,
    speaker_key TEXT,
    start_seconds REAL NOT NULL,
    end_seconds REAL NOT NULL,
    source_text TEXT,
    source_lang TEXT,
    confidence REAL,
    overlap INTEGER NOT NULL DEFAULT 0,
    needs_review INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE(job_id, utterance_index)
);

CREATE TABLE IF NOT EXISTS translations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    utterance_id TEXT NOT NULL REFERENCES utterances(id) ON DELETE CASCADE,
    provider TEXT NOT NULL,
    target_lang TEXT NOT NULL,
    text TEXT NOT NULL,
    context_hash TEXT,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE(utterance_id, provider, target_lang)
);

CREATE TABLE IF NOT EXISTS tts_assets (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    utterance_id TEXT NOT NULL REFERENCES utterances(id) ON DELETE CASCADE,
    provider TEXT NOT NULL,
    voice_name TEXT NOT NULL,
    text_hash TEXT NOT NULL,
    audio_path TEXT,
    duration_seconds REAL,
    stretch_factor REAL,
    sync_status TEXT,
    status TEXT NOT NULL,
    checksum TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE(utterance_id, provider, voice_name, text_hash)
);

CREATE TABLE IF NOT EXISTS output_files (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id TEXT NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
    kind TEXT NOT NULL,
    path TEXT NOT NULL,
    checksum TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS errors (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id TEXT REFERENCES jobs(id) ON DELETE CASCADE,
    stage TEXT,
    scope_id TEXT,
    message TEXT NOT NULL,
    detail TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS processing_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id TEXT REFERENCES jobs(id) ON DELETE CASCADE,
    level TEXT NOT NULL,
    message TEXT NOT NULL,
    data_json TEXT,
    created_at TEXT NOT NULL
);
"""


class Database:
    def __init__(self, path: Path | str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path, timeout=30)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute("PRAGMA journal_mode=WAL")
        return conn

    @contextmanager
    def session(self) -> Iterator[sqlite3.Connection]:
        conn = self.connect()
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self.session() as conn:
            conn.executescript(SCHEMA_SQL)
            # Safe additive migrations for existing databases.
            for table in ("tts_assets", "chunks"):
                cols = {r["name"] for r in conn.execute(f"PRAGMA table_info({table})").fetchall()}
                if "checksum" not in cols:
                    conn.execute(f"ALTER TABLE {table} ADD COLUMN checksum TEXT")

    # Jobs
    def create_job(self, job_id: str, input_video: str, status: str = "PENDING", profile: str | None = None,
                   input_fingerprint: str | None = None, config_fingerprint: str | None = None) -> None:
        now = utc_now()
        with self.session() as conn:
            conn.execute(
                """INSERT INTO jobs(id,input_video,input_fingerprint,config_fingerprint,status,profile,created_at,updated_at)
                   VALUES(?,?,?,?,?,?,?,?)""",
                (job_id, input_video, input_fingerprint, config_fingerprint, status, profile, now, now),
            )

    def upsert_job_status(self, job_id: str, status: str, error: str | None = None) -> None:
        with self.session() as conn:
            conn.execute(
                "UPDATE jobs SET status=?, error=?, updated_at=? WHERE id=?",
                (status, error, utc_now(), job_id),
            )

    def get_job(self, job_id: str) -> Optional[dict[str, Any]]:
        with self.session() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
            return dict(row) if row else None

    def list_jobs(self, limit: int = 20) -> list[dict[str, Any]]:
        with self.session() as conn:
            rows = conn.execute("SELECT * FROM jobs ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()
            return [dict(r) for r in rows]

    # Chunks
    def upsert_chunk(self, chunk_id: str, job_id: str, chunk_index: int, start: float, end: float,
                     overlap: float, audio_path: str | None, status: str, checksum: str | None = None) -> None:
        now = utc_now()
        with self.session() as conn:
            conn.execute(
                """INSERT INTO chunks(id,job_id,chunk_index,start_seconds,end_seconds,overlap_seconds,audio_path,checksum,status,created_at,updated_at)
                   VALUES(?,?,?,?,?,?,?,?,?,?,?)
                   ON CONFLICT(job_id,chunk_index) DO UPDATE SET
                     start_seconds=excluded.start_seconds,
                     end_seconds=excluded.end_seconds,
                     overlap_seconds=excluded.overlap_seconds,
                     audio_path=COALESCE(excluded.audio_path, chunks.audio_path),
                     checksum=excluded.checksum,
                     status=excluded.status,
                     updated_at=excluded.updated_at""",
                (chunk_id, job_id, chunk_index, start, end, overlap, audio_path, checksum, status, now, now),
            )

    def list_chunks(self, job_id: str) -> list[dict[str, Any]]:
        with self.session() as conn:
            rows = conn.execute("SELECT * FROM chunks WHERE job_id=? ORDER BY chunk_index", (job_id,)).fetchall()
            return [dict(r) for r in rows]

    # Stages
    def set_stage(self, job_id: str, stage: str, status: str, scope: str = "job", scope_id: str = "",
                  message: str | None = None, increment_attempt: bool = False) -> None:
        now = utc_now()
        with self.session() as conn:
            row = conn.execute(
                """SELECT id, attempt FROM processing_stages
                   WHERE job_id=? AND stage=? AND scope=? AND scope_id=?""",
                (job_id, stage, scope, scope_id),
            ).fetchone()
            attempt = (int(row["attempt"]) + 1) if (row and increment_attempt) else (int(row["attempt"]) if row else 0)
            started_at = now if status == "RUNNING" else None
            finished_at = now if status in {"COMPLETED", "FAILED", "NEEDS_REVIEW"} else None
            if row:
                conn.execute(
                    """UPDATE processing_stages SET status=?, attempt=?, message=?, started_at=COALESCE(?, started_at),
                       finished_at=?, updated_at=? WHERE id=?""",
                    (status, attempt, message, started_at, finished_at, now, row["id"]),
                )
            else:
                conn.execute(
                    """INSERT INTO processing_stages(job_id,stage,scope,scope_id,status,attempt,message,started_at,finished_at,updated_at)
                       VALUES(?,?,?,?,?,?,?,?,?,?)""",
                    (job_id, stage, scope, scope_id, status, attempt, message, started_at, finished_at, now),
                )

    def get_stage(self, job_id: str, stage: str, scope: str = "job", scope_id: str = "") -> Optional[dict[str, Any]]:
        with self.session() as conn:
            row = conn.execute(
                """SELECT * FROM processing_stages WHERE job_id=? AND stage=? AND scope=? AND scope_id=?""",
                (job_id, stage, scope, scope_id),
            ).fetchone()
            return dict(row) if row else None

    def stage_completed(self, job_id: str, stage: str, scope: str = "job", scope_id: str = "") -> bool:
        row = self.get_stage(job_id, stage, scope, scope_id)
        return bool(row and row.get("status") == "COMPLETED")

    # Speakers
    def upsert_speaker(self, job_id: str, speaker_key: str, display_name: str | None = None,
                       gender_hint: str | None = None, voice_provider: str | None = None,
                       voice_name: str | None = None, metadata: dict[str, Any] | None = None,
                       is_locked: bool = False) -> None:
        now = utc_now()
        with self.session() as conn:
            row = conn.execute("SELECT id,is_locked,metadata_json FROM speakers WHERE job_id=? AND speaker_key=?", (job_id, speaker_key)).fetchone()
            meta_json = json.dumps(metadata, ensure_ascii=False) if metadata is not None else (row["metadata_json"] if row else None)
            locked = 1 if is_locked else (int(row["is_locked"]) if row else 0)
            if row:
                conn.execute(
                    """UPDATE speakers SET display_name=COALESCE(?,display_name), gender_hint=COALESCE(?,gender_hint),
                       voice_provider=COALESCE(?,voice_provider), voice_name=COALESCE(?,voice_name), metadata_json=?,
                       is_locked=?, updated_at=? WHERE job_id=? AND speaker_key=?""",
                    (display_name, gender_hint, voice_provider, voice_name, meta_json, locked, now, job_id, speaker_key),
                )
            else:
                conn.execute(
                    """INSERT INTO speakers(job_id,speaker_key,display_name,gender_hint,voice_provider,voice_name,is_locked,metadata_json,created_at,updated_at)
                       VALUES(?,?,?,?,?,?,?,?,?,?)""",
                    (job_id, speaker_key, display_name or speaker_key, gender_hint, voice_provider, voice_name, locked, meta_json, now, now),
                )

    def list_speakers(self, job_id: str) -> list[dict[str, Any]]:
        with self.session() as conn:
            rows = conn.execute("SELECT * FROM speakers WHERE job_id=? ORDER BY speaker_key", (job_id,)).fetchall()
            return [dict(r) for r in rows]

    # Utterances
    def upsert_utterance(self, utterance: dict[str, Any]) -> None:
        now = utc_now()
        with self.session() as conn:
            conn.execute(
                """INSERT INTO utterances(id,job_id,chunk_id,utterance_index,speaker_key,start_seconds,end_seconds,source_text,source_lang,confidence,overlap,needs_review,created_at,updated_at)
                   VALUES(:id,:job_id,:chunk_id,:utterance_index,:speaker_key,:start_seconds,:end_seconds,:source_text,:source_lang,:confidence,:overlap,:needs_review,:created_at,:updated_at)
                   ON CONFLICT(id) DO UPDATE SET
                     chunk_id=excluded.chunk_id,
                     speaker_key=excluded.speaker_key,
                     start_seconds=excluded.start_seconds,
                     end_seconds=excluded.end_seconds,
                     source_text=excluded.source_text,
                     source_lang=excluded.source_lang,
                     confidence=excluded.confidence,
                     overlap=excluded.overlap,
                     needs_review=excluded.needs_review,
                     updated_at=excluded.updated_at""",
                {**utterance, "created_at": now, "updated_at": now},
            )

    def list_utterances(self, job_id: str) -> list[dict[str, Any]]:
        with self.session() as conn:
            rows = conn.execute("SELECT * FROM utterances WHERE job_id=? ORDER BY utterance_index", (job_id,)).fetchall()
            return [dict(r) for r in rows]

    # Translations
    def upsert_translation(self, utterance_id: str, provider: str, target_lang: str, text: str, status: str, context_hash: str | None = None) -> None:
        now = utc_now()
        with self.session() as conn:
            conn.execute(
                """INSERT INTO translations(utterance_id,provider,target_lang,text,context_hash,status,created_at,updated_at)
                   VALUES(?,?,?,?,?,?,?,?)
                   ON CONFLICT(utterance_id,provider,target_lang) DO UPDATE SET
                     text=excluded.text, context_hash=excluded.context_hash, status=excluded.status, updated_at=excluded.updated_at""",
                (utterance_id, provider, target_lang, text, context_hash, status, now, now),
            )

    def get_translation(self, utterance_id: str, provider: str, target_lang: str = "km") -> Optional[dict[str, Any]]:
        with self.session() as conn:
            row = conn.execute(
                "SELECT * FROM translations WHERE utterance_id=? AND provider=? AND target_lang=?",
                (utterance_id, provider, target_lang),
            ).fetchone()
            return dict(row) if row else None

    # TTS assets
    def upsert_tts_asset(self, utterance_id: str, provider: str, voice_name: str, text_hash: str,
                         audio_path: str | None, duration_seconds: float | None, stretch_factor: float | None,
                         sync_status: str | None, status: str, checksum: str | None = None) -> None:
        now = utc_now()
        with self.session() as conn:
            conn.execute(
                """INSERT INTO tts_assets(utterance_id,provider,voice_name,text_hash,audio_path,duration_seconds,stretch_factor,sync_status,status,checksum,created_at,updated_at)
                   VALUES(?,?,?,?,?,?,?,?,?,?,?,?)
                   ON CONFLICT(utterance_id,provider,voice_name,text_hash) DO UPDATE SET
                     audio_path=excluded.audio_path, duration_seconds=excluded.duration_seconds,
                     stretch_factor=excluded.stretch_factor, sync_status=excluded.sync_status,
                     status=excluded.status, checksum=excluded.checksum, updated_at=excluded.updated_at""",
                (utterance_id, provider, voice_name, text_hash, audio_path, duration_seconds, stretch_factor, sync_status, status, checksum, now, now),
            )

    def get_tts_asset(self, utterance_id: str, provider: str, voice_name: str, text_hash: str) -> Optional[dict[str, Any]]:
        with self.session() as conn:
            row = conn.execute(
                """SELECT * FROM tts_assets WHERE utterance_id=? AND provider=? AND voice_name=? AND text_hash=?""",
                (utterance_id, provider, voice_name, text_hash),
            ).fetchone()
            return dict(row) if row else None

    # Logs/errors
    def log(self, level: str, message: str, job_id: str | None = None, data: dict[str, Any] | None = None) -> None:
        with self.session() as conn:
            conn.execute(
                "INSERT INTO processing_logs(job_id,level,message,data_json,created_at) VALUES(?,?,?,?,?)",
                (job_id, level, message, json.dumps(data, ensure_ascii=False) if data else None, utc_now()),
            )

    def add_error(self, message: str, job_id: str | None = None, stage: str | None = None, scope_id: str | None = None, detail: str | None = None) -> None:
        with self.session() as conn:
            conn.execute(
                "INSERT INTO errors(job_id,stage,scope_id,message,detail,created_at) VALUES(?,?,?,?,?,?)",
                (job_id, stage, scope_id, message, detail, utc_now()),
            )

    def record_output(self, job_id: str, kind: str, path: str, checksum: str | None = None) -> None:
        with self.session() as conn:
            conn.execute(
                "INSERT INTO output_files(job_id,kind,path,checksum,created_at) VALUES(?,?,?,?,?)",
                (job_id, kind, path, checksum, utc_now()),
            )

    def get_output(self, job_id: str, kind: str) -> Optional[dict[str, Any]]:
        with self.session() as conn:
            row = conn.execute(
                "SELECT * FROM output_files WHERE job_id=? AND kind=? ORDER BY id DESC LIMIT 1",
                (job_id, kind),
            ).fetchone()
            return dict(row) if row else None
