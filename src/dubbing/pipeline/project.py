from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from dubbing.config import Settings, ensure_project_dirs, load_settings
from dubbing.database import Database
from dubbing.utils import ensure_dir


class JobPaths:
    def __init__(self, root: Path):
        self.root = root
        self.audio_dir = root / "audio"
        self.chunks_dir = root / "chunks"
        self.separated_dir = root / "separated"
        self.transcripts_dir = root / "transcripts"
        self.translations_dir = root / "translations"
        self.tts_dir = root / "tts"
        self.subtitles_dir = root / "subtitles"
        self.review_dir = root / "review"
        self.work_dir = root / "work"
        self.final_dir = root / "final"
        self.meta_dir = root / "meta"

    def ensure(self) -> "JobPaths":
        for p in [self.root, self.audio_dir, self.chunks_dir, self.separated_dir, self.transcripts_dir,
                  self.translations_dir, self.tts_dir, self.subtitles_dir, self.review_dir, self.work_dir,
                  self.final_dir, self.meta_dir]:
            ensure_dir(p)
        return self

    def as_dict(self) -> dict[str, str]:
        return {k: str(v) for k, v in self.__dict__.items()}


def get_db(settings: Settings, base_dir: Path | str = ".") -> Database:
    dirs = ensure_project_dirs(settings, base_dir)
    return Database(dirs["database"] / "dubbing.sqlite3")


def get_job_paths(settings: Settings, job_id: str, base_dir: Path | str = ".") -> JobPaths:
    dirs = ensure_project_dirs(settings, base_dir)
    return JobPaths(dirs["projects"] / job_id).ensure()


def load_voices_config(config_dir: Path | str = "config") -> dict[str, Any]:
    path = Path(config_dir) / "voices.yaml"
    if not path.exists():
        return {}
    import yaml

    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return data if isinstance(data, dict) else {}


def load_models_config(config_dir: Path | str = "config") -> dict[str, Any]:
    path = Path(config_dir) / "models.yaml"
    if not path.exists():
        return {}
    import yaml

    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return data if isinstance(data, dict) else {}
