from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, Optional

import yaml
from pydantic import BaseModel, Field


class ProjectConfig(BaseModel):
    name: str = "khmer-ai-dubbing"
    data_dir: str = "./data"
    output_dir: str = "./output"
    log_dir: str = "./logs"


class HardwareConfig(BaseModel):
    profile: Literal["low-resource", "balanced", "high-quality"] = "balanced"
    prefer_gpu: bool = True
    max_vram_gb: Optional[float] = None
    cpu_workers: int = 2


class AudioConfig(BaseModel):
    chunk_minutes: float = 8.0
    chunk_overlap_seconds: float = 15.0
    sample_rate: int = 48000
    channels: int = 2
    extract_format: str = "wav"


class SeparationConfig(BaseModel):
    enabled: bool = True
    model: str = "htdemucs"
    shifts: int = 1
    overlap: float = 0.25
    mode: Literal["replace_dialogue", "voiceover", "original_plus_dub"] = "voiceover"
    keep_original_on_failure: bool = True


class ASRConfig(BaseModel):
    model: str = "large-v3"
    fallback_model: str = "medium"
    language: str = "zh"
    beam_size: int = 5
    vad_filter: bool = True
    word_timestamps: bool = True
    compute_type_gpu: str = "float16"
    compute_type_cpu: str = "int8"


class DiarizationConfig(BaseModel):
    enabled: bool = True
    min_speakers: Optional[int] = None
    max_speakers: Optional[int] = None
    similarity_threshold: float = 0.78


class TranslationConfig(BaseModel):
    provider: Literal["gemini", "deepseek"] = "gemini"
    batch_size: int = 12
    context_window: int = 6
    max_retries: int = 5
    timeout_seconds: int = 60
    temperature: float = 0.2


class TTSConfig(BaseModel):
    provider: str = "edge_tts"
    validate_voices_on_start: bool = True
    max_concurrency: int = 2
    max_retries: int = 5
    timeout_seconds: int = 60
    rate: str = "+0%"
    pitch: str = "+0Hz"
    max_stretch: float = 1.25
    min_stretch: float = 0.85


class MixingConfig(BaseModel):
    dialogue_gain_db: float = 0
    background_gain_db: float = -10
    ducking_enabled: bool = True
    ducking_threshold: float = 0.05
    ducking_ratio: float = 8
    ducking_attack_ms: int = 50
    ducking_release_ms: int = 300


class SubtitlesConfig(BaseModel):
    max_chars_per_line: int = 42
    max_lines: int = 2
    min_duration_seconds: float = 1.0
    max_duration_seconds: float = 7.0
    burn_in: bool = False
    font_name: str = "Khmer OS Battambang"


class ExportConfig(BaseModel):
    video_codec: str = "copy"
    audio_codec: str = "aac"
    audio_bitrate: str = "192k"
    subtitle_mode: Literal["none", "soft", "hard"] = "soft"


class Settings(BaseModel):
    project: ProjectConfig = Field(default_factory=ProjectConfig)
    hardware: HardwareConfig = Field(default_factory=HardwareConfig)
    audio: AudioConfig = Field(default_factory=AudioConfig)
    separation: SeparationConfig = Field(default_factory=SeparationConfig)
    asr: ASRConfig = Field(default_factory=ASRConfig)
    diarization: DiarizationConfig = Field(default_factory=DiarizationConfig)
    translation: TranslationConfig = Field(default_factory=TranslationConfig)
    tts: TTSConfig = Field(default_factory=TTSConfig)
    mixing: MixingConfig = Field(default_factory=MixingConfig)
    subtitles: SubtitlesConfig = Field(default_factory=SubtitlesConfig)
    export: ExportConfig = Field(default_factory=ExportConfig)


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"YAML root must be a mapping: {path}")
    return data


def load_settings(config_dir: Path | str = "config", overrides: dict[str, Any] | None = None) -> Settings:
    config_dir = Path(config_dir)
    data = load_yaml(config_dir / "settings.yaml")
    if overrides:
        data = _deep_merge(data, overrides)
    return Settings.model_validate(data)


def ensure_project_dirs(settings: Settings, base_dir: Path | str = ".") -> dict[str, Path]:
    base = Path(base_dir)
    dirs = {
        "data": base / settings.project.data_dir,
        "output": base / settings.project.output_dir,
        "logs": base / settings.project.log_dir,
        "projects": base / settings.project.data_dir / "projects",
        "models": base / settings.project.data_dir / "models",
        "cache": base / settings.project.data_dir / "cache",
        "database": base / settings.project.data_dir / "database",
    }
    for p in dirs.values():
        p.mkdir(parents=True, exist_ok=True)
    return dirs
