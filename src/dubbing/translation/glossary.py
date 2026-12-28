from __future__ import annotations

from pathlib import Path

from dubbing.utils import read_json, atomic_write_json


def load_glossary(path: Path | str) -> dict[str, str]:
    data = read_json(path, default={})
    if isinstance(data, dict):
        return {str(k): str(v) for k, v in data.items()}
    return {}


def save_glossary(path: Path | str, glossary: dict[str, str]) -> None:
    atomic_write_json(path, glossary)
