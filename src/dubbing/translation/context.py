from __future__ import annotations

from typing import Any


class SimpleContextBuilder:
    def __init__(self, glossary: dict[str, str] | None = None, characters: dict[str, dict[str, Any]] | None = None):
        self.glossary = glossary or {}
        self.characters = characters or {}

    def build(self, all_items: list[dict[str, Any]], index: int, window: int = 6) -> dict[str, Any]:
        return self.build_for_batch(all_items, index, index + 1, window=window)

    def build_for_batch(self, all_items: list[dict[str, Any]], batch_start: int, batch_end: int, window: int = 6) -> dict[str, Any]:
        prev = all_items[max(0, batch_start - window):batch_start]
        nxt = all_items[batch_end:batch_end + window]

        def slim(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
            return [{"utterance_id": i.get("utterance_id"), "speaker_key": i.get("speaker_key"), "source_text": i.get("source_text")} for i in items]

        return {
            "glossary": self.glossary,
            "characters": self.characters,
            "previous": slim(prev),
            "upcoming": slim(nxt),
        }
