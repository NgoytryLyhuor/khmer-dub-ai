from __future__ import annotations

import json
import re
from typing import Any

from pydantic import BaseModel, Field


class TranslationItemSchema(BaseModel):
    utterance_id: str
    speaker_key: str | None = None
    source_text: str = ""
    translated_text: str = Field(min_length=1)
    start_seconds: float
    end_seconds: float
    notes: str | None = None


class TranslationBatchSchema(BaseModel):
    items: list[TranslationItemSchema]


def extract_json_object(text: str) -> dict[str, Any]:
    text = (text or "").strip()
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    if m:
        return json.loads(m.group(1))
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return json.loads(text[start : end + 1])
    raise ValueError("No JSON object found in translation response")


def validate_translation_batch(raw: dict[str, Any], expected_ids: list[str]) -> TranslationBatchSchema:
    batch = TranslationBatchSchema.model_validate(raw)
    got = [i.utterance_id for i in batch.items]
    if got != expected_ids:
        raise ValueError(f"Translation IDs mismatch. expected={expected_ids} got={got}")
    for item in batch.items:
        if not item.translated_text.strip():
            raise ValueError(f"Empty translation for {item.utterance_id}")
    return batch


def build_translation_prompt(items: list[dict[str, Any]], context: dict[str, Any] | None = None) -> str:
    context = context or {}
    payload = {
        "task": "Translate Chinese drama dialogue into natural spoken Khmer for dubbing.",
        "rules": [
            "Preserve meaning; do not invent facts or dialogue.",
            "Use natural Cambodian Khmer suitable for drama dubbing.",
            "Choose pronouns from relationship/context (e.g. បង/អូន/លោក/អ្នកនាង/ឯង/ខ្ញុំ) not from voice pitch.",
            "Keep names/terms consistent using glossary/characters.",
            "Keep each translation concise when possible for lip/timing sync.",
            "Preserve item identity and order exactly.",
            "Return JSON only with shape: {\"items\":[{\"utterance_id\":...,\"speaker_key\":...,\"source_text\":...,\"translated_text\":...,\"start_seconds\":...,\"end_seconds\":...,\"notes\":...}]}"
        ],
        "characters": context.get("characters", {}),
        "glossary": context.get("glossary", {}),
        "previous_context": context.get("previous", []),
        "upcoming_context": context.get("upcoming", []),
        "items": items,
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)
