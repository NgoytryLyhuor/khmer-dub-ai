from __future__ import annotations

import os
from typing import Any

import httpx

from dubbing.translation.base import build_translation_prompt, extract_json_object, validate_translation_batch


class GeminiTranslator:
    name = "gemini"

    def __init__(self, model: str | None = None, api_key: str | None = None, timeout: int = 60, temperature: float = 0.2):
        self.model = model or os.environ.get("GEMINI_MODEL", "gemini-1.5-flash")
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY")
        self.timeout = timeout
        self.temperature = temperature

    def translate_batch(self, items: list[dict[str, Any]], context: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        if not self.api_key:
            raise RuntimeError("GEMINI_API_KEY is not set")
        prompt = build_translation_prompt(items, context)
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent?key={self.api_key}"
        body = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": self.temperature, "responseMimeType": "application/json"},
        }
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(url, json=body)
            resp.raise_for_status()
            data = resp.json()
        text = data["candidates"][0]["content"]["parts"][0]["text"]
        raw = extract_json_object(text)
        validated = validate_translation_batch(raw, [i["utterance_id"] for i in items])
        return [i.model_dump() for i in validated.items]
