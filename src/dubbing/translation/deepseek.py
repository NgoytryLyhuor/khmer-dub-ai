from __future__ import annotations

import os
from typing import Any

import httpx

from dubbing.translation.base import build_translation_prompt, extract_json_object, validate_translation_batch


class DeepSeekTranslator:
    name = "deepseek"

    def __init__(self, model: str | None = None, api_key: str | None = None, timeout: int = 60, endpoint: str | None = None, temperature: float = 0.2):
        self.model = model or os.environ.get("DEEPSEEK_MODEL", "deepseek-chat")
        self.api_key = api_key or os.environ.get("DEEPSEEK_API_KEY")
        self.timeout = timeout
        self.endpoint = endpoint or os.environ.get("DEEPSEEK_ENDPOINT", "https://api.deepseek.com/chat/completions")
        self.temperature = temperature

    def translate_batch(self, items: list[dict[str, Any]], context: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        if not self.api_key:
            raise RuntimeError("DEEPSEEK_API_KEY is not set")
        prompt = build_translation_prompt(items, context)
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        body = {
            "model": self.model,
            "temperature": self.temperature,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": "You translate Chinese drama dialogue to natural spoken Khmer. Return JSON only."},
                {"role": "user", "content": prompt},
            ],
        }
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(self.endpoint, headers=headers, json=body)
            resp.raise_for_status()
            data = resp.json()
        text = data["choices"][0]["message"]["content"]
        raw = extract_json_object(text)
        validated = validate_translation_batch(raw, [i["utterance_id"] for i in items])
        return [i.model_dump() for i in validated.items]
