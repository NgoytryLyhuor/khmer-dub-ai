from __future__ import annotations

from dubbing.translation.base import extract_json_object, validate_translation_batch


def test_extract_json_object_from_fenced_text():
    raw = """```json
{"items":[{"utterance_id":"UTT_000001","speaker_key":"S1","source_text":"你好","translated_text":"សួស្តី","start_seconds":0.0,"end_seconds":1.0}]}
```"""
    obj = extract_json_object(raw)
    assert "items" in obj


def test_validate_translation_batch_preserves_order_and_ids():
    raw = {
        "items": [
            {"utterance_id": "UTT_000001", "speaker_key": "S1", "source_text": "a", "translated_text": "ក", "start_seconds": 0.0, "end_seconds": 1.0},
            {"utterance_id": "UTT_000002", "speaker_key": "S1", "source_text": "b", "translated_text": "ខ", "start_seconds": 1.0, "end_seconds": 2.0},
        ]
    }
    batch = validate_translation_batch(raw, ["UTT_000001", "UTT_000002"])
    assert [i.utterance_id for i in batch.items] == ["UTT_000001", "UTT_000002"]
