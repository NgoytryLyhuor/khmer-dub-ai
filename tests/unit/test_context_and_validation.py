from __future__ import annotations

import pytest

from dubbing.translation.base import extract_json_object, validate_translation_batch
from dubbing.translation.context import SimpleContextBuilder


def test_context_for_batch_excludes_current_batch_from_previous_and_upcoming():
    items = [{"utterance_id": f"U{i}", "speaker_key": "S1", "source_text": f"line {i}"} for i in range(10)]
    ctx = SimpleContextBuilder(glossary={"王": "វ៉ាង"}).build_for_batch(items, 4, 7, window=2)
    assert [i["utterance_id"] for i in ctx["previous"]] == ["U2", "U3"]
    assert [i["utterance_id"] for i in ctx["upcoming"]] == ["U7", "U8"]
    assert ctx["glossary"]["王"] == "វ៉ាង"


def test_validate_translation_batch_rejects_id_mismatch_and_empty_text():
    raw = {"items": [
        {"utterance_id": "U1", "source_text": "a", "translated_text": "អា", "start_seconds": 0.0, "end_seconds": 1.0},
    ]}
    with pytest.raises(ValueError, match="IDs mismatch"):
        validate_translation_batch(raw, ["U2"])

    raw["items"][0]["utterance_id"] = "U2"
    raw["items"][0]["translated_text"] = "  "
    with pytest.raises(ValueError):
        validate_translation_batch(raw, ["U2"])


def test_extract_json_object_rejects_garbage():
    with pytest.raises(ValueError, match="No JSON object"):
        extract_json_object("not json at all")
