from __future__ import annotations

from dubbing.tts.synchronizer import compute_stretch_factor


def test_stretch_factor_within_cap():
    factor, status, _ = compute_stretch_factor(source_duration=3.0, tts_duration=3.6, max_stretch=1.25)
    assert status == "stretched"
    assert abs(factor - 1.2) < 0.001


def test_stretch_factor_needs_review_when_too_long():
    factor, status, _ = compute_stretch_factor(source_duration=3.0, tts_duration=5.0, max_stretch=1.25)
    assert status == "needs_review"
    assert factor == 1.25


def test_short_audio_pads():
    factor, status, _ = compute_stretch_factor(source_duration=3.0, tts_duration=2.0, max_stretch=1.25)
    assert factor == 1.0
    assert status == "padded"
