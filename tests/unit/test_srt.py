from __future__ import annotations

from dubbing.subtitles.srt import SRTEntry, format_srt_timestamp, parse_srt_timestamp, render_srt


def test_srt_timestamp_roundtrip():
    ts = format_srt_timestamp(3661.234)
    assert ts == "01:01:01,234"
    assert abs(parse_srt_timestamp(ts) - 3661.234) < 0.001


def test_render_srt_basic():
    srt = render_srt([SRTEntry(1, 0.0, 1.5, "សួស្តី")])
    assert "00:00:00,000 --> 00:00:01,500" in srt
    assert "សួស្តី" in srt
