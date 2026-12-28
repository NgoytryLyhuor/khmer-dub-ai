from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List

from dubbing.models import Utterance


@dataclass
class SRTEntry:
    index: int
    start_seconds: float
    end_seconds: float
    text: str


def format_srt_timestamp(seconds: float) -> str:
    ms_total = max(0, int(round(seconds * 1000)))
    hours, rem = divmod(ms_total, 3600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def parse_srt_timestamp(ts: str) -> float:
    # 00:00:01,234
    hms, ms = ts.split(",")
    h, m, s = hms.split(":")
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000.0


def wrap_text(text: str, max_chars: int = 42, max_lines: int = 2) -> str:
    words = (text or "").strip().split()
    if not words:
        return ""
    lines: list[str] = []
    cur = ""
    for w in words:
        candidate = (cur + " " + w).strip()
        if len(candidate) <= max_chars:
            cur = candidate
        else:
            if cur:
                lines.append(cur)
            cur = w
            if len(lines) >= max_lines - 1:
                # Put rest on last line.
                # (Simple wrap; Khmer spacing can be irregular, but this is safe.)
                pass
    if cur:
        lines.append(cur)
    if len(lines) > max_lines:
        lines = lines[: max_lines - 1] + [" ".join(lines[max_lines - 1 :])]
    return "\n".join(lines)


def render_srt(entries: Iterable[SRTEntry], max_chars: int = 42, max_lines: int = 2) -> str:
    blocks: list[str] = []
    for i, e in enumerate(entries, start=1):
        start = min(e.start_seconds, e.end_seconds)
        end = max(e.end_seconds, start + 0.2)
        text = wrap_text(e.text, max_chars=max_chars, max_lines=max_lines).strip()
        if not text:
            continue
        blocks.append(f"{i}\n{format_srt_timestamp(start)} --> {format_srt_timestamp(end)}\n{text}")
    return "\n\n".join(blocks) + ("\n" if blocks else "")


def utterances_to_srt_entries(utterances: list[Utterance] | list[dict], text_field: str = "translated_text") -> list[SRTEntry]:
    entries: list[SRTEntry] = []
    for idx, u in enumerate(utterances, start=1):
        if isinstance(u, dict):
            start = float(u.get("start_seconds", 0.0))
            end = float(u.get("end_seconds", start))
            text = str(u.get(text_field) or u.get("source_text") or "")
        else:
            start = u.start_seconds
            end = u.end_seconds
            text = getattr(u, text_field, None) or u.source_text
        entries.append(SRTEntry(index=idx, start_seconds=start, end_seconds=end, text=text))
    return entries
