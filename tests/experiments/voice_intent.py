"""Prototype Vietnamese voice command intent router for EchoCare v2."""
from __future__ import annotations

from dataclasses import dataclass
import re
import unicodedata


@dataclass(frozen=True)
class VoiceIntent:
    intent: str
    raw_text: str
    query: str = ""
    category: str = ""
    mode: str = ""


def normalize_vi(text: str) -> str:
    """Lowercase and strip Vietnamese diacritics for robust keyword matching."""
    text = text.casefold().replace("đ", "d")
    decomposed = unicodedata.normalize("NFD", text)
    ascii_text = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    return re.sub(r"[^a-z0-9 ]+", " ", ascii_text).strip()


def parse_voice_command(text: str) -> VoiceIntent:
    """Classify a Vietnamese transcript into an EchoCare action intent."""
    raw = text.strip()
    norm = normalize_vi(raw)
    if not norm:
        return VoiceIntent(intent="unknown", raw_text=raw)

    # 1. Stop / cancel commands
    stop_phrases = (
        "tat nhac", "tat dai", "tat radio", "tat", "dung nhac", "dung doc",
        "ngung doc", "im lang", "dung lai", "dung", "thoi di", "huy",
    )
    if any(norm == p or norm.startswith(p + " ") for p in stop_phrases):
        return VoiceIntent(intent="stop_media", raw_text=raw)

    # 2. Next news item
    if any(p in norm for p in ("tin tiep theo", "bai tiep theo", "doc tiep", "tin khac", "bai khac", "chuyen tin")):
        return VoiceIntent(intent="next_news", raw_text=raw)

    # 3. News reading
    news_triggers = ("doc bao", "tin tuc", "nghe bao", "doc tin", "bao hom nay")
    if any(t in norm for t in news_triggers):
        category = "tin-moi"
        if "suc khoe" in norm or "y te" in norm:
            category = "suc-khoe"
        elif "thoi su" in norm or "xa hoi" in norm:
            category = "thoi-su"
        elif "khoa hoc" in norm or "cong nghe" in norm:
            category = "khoa-hoc"
        return VoiceIntent(intent="read_news", raw_text=raw, category=category)

    # 4. Radio / Music playback
    radio_triggers = ("bat dai", "mo dai", "nghe dai", "radio", "vov")
    if any(t in norm for t in radio_triggers):
        return VoiceIntent(intent="play_music", raw_text=raw, query=raw, mode="radio")

    music_markers = (
        "mo nhac ", "nghe nhac ", "bat nhac ", "phat nhac ",
        "mo bai ", "nghe bai ", "phat bai ", "bat bai ",
    )
    for marker in music_markers:
        if marker in norm:
            query = norm.split(marker, 1)[1].strip()
            return VoiceIntent(intent="play_music", raw_text=raw, query=query or "nhac thu gian", mode="music")
    if any(kw in norm for kw in ("bai nhac", "bai hat", "ban nhac", "nhac", "ca nhac")):
        cleaned = re.sub(
            r"\b(hay|giup|toi|cho|mot|bai|ban|nhac|hat|nghe|mo|phat|bat|di|nhe|voi)\b",
            " ",
            norm,
        )
        query = re.sub(r"\s+", " ", cleaned).strip() or "nhac viet"
        return VoiceIntent(intent="play_music", raw_text=raw, query=query, mode="music")

    # 5. Care / Medication / Time check
    if any(p in norm for p in ("uong thuoc", "lich thuoc", "may gio", "gio giac")):
        return VoiceIntent(intent="care_reminder", raw_text=raw)

    # 6. Default fallback: object search (reuse existing vision search)
    return VoiceIntent(intent="find_object", raw_text=raw, query=raw)
