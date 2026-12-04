"""Route Vietnamese voice transcripts to an explicit application task."""
from __future__ import annotations

from dataclasses import dataclass
import re
import unicodedata


@dataclass(frozen=True)
class VoiceIntent:
    intent: str
    query: str = ""
    category: str = ""
    mode: str = ""


def normalize_vi(text: str) -> str:
    text = unicodedata.normalize("NFD", text.casefold().replace("đ", "d").replace("Đ", "d"))
    return re.sub(r"[^a-z0-9 ]+", " ", "".join(c for c in text if unicodedata.category(c) != "Mn")).strip()


EMERGENCY_PHRASES = frozenset({
    "cuu", "cuu toi", "cuu voi", "cuu toi voi", "cap cuu", "khan cap",
    "toi bi nga", "toi vua bi nga", "toi vua nga", "toi te roi",
    "toi bi te", "toi bi nga roi", "toi nga roi", "goi nguoi giam ho",
    "toi can giup do khan cap", "giup toi toi bi nga", "cuu toi toi bi nga",
    "cuu toi bi nga", "cuu voi toi bi nga", "toi bi nga cuu toi",
    "toi vua bi te", "lam on cuu toi", "echocare cuu toi",
})


def parse_voice_command(text: str) -> VoiceIntent:
    norm = " ".join(normalize_vi(text).split())
    if not norm:
        return VoiceIntent("unknown")

    if norm in EMERGENCY_PHRASES:
        return VoiceIntent("emergency")

    stop_phrases = ("tat nhac", "tat dai", "tat radio", "dung nhac", "dung doc", "ngung doc", "im lang", "dung lai", "dung", "thoi di", "huy")
    if any(norm == phrase or norm.startswith(phrase + " ") for phrase in stop_phrases):
        return VoiceIntent("stop_media")

    # Chỉ dùng camera khi người dùng yêu cầu tìm. Giữ tên vật gốc để hiển thị.
    words = text.split()
    for prefix in ("cho toi tim", "tim giup toi", "hay tim", "tim giup", "tim"):
        count = len(prefix.split())
        if " ".join(normalize_vi(" ".join(words[:count])).split()) != prefix:
            continue
        target = " ".join(words[count:]).strip()
        if normalize_vi(target).split()[:1] in (["mot"], ["cai"], ["con"]):
            target = " ".join(words[count + 1:])
        return VoiceIntent("find_object", query=target) if normalize_vi(target) else VoiceIntent("unknown")

    if any(phrase in norm for phrase in ("tin tiep theo", "bai tiep theo", "doc tiep", "tin khac", "bai khac", "chuyen tin")):
        return VoiceIntent("next_news")

    if any(phrase in norm for phrase in ("doc chi tiet", "doc het bai", "doc toan bai", "doc bai nay")):
        return VoiceIntent("read_full_article")

    if re.search(r"\b(?:(?:doc|nghe) (?:mot )?(?:bai |ban )?(?:bao|tin)|tin tuc|bao hom nay)\b", norm):
        category = "tin-moi"
        if "suc khoe" in norm or "y te" in norm:
            category = "suc-khoe"
        elif "thoi su" in norm or "xa hoi" in norm:
            category = "thoi-su"
        elif "khoa hoc" in norm or "cong nghe" in norm:
            category = "khoa-hoc"
        return VoiceIntent("read_news", category=category)

    if any(trigger in norm for trigger in ("bat dai", "mo dai", "nghe dai", "radio", "vov")):
        station = next((name for name in ("vov1", "vov2", "vov3", "giao thong") if name in norm), "radio")
        return VoiceIntent("play_music", query=station, mode="radio")

    for marker in ("mo nhac ", "nghe nhac ", "bat nhac ", "phat nhac ", "mo bai ", "nghe bai ", "phat bai ", "bat bai "):
        if marker in norm:
            return VoiceIntent("play_music", query=norm.split(marker, 1)[1].strip() or "nhac thu gian", mode="music")
    if any(word in norm for word in ("bai nhac", "bai hat", "ban nhac", "nhac", "ca nhac")):
        cleaned = re.sub(r"\b(hay|giup|toi|cho|mot|bai|ban|nhac|hat|nghe|mo|phat|bat|di|nhe|voi)\b", " ", norm)
        return VoiceIntent("play_music", query=re.sub(r"\s+", " ", cleaned).strip() or "nhac viet", mode="music")

    return VoiceIntent("unknown")
