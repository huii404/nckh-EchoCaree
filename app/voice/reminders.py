"""Parse explicit Vietnamese reminder commands and resolve their schedule."""
import re
from datetime import datetime, timedelta, timezone

from app.voice.intent import normalize_vi

VI_TIME = timezone(timedelta(hours=7))
NUMBERS = {"mot": 1, "hai": 2, "ba": 3, "bon": 4, "nam": 5,
           "sau": 6, "bay": 7, "tam": 8, "chin": 9, "muoi": 10,
           "muoi lam": 15, "hai muoi": 20, "ba muoi": 30, "sau muoi": 60}
NUMBER = r"(\d{1,3}|" + "|".join(sorted(NUMBERS, key=len, reverse=True)) + ")"


def number(value):
    return int(value) if value.isdigit() else NUMBERS[value]


def parse_reminder(text, now):
    clock_text = re.sub(r"(?<=\d)[:hH](?=\d)", " giờ ", text)
    norm = re.sub(r"\s+", " ", normalize_vi(clock_text))
    if norm in {"con bao lau", "con bao lau nua", "lich nhac", "lich nhac hom nay"}:
        return {"action": "list"}
    if norm in {"xong", "da xong", "xac nhan da xong"}:
        return {"action": "done"}
    match = re.fullmatch(r"huy (?:loi nhac|hen gio)(?: (?:so )?(\d{1,18}|[a-z ]+))?", norm)
    if match:
        value = match[1]
        if value and not value.isdigit() and value not in NUMBERS:
            return {"action": "help"}
        return {"action": "cancel", "id": number(value) if value else None}
    match = re.fullmatch(rf"hoan(?: loi nhac)?(?: {NUMBER} phut)?", norm)
    if match:
        minutes = number(match[1]) if match[1] else 5
        return {"action": "snooze", "seconds": 60 * minutes}
    explicit = norm.startswith(("nhac toi ", "hen gio ", "dat hen gio ", "dat gio ", "dat lich "))
    timed_reminder = norm.startswith("nhac ") and any(word in norm for word in (" luc ", " sau "))
    if not explicit and not timed_reminder:
        return None

    match = re.search(rf"\b(?:sau )?{NUMBER} (phut|giay|gio)(?: nua)?$", norm)
    waiting = match and (" sau " in norm or "hen gio" in norm or norm.endswith(" nua"))
    if waiting and " luc " not in norm:
        seconds = number(match[1]) * {"giay": 1, "phut": 60, "gio": 3600}[match[2]]
        if not 1 <= seconds <= 86400:
            return {"action": "help"}
        title = re.split(r"\s+sau\s+", text, maxsplit=1, flags=re.IGNORECASE)[0]
        title = re.sub(r"^(?:nhắc(?: tôi)?|(?:đặt )?hẹn giờ)\s*", "", title, flags=re.IGNORECASE)
        if title == text or "hen gio" in norm:
            title = "Bộ đếm giờ"
        return {"action": "create", "title": title.strip(" ,.")[:120] or "Bộ đếm giờ",
                "due_at": now + seconds, "daily": False}
    match = re.search(rf"\bluc {NUMBER}(?: gio(?: {NUMBER}(?: phut)?)?)?(?: (sang|chieu|toi))?(?: (moi ngay|hang ngay|moi sang|moi chieu|moi toi))?$", norm)
    if match:
        hour = number(match[1])
        minute = number(match[2]) if match[2] else 0
        period = match[3] or (match[4] or "").split(" ")[-1]
        if 1 <= hour <= 12 and not period.startswith(("sang", "chieu", "toi")) and not re.search(r"\d[:hH]\d", text):
            return {"action": "clarify_period"}
        if period in {"chieu", "toi"} and hour < 12:
            hour += 12
        if period == "sang" and hour == 12:
            hour = 0
        if hour < 24 and minute < 60:
            current = datetime.fromtimestamp(now, VI_TIME)
            due = current.replace(hour=hour, minute=minute, second=0, microsecond=0)
            if due.timestamp() <= now:
                due += timedelta(days=1)
            title = re.split(r"\s+l[uú]c\s+", text, maxsplit=1, flags=re.IGNORECASE)[0]
            title = re.sub(r"^(?:nh[aắ]c(?: t[oô]i)?|(?:đặt|dat) (?:hẹn giờ|giờ|lịch|gio|lich)|hẹn giờ)\s*", "", title, flags=re.IGNORECASE)
            return {"action": "create", "title": title.strip(" ,.")[:120] or "Lời nhắc",
                    "due_at": int(due.timestamp()), "daily": bool(match[4])}
    return {"action": "help"}
