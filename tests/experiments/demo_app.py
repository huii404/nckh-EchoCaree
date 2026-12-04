"""Standalone FastAPI sandbox for testing Mic + News Reading + Music/Radio in tests/experiments/.

Run with:
    .\\.venv\\Scripts\\uvicorn.exe tests.experiments.demo_app:app --host 127.0.0.1 --port 8001 --reload
"""
from __future__ import annotations

from contextlib import asynccontextmanager
from dataclasses import asdict
from email.utils import parsedate_to_datetime
from datetime import timezone, timedelta
from pathlib import Path
import threading
from typing import Any

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, Response, StreamingResponse

from tests.experiments.music_platform import (
    list_radio_stations,
    search_itunes_music,
    search_ytdlp_audio,
)
from tests.experiments.news_crawler import extract_article_content, fetch_article_text, fetch_rss_news
from tests.experiments.tts_vi import (
    AVAILABLE_VI_VOICES,
    stream_vietnamese_mp3,
    synthesize_vietnamese_mp3,
)
from tests.experiments.voice_intent import parse_voice_command


def _warm_rss_cache() -> None:
    try:
        fetch_rss_news(source="vnexpress", category="tin-moi", limit=5, timeout=5.0)
    except Exception:
        pass


@asynccontextmanager
async def lifespan(_app: FastAPI):
    threading.Thread(target=_warm_rss_cache, daemon=True).start()
    yield


app = FastAPI(title="EchoCare v2 · Experiments Sandbox", version="0.3.0", lifespan=lifespan)
DEMO_HTML = Path(__file__).with_name("demo.html")

_cursor_lock = threading.Lock()
_news_cursors: dict[str, dict[str, Any]] = {}

_CATEGORY_LABELS = {
    "tin-moi": "tin mới nhất",
    "suc-khoe": "sức khỏe",
    "thoi-su": "thời sự",
    "khoa-hoc": "khoa học công nghệ",
}


def _build_news_speech(article: dict[str, Any], category: str, index: int, is_next: bool = False) -> str:
    """Build a concise, natural Vietnamese news bulletin from RSS without extra HTML round-trips."""
    cat_label = _CATEGORY_LABELS.get(category, "tin tức")
    title = article.get("title", "").strip()
    summary = article.get("summary", "").strip()

    published = article.get("published_at", "").strip()
    time_phrase = "Thời gian đăng chưa được cung cấp. "
    if published:
        try:
            date = parsedate_to_datetime(published).astimezone(timezone(timedelta(hours=7)))
            time_phrase = f"Đăng lúc {date.hour} giờ {date.minute:02d}, ngày {date.day} tháng {date.month} năm {date.year}. "
        except (TypeError, ValueError, OverflowError):
            try:
                from datetime import datetime
                date = datetime.fromisoformat(published.replace("Z", "+00:00")).astimezone(timezone(timedelta(hours=7)))
                time_phrase = f"Đăng lúc {date.hour} giờ {date.minute:02d}, ngày {date.day} tháng {date.month} năm {date.year}. "
            except (TypeError, ValueError, OverflowError):
                pass
    source_names = {"vnexpress": "VnExpress", "tuoitre": "Tuổi Trẻ", "dantri": "Dân Trí"}
    source = source_names.get(article.get("source", "").casefold(), article.get("source", "") or "nguồn tin")
    intro = f"Tin mới nhất mục {cat_label} từ {source}. {time_phrase}{title}."
    if summary and summary.casefold() != title.casefold():
        return f"{intro} {summary}".strip()
    return intro


@app.get("/")
def index() -> FileResponse:
    return FileResponse(DEMO_HTML)


@app.get("/api/exp/tts")
async def tts_vietnamese_stream(text: str, voice: str = "female") -> StreamingResponse:
    clean = text.strip()
    if not clean:
        raise HTTPException(status_code=422, detail="Thiếu nội dung cần đọc.")
    voice_name = AVAILABLE_VI_VOICES.get(voice, AVAILABLE_VI_VOICES["female"])
    return StreamingResponse(
        stream_vietnamese_mp3(clean[:3000], voice=voice_name),
        media_type="audio/mpeg",
        headers={"Cache-Control": "no-cache"},
    )


@app.post("/api/exp/tts")
async def tts_vietnamese(payload: dict[str, Any]) -> Response:
    text = str(payload.get("text", "")).strip()
    voice_key = str(payload.get("voice", "female"))
    voice_name = AVAILABLE_VI_VOICES.get(voice_key, AVAILABLE_VI_VOICES["female"])
    if not text:
        raise HTTPException(status_code=422, detail="Thiếu nội dung cần đọc.")
    try:
        audio_bytes = await synthesize_vietnamese_mp3(text[:3000], voice=voice_name)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Không tạo được giọng đọc tiếng Việt: {exc}") from exc
    return Response(content=audio_bytes, media_type="audio/mpeg")


@app.get("/api/exp/news")
def get_news(source: str = "vnexpress", category: str = "tin-moi", limit: int = 5) -> dict[str, Any]:
    limit = max(1, min(limit, 15))
    try:
        items = fetch_rss_news(source=source, category=category, limit=limit)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Không tải được RSS: {exc}") from exc
    serialized = [{**asdict(i), "tts_text": i.to_tts_text()} for i in items]
    if serialized:
        serialized[0]["tts_text"] = _build_news_speech(serialized[0], category, 0, is_next=False)
    return {"source": source, "category": category, "items": serialized}


@app.get("/api/exp/news/article")
def get_article(url: str) -> dict[str, Any]:
    from urllib.parse import urlparse
    parsed_url = urlparse(url)
    if parsed_url.scheme != "https" or parsed_url.hostname not in {"vnexpress.net", "www.vnexpress.net", "tuoitre.vn", "www.tuoitre.vn", "dantri.com.vn", "www.dantri.com.vn"}:
        raise HTTPException(status_code=422, detail="URL bài báo không hợp lệ.")
    try:
        allowed_hosts = {"vnexpress.net", "www.vnexpress.net", "tuoitre.vn", "www.tuoitre.vn", "dantri.com.vn", "www.dantri.com.vn"}
        with httpx.Client(timeout=10.0, follow_redirects=True, max_redirects=5, headers={"User-Agent": "EchoCare-v2-NewsReader/0.1 (+local-research)"}) as client:
            response = client.get(url)
            response.raise_for_status()
            if urlparse(str(response.url)).hostname not in allowed_hosts:
                raise HTTPException(status_code=422, detail="URL bài báo chuyển hướng tới miền không được hỗ trợ.")
            paragraphs, truncated = extract_article_content(response.text, max_paragraphs=8)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Không tải được bài viết: {exc}") from exc
    return {"url": url, "paragraphs": paragraphs, "truncated": truncated, "tts_text": " ".join(paragraphs)}


@app.get("/api/exp/media/radio")
def get_radio(q: str = "") -> dict[str, Any]:
    return {"items": [asdict(item) for item in list_radio_stations(q)]}


@app.get("/api/exp/media/search")
def search_media(q: str = "nhac thu gian", limit: int = 5) -> dict[str, Any]:
    if not q.strip():
        raise HTTPException(status_code=422, detail="Hãy nhập tên bài hát hoặc nghệ sĩ.")
    tracks: list[dict[str, Any]] = []
    try:
        itunes_tracks = search_itunes_music(q, limit=limit)
        tracks.extend(asdict(item) for item in itunes_tracks)
    except Exception as exc:
        yt_fallback = search_ytdlp_audio(q)
        if yt_fallback:
            tracks.append(asdict(yt_fallback))
        else:
            raise HTTPException(status_code=502, detail=f"Không tìm được nhạc: {exc}") from exc
    if not tracks:
        yt_fallback = search_ytdlp_audio(q)
        if yt_fallback:
            tracks.append(asdict(yt_fallback))
    return {"query": q, "items": tracks}


@app.post("/api/exp/voice/command")
def voice_command(payload: dict[str, Any], request: Request, response: Response) -> dict[str, Any]:
    session_id = request.cookies.get("echocare_exp_session")
    if not session_id:
        import secrets
        session_id = secrets.token_urlsafe(18)
        response.set_cookie("echocare_exp_session", session_id, max_age=30 * 24 * 60 * 60, httponly=True, samesite="lax")
    text = str(payload.get("text", "")).strip()
    if not text:
        raise HTTPException(status_code=422, detail="Thiếu nội dung lệnh giọng nói.")
    parsed = parse_voice_command(text)

    if parsed.intent == "read_news":
        category = parsed.category or "tin-moi"
        data = get_news(source="vnexpress", category=category, limit=5)
        items = data["items"]
        with _cursor_lock:
            _news_cursors[session_id] = {"category": category, "index": 0, "items": items}
        if not items:
            return {"intent": parsed.intent, "speech_text": "Xin lỗi, hiện tại mình chưa lấy được bản tin mới nào."}
        first = items[0]
        return {"intent": parsed.intent, "category": category, "article": first, "speech_text": first["tts_text"]}

    if parsed.intent == "next_news":
        with _cursor_lock:
            cursor = _news_cursors.setdefault(session_id, {"category": "tin-moi", "index": -1, "items": []})
            category = cursor.get("category", "tin-moi")
            items = list(cursor.get("items") or [])
            if items and cursor["index"] + 1 < len(items):
                cursor["index"] += 1
                idx = cursor["index"]
                item = items[idx]
            else:
                item = None
                idx = -1
        if item is None:
            if items:
                return {"intent": parsed.intent, "end_of_news": True, "speech_text": "Bạn đã nghe hết các tin trong danh sách. Hãy yêu cầu đọc báo để tải tin mới."}
            data = get_news(source="vnexpress", category=category, limit=5)
            items = data["items"]
            if not items:
                return {"intent": parsed.intent, "speech_text": "Hiện chưa có tin tiếp theo để đọc."}
            with _cursor_lock:
                _news_cursors[session_id] = {"category": category, "index": 0, "items": items}
            return {"intent": parsed.intent, "article": items[0], "speech_text": items[0]["tts_text"]}
        item_dict = asdict(item) if not isinstance(item, dict) else dict(item)
        speech = _build_news_speech(item_dict, category, idx, is_next=True)
        item_dict["tts_text"] = speech
        return {"intent": parsed.intent, "article": item_dict, "speech_text": speech}

    if parsed.intent == "play_music":
        if parsed.mode == "radio":
            stations = list_radio_stations(parsed.query)
            if not stations:
                return {"intent": parsed.intent, "mode": "radio", "tracks": [], "speech_text": "Không tìm thấy đài phù hợp."}
            first = asdict(stations[0])
            return {
                "intent": parsed.intent,
                "mode": "radio",
                "track": first,
                "tracks": [asdict(s) for s in stations],
                "speech_text": f"Đang bật {first['title']}.",
            }
        result = search_media(q=parsed.query or "nhac thu gian", limit=5)
        tracks = result["items"]
        if not tracks:
            return {
                "intent": parsed.intent,
                "mode": "music",
                "tracks": [],
                "speech_text": f"Chưa tìm thấy bài hát phù hợp với {parsed.query}.",
            }
        first = tracks[0]
        return {
            "intent": parsed.intent,
            "mode": "music",
            "track": first,
            "tracks": tracks,
            "speech_text": f"Đang mở {first['title']} của {first['artist']}.",
        }

    if parsed.intent == "stop_media":
        with _cursor_lock:
            _news_cursors.pop(session_id, None)
        return {"intent": parsed.intent, "reset": True, "speech_text": "Đã dừng và làm mới phiên."}

    if parsed.intent == "care_reminder":
        return {
            "intent": parsed.intent,
            "speech_text": "Đây là bản thử nghiệm Mic, lịch thuốc sẽ được kết nối khi ghép vào EchoCare chính thức.",
        }

    return {
        "intent": "unknown",
        "query": parsed.query,
        "speech_text": (
            f"Mình nghe được '{text}', nhưng chưa rõ bạn muốn đọc báo hay mở nhạc. "
            "Bạn thử nói: 'Đọc báo hôm nay', 'Mở nhạc Trịnh', hoặc 'Bật đài VOV3' nhé."
        ),
    }
