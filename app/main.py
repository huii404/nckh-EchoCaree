from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import unicodedata
from datetime import date
import json
import logging
import math
import re
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

import httpx
from app.nearby_facilities import nearby_facilities
from app.config import Settings
from app.alerts import send_acceleration_email, send_voice_emergency_email
from app.care_store import CareStore
from app.events import EventHub
from app.state import AppState
from app.vision.pipeline import VisionPipeline
from app.voice.reminders import parse_reminder, VI_TIME
from app.voice.intent import parse_voice_command
from tests.experiments.news_crawler import fetch_article_text, fetch_rss_news
from tests.experiments.music_platform import search_itunes_music, search_ytdlp_audio
from tests.experiments.tts_vi import AVAILABLE_VI_VOICES, stream_vietnamese_mp3
from tests.experiments.demo_app import _build_news_speech
from urllib.parse import urlparse
import threading
import uuid
import time
from tests.experiments.music_platform import list_radio_stations
from dataclasses import asdict

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("echocare")
settings = Settings.from_env()
events = EventHub(history_size=settings.event_history_size)
state = AppState()
pipeline = VisionPipeline(settings)
care_store = CareStore(settings.database_path)
camera_generation = 0
frame_in_flight = False
media_slots = asyncio.Semaphore(2)
inference_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="echocare-yolo")
_news_cursors: dict[int, dict[str, Any]] = {}
_last_article_by_account: dict[int, str] = {}
_news_history: dict[int, deque[str]] = {}
_last_news_source: dict[int, str] = {}
_music_history: dict[tuple[int, str], deque[str]] = {}
_pending_playback: dict[tuple[int, str], tuple] = {}
_voice_lock = threading.RLock()
_VOICE_MEDIA_HOSTS = {"vnexpress.net", "www.vnexpress.net", "tuoitre.vn", "www.tuoitre.vn", "dantri.com.vn", "www.dantri.com.vn"}
_weather_cache: dict[tuple[float, float], tuple[float, dict[str, Any]]] = {}
_geocode_cache: dict[str, tuple[float, list[dict[str, Any]]]] = {}


def _fetch_latest_news(category: str, limit: int = 5):
    """Fetch publishers concurrently, dedupe syndicated headlines, return newest first."""
    sources = ("vnexpress", "tuoitre", "dantri")
    items = []
    errors = []
    from tests.experiments.news_crawler import RSS_FEEDS
    available = [source for source in sources if category in RSS_FEEDS.get(source, {})]
    with ThreadPoolExecutor(max_workers=max(1, len(available))) as pool:
        futures = {pool.submit(fetch_rss_news, source=source, category=category, limit=max(limit, 15), timeout=5.0): source for source in available}
        for future in as_completed(futures):
            try:
                items.extend(future.result())
            except Exception as exc:
                errors.append(exc)
    if not items and errors:
        raise errors[-1]
    from email.utils import parsedate_to_datetime
    from datetime import datetime
    def published(item):
        value = item.published_at
        try:
            return parsedate_to_datetime(value).timestamp()
        except (TypeError, ValueError, OverflowError):
            try:
                return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
            except (TypeError, ValueError, OverflowError):
                return 0
    items.sort(key=published, reverse=True)
    unique = []
    seen_titles = set()
    for item in items:
        title_key = " ".join(unicodedata.normalize("NFD", item.title.casefold().replace("đ", "d")).split())
        title_key = "".join(char for char in title_key if unicodedata.category(char) != "Mn")
        if title_key in seen_titles:
            continue
        seen_titles.add(title_key)
        unique.append(item)
    # Keep a per-publisher window so a prolific feed cannot crowd out every
    # other publisher before the per-account diversity selector runs.
    return unique[:max(1, limit) * max(1, len(available))]


def _news_item_key(item) -> str:
    return item.link or f"{item.source}:{item.title.casefold()}"


def _select_unheard_news(account_id: int, items: list):
    history = _news_history.setdefault(account_id, deque(maxlen=60))
    unseen = [item for item in items if _news_item_key(item) not in history]
    if not unseen:
        return None, -1
    last_source = _last_news_source.get(account_id)
    newest_time = max((_news_timestamp(item) for item in unseen), default=0)
    # Prefer a different publisher when its story is still recent (within 4h).
    alternatives = [item for item in unseen if item.source != last_source and
                    (not newest_time or not _news_timestamp(item) or newest_time - _news_timestamp(item) <= 4 * 3600)]
    selected = alternatives[0] if alternatives else unseen[0]
    return selected, items.index(selected)


def _news_timestamp(item) -> float:
    from email.utils import parsedate_to_datetime
    value = item.published_at
    try:
        return parsedate_to_datetime(value).timestamp()
    except (TypeError, ValueError, OverflowError):
        try:
            return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
        except (TypeError, ValueError, OverflowError):
            return 0


def _warm_news_cache() -> None:
    try:
        _fetch_latest_news("tin-moi", 15)
    except Exception:
        logger.debug("Warm RSS cache failed", exc_info=True)


@asynccontextmanager
async def lifespan(app: FastAPI):
    events.bind_loop(asyncio.get_running_loop())
    care_store.initialize()
    threading.Thread(target=_warm_news_cache, daemon=True, name="echocare-rss-warmup").start()
    if pipeline.status != "ready":
        raise RuntimeError(
            "YOLO model is unavailable. Install requirements.txt in the active .venv "
            f"and verify checkpoint '{settings.model_path}'. Details: {pipeline.load_error}"
        )
    await asyncio.get_running_loop().run_in_executor(inference_executor, pipeline.warmup)
    state.set_status(backend="ready", camera="stopped", model=pipeline.status)
    yield
    state.set_status(backend="stopped", camera="stopped")
    inference_executor.shutdown(wait=True, cancel_futures=True)


class FrameBodyLimitMiddleware:
    """Reject oversized camera frames while they are being received."""

    def __init__(self, app, max_bytes: int) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http" or scope.get("path") != "/api/v1/vision/frame":
            await self.app(scope, receive, send)
            return

        headers = {key.lower(): value for key, value in scope.get("headers", [])}
        content_length = headers.get(b"content-length")
        if content_length:
            try:
                if int(content_length) > self.max_bytes:
                    await self._reject(send, 413, "Frame exceeds configured limit")
                    return
            except ValueError:
                await self._reject(send, 400, "Invalid Content-Length")
                return

        received = 0

        async def limited_receive():
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > self.max_bytes:
                    raise FrameTooLarge
            return message

        try:
            await self.app(scope, limited_receive, send)
        except FrameTooLarge:
            await self._reject(send, 413, "Frame exceeds configured limit")

    @staticmethod
    async def _reject(send, status_code: int, detail: str) -> None:
        body = json.dumps({"detail": detail}).encode("utf-8")
        await send({"type": "http.response.start", "status": status_code,
                    "headers": [(b"content-type", b"application/json"),
                                (b"content-length", str(len(body)).encode("ascii"))]})
        await send({"type": "http.response.body", "body": body})


class FrameTooLarge(Exception):
    pass


app = FastAPI(title="EchoCaree v2", version="0.1.0", lifespan=lifespan)
app.add_middleware(FrameBodyLimitMiddleware, max_bytes=settings.max_frame_bytes)
app.mount("/static", StaticFiles(directory=str(settings.web_dir)), name="static")


@app.middleware("http")
async def require_local_account(request: Request, call_next):
    path = request.url.path
    if (path.startswith("/api/v1/") and not path.startswith("/api/v1/auth/")) or path == "/api/exp/tts":
        account = care_store.authenticate(request.cookies.get("echocare_session"))
        if not account:
            return JSONResponse(status_code=401, content={"detail": "Đăng nhập để tiếp tục."})
        request.state.account = account
    if path == "/api/exp/tts":
        account = care_store.authenticate(request.cookies.get("echocare_session"))
        if not account:
            return JSONResponse(status_code=401, content={"detail": "Đăng nhập để tiếp tục."})
    return await call_next(request)


@app.get("/")
def dashboard() -> FileResponse:
    return FileResponse(settings.web_dir / "index.html")


def _auth_cookie(response: Any, request: Request, token: str) -> None:
    response.set_cookie("echocare_session", token, max_age=14 * 24 * 60 * 60,
                        httponly=True, secure=request.url.scheme == "https",
                        samesite="lax", path="/")


@app.get("/api/v1/auth/session")
def auth_session(request: Request) -> dict[str, Any]:
    return {"registered": care_store.has_account(),
            "authenticated": bool(care_store.authenticate(request.cookies.get("echocare_session"))),
            "account": care_store.authenticate(request.cookies.get("echocare_session"))}


@app.post("/api/v1/auth/register")
def auth_register(payload: dict[str, Any], request: Request) -> JSONResponse:
    full_name = str(payload.get("full_name", "")).strip()
    email = str(payload.get("email", "")).strip()
    phone = str(payload.get("phone", "")).strip()
    password = str(payload.get("password", ""))
    patient_payload = payload.get("patient") if isinstance(payload.get("patient"), dict) else {}
    patient = {
        "full_name": str(patient_payload.get("full_name", "")).strip(),
        "date_of_birth": str(patient_payload.get("date_of_birth", "")).strip(),
        "vision_status": str(patient_payload.get("vision_status", "")).strip(),
        "medical_notes": str(patient_payload.get("medical_notes", "")).strip(),
    }
    if not full_name or len(full_name) > 160:
        raise HTTPException(status_code=422, detail="Hãy nhập họ tên (tối đa 160 ký tự).")
    if not re.fullmatch(r"[^\s@]+@[^\s@]+\.[^\s@]+", email) or len(email) > 254:
        raise HTTPException(status_code=422, detail="Email chưa hợp lệ.")
    if len(phone) > 40 or len(password) < 10 or len(password) > 256:
        raise HTTPException(status_code=422, detail="Mật khẩu cần có từ 10 đến 256 ký tự.")
    if len(patient["full_name"]) > 160 or len(patient["vision_status"]) > 120 or len(patient["medical_notes"]) > 4000:
        raise HTTPException(status_code=422, detail="Thông tin hồ sơ người được chăm sóc quá dài.")
    if patient["date_of_birth"]:
        try:
            date.fromisoformat(patient["date_of_birth"])
        except ValueError as exc:
            raise HTTPException(status_code=422, detail="Ngày sinh chưa hợp lệ.") from exc
    try:
        token, account = care_store.create_account(full_name, email, phone, password, patient)
    except ValueError as exc:
        if str(exc) == "account_exists":
            raise HTTPException(status_code=409, detail="Tài khoản đã được tạo. Hãy đăng nhập.") from exc
        raise
    response = JSONResponse({"account": account}, status_code=201)
    _auth_cookie(response, request, token)
    return response


@app.post("/api/v1/auth/login")
def auth_login(payload: dict[str, Any], request: Request) -> JSONResponse:
    result = care_store.login(str(payload.get("email", "")), str(payload.get("password", "")))
    if not result:
        raise HTTPException(status_code=401, detail="Email hoặc mật khẩu không đúng.")
    token, account = result
    response = JSONResponse({"account": account})
    _auth_cookie(response, request, token)
    return response


@app.post("/api/v1/auth/logout")
def auth_logout(request: Request) -> JSONResponse:
    care_store.logout(request.cookies.get("echocare_session"))
    response = JSONResponse({"logged_out": True})
    response.delete_cookie("echocare_session", path="/", httponly=True, samesite="lax")
    return response


@app.get("/health")
def health() -> dict[str, Any]:
    snapshot = state.snapshot(model=pipeline.status)
    return {"status": "ok", "model": pipeline.status,
            "model_error": pipeline.load_error,
            "camera": snapshot["status"]["camera"], "model_path": str(settings.model_path),
            "inference_size": settings.inference_size,
            "acceleration_threshold": settings.acceleration_threshold}


@app.get("/api/v1/dashboard/snapshot")
def dashboard_snapshot() -> dict[str, Any]:
    snapshot = state.snapshot(model=pipeline.status)
    snapshot["model_error"] = pipeline.load_error
    snapshot["model_path"] = str(settings.model_path)
    return snapshot


def _day_key(value: str | None) -> str:
    day = value or date.today().isoformat()
    if not isinstance(day, str):
        raise HTTPException(status_code=422, detail="day must be YYYY-MM-DD")
    try:
        return date.fromisoformat(day).isoformat()
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="day must be YYYY-MM-DD") from exc


@app.get("/api/v1/care/profile")
def get_care_profile(request: Request) -> dict[str, Any]:
    return care_store.get_profile(request.state.account["id"])


@app.get("/api/v1/care/medical-records")
def get_medical_records(request: Request) -> dict[str, Any]:
    return care_store.get_medical_records(request.state.account["id"])


@app.post("/api/v1/care/medical-records/{kind}", status_code=201)
def add_medical_record(kind: str, payload: dict[str, Any], request: Request) -> dict[str, Any]:
    required = {"conditions": "name", "allergies": "allergen", "history": "event_type"}
    if kind not in required:
        raise HTTPException(status_code=404, detail="Unknown medical record type")
    if not str(payload.get(required[kind], "")).strip():
        raise HTTPException(status_code=422, detail=f"{required[kind]} is required")
    limits = {"name": 160, "allergen": 160, "event_type": 160, "diagnosed_on": 10, "event_date": 10,
              "status": 40, "source": 40, "reaction": 500, "severity": 40, "facility": 200, "notes": 4000}
    for key, limit in limits.items():
        if len(str(payload.get(key, ""))) > limit:
            raise HTTPException(status_code=422, detail=f"{key} is too long")
    return care_store.add_medical_record(kind, payload, request.state.account["id"])


@app.delete("/api/v1/care/medical-records/{kind}/{record_id}")
def delete_medical_record(kind: str, record_id: int, request: Request) -> dict[str, bool]:
    if kind not in {"conditions", "allergies", "history"}:
        raise HTTPException(status_code=404, detail="Unknown medical record type")
    if not care_store.delete_medical_record(kind, record_id, request.state.account["id"]):
        raise HTTPException(status_code=404, detail="Medical record not found")
    return {"deleted": True}


@app.get("/api/v1/care/nearby-facilities")
def get_nearby_facilities(latitude: float, longitude: float, request: Request):
    if not (-90 <= latitude <= 90 and -180 <= longitude <= 180):
        raise HTTPException(status_code=422, detail="Vị trí không hợp lệ.")
    try:
        return nearby_facilities(latitude, longitude)
    except (httpx.HTTPError, ValueError):
        raise HTTPException(status_code=503, detail="Overpass chưa trả được kết quả. Hãy thử lại sau.") from None


@app.get("/api/v1/care/medical-contacts")
def get_medical_contacts(request: Request) -> dict[str, Any]:
    return {"items": care_store.list_medical_contacts(request.state.account["id"])}


@app.post("/api/v1/care/medical-contacts", status_code=201)
def add_medical_contact(payload: dict[str, Any], request: Request) -> dict[str, Any]:
    name, service_type = str(payload.get("name", "")).strip(), str(payload.get("service_type", "")).strip()
    if not name or len(name) > 160 or service_type not in {"emergency", "hospital", "doctor", "family", "other"}:
        raise HTTPException(status_code=422, detail="Tên và loại liên hệ không hợp lệ.")
    for key in ("specialty", "phone", "address", "area", "hours", "notes"):
        if len(str(payload.get(key, ""))) > (4000 if key == "notes" else 300):
            raise HTTPException(status_code=422, detail=f"{key} is too long")
    return care_store.add_medical_contact(payload, request.state.account["id"])


@app.delete("/api/v1/care/medical-contacts/{contact_id}")
def delete_medical_contact(contact_id: int, request: Request) -> dict[str, bool]:
    if not care_store.delete_medical_contact(contact_id, request.state.account["id"]):
        raise HTTPException(status_code=404, detail="Medical contact not found")
    return {"deleted": True}


def _weather_request(path: str, params: dict[str, Any]) -> dict[str, Any]:
    import httpx
    try:
        with httpx.Client(timeout=8.0, follow_redirects=False, trust_env=False,
                          headers={"User-Agent": "EchoCare-local-prototype/1.0 (non-commercial research)"}) as client:
            response = client.get(path, params=params)
            response.raise_for_status()
            result = response.json()
    except Exception as exc:
        raise HTTPException(status_code=502, detail="Không lấy được dữ liệu thời tiết lúc này.") from exc
    if not isinstance(result, dict):
        raise HTTPException(status_code=502, detail="Nguồn thời tiết trả dữ liệu không hợp lệ.")
    return result


@app.get("/api/v1/weather/search")
def search_weather_locations(q: str, request: Request) -> dict[str, Any]:
    query = q.strip()
    if not 2 <= len(query) <= 100:
        raise HTTPException(status_code=422, detail="Nhập địa danh từ 2 đến 100 ký tự.")
    key = query.casefold()
    cached = _geocode_cache.get(key)
    if cached and cached[0] > time.monotonic():
        return {"items": cached[1]}
    data = _weather_request("https://geocoding-api.open-meteo.com/v1/search", {"name": query, "count": 8, "language": "vi", "format": "json"})
    items = [{"name": ", ".join(part for part in (x.get("name"), x.get("admin1"), x.get("country")) if part),
              "latitude": x.get("latitude"), "longitude": x.get("longitude")} for x in data.get("results", [])[:8]]
    _geocode_cache[key] = (time.monotonic() + 86400, items)
    return {"items": items}


@app.put("/api/v1/weather/location")
def save_weather_location(payload: dict[str, Any], request: Request) -> dict[str, Any]:
    name = str(payload.get("name", "")).strip()
    try:
        lat, lon = float(payload.get("latitude")), float(payload.get("longitude"))
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail="Tọa độ không hợp lệ.") from exc
    if not name or len(name) > 160 or not (math.isfinite(lat) and -90 <= lat <= 90 and math.isfinite(lon) and -180 <= lon <= 180):
        raise HTTPException(status_code=422, detail="Địa điểm hoặc tọa độ không hợp lệ.")
    return care_store.save_weather_preference(name, lat, lon, request.state.account["id"])


@app.get("/api/v1/weather")
def get_weather(request: Request) -> dict[str, Any]:
    preference = care_store.get_weather_preference(request.state.account["id"])
    if not preference:
        return {"configured": False, "message": "Chọn tỉnh/thành để xem thời tiết."}
    return _get_weather_for_location(preference["location_name"], preference["latitude"], preference["longitude"])


def _get_weather_for_location(location_name: str, latitude: float, longitude: float) -> dict[str, Any]:
    preference = {"location_name": location_name, "latitude": latitude, "longitude": longitude}
    key = (round(preference["latitude"], 3), round(preference["longitude"], 3))
    cached = _weather_cache.get(key)
    if cached and cached[0] > time.monotonic():
        return {"configured": True, **cached[1], "cached": True}
    data = _weather_request("https://api.open-meteo.com/v1/forecast", {
        "latitude": preference["latitude"], "longitude": preference["longitude"],
        "current": "temperature_2m,relative_humidity_2m,apparent_temperature,is_day,precipitation,weather_code,wind_speed_10m",
        "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max",
        "forecast_days": 3, "timezone": "auto",
    })
    result = {"location": preference["location_name"], "current": data.get("current"), "daily": data.get("daily"),
              "timezone": data.get("timezone"), "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "attribution": "Dữ liệu thời tiết: Open-Meteo (CC BY 4.0)"}
    if not isinstance(result["current"], dict) or not isinstance(result["daily"], dict):
        raise HTTPException(status_code=502, detail="Nguồn thời tiết trả dữ liệu không đầy đủ.")
    _weather_cache[key] = (time.monotonic() + 900, result)
    return {"configured": True, **result, "cached": False}


@app.get("/api/v1/weather/current")
def get_weather_for_current_location(latitude: float, longitude: float, request: Request) -> dict[str, Any]:
    if not (math.isfinite(latitude) and -90 <= latitude <= 90 and math.isfinite(longitude) and -180 <= longitude <= 180):
        raise HTTPException(status_code=422, detail="Tọa độ không hợp lệ.")
    return _get_weather_for_location("Vị trí hiện tại", latitude, longitude)


@app.put("/api/v1/care/profile")
def save_care_profile(payload: dict[str, Any], request: Request) -> dict[str, Any]:
    return care_store.save_profile(payload, request.state.account["id"])


@app.get("/api/v1/care/medications")
def get_medications(request: Request, day: str | None = None) -> dict[str, Any]:
    key = _day_key(day)
    return {"day": key, "items": care_store.list_medications(key, request.state.account["id"])}


@app.post("/api/v1/care/medications", status_code=201)
def add_medication(payload: dict[str, Any], request: Request) -> dict[str, Any]:
    name = str(payload.get("name", "")).strip()
    dose = str(payload.get("dose", "")).strip()
    reminder_time = str(payload.get("reminder_time", "")).strip()
    if not name or len(name) > 160:
        raise HTTPException(status_code=422, detail="name must contain 1 to 160 characters")
    if len(dose) > 500:
        raise HTTPException(status_code=422, detail="dose must be at most 500 characters")
    if not re.fullmatch(r"(?:[01]\d|2[0-3]):[0-5]\d", reminder_time):
        raise HTTPException(status_code=422, detail="reminder_time must use HH:MM")
    return care_store.add_medication(name, dose, reminder_time, request.state.account["id"])


@app.post("/api/v1/care/medications/{medication_id}/taken")
def mark_medication_taken(medication_id: int, payload: dict[str, Any], request: Request) -> dict[str, Any]:
    result = care_store.set_medication_status(medication_id, _day_key(payload.get("day")), "taken", request.state.account["id"])
    if not result:
        raise HTTPException(status_code=404, detail="Medication schedule not found")
    return result


@app.post("/api/v1/care/medications/{medication_id}/reminder")
def record_medication_reminder(medication_id: int, payload: dict[str, Any], request: Request) -> dict[str, bool]:
    return {"recorded": care_store.record_medication_reminder(medication_id, _day_key(payload.get("day")), request.state.account["id"])}


@app.delete("/api/v1/care/medications/{medication_id}")
def remove_medication(medication_id: int, request: Request) -> dict[str, bool]:
    if not care_store.delete_medication(medication_id, request.state.account["id"]):
        raise HTTPException(status_code=404, detail="Medication schedule not found")
    return {"deleted": True}


@app.post("/api/v1/care/notes")
def save_health_note(payload: dict[str, Any], request: Request) -> dict[str, bool]:
    note = str(payload.get("note", ""))
    if len(note) > 4000:
        raise HTTPException(status_code=422, detail="note must be at most 4000 characters")
    care_store.save_health_note(note, request.state.account["id"])
    return {"saved": True}


@app.get("/api/v1/care/notes")
def get_health_notes(request: Request) -> dict[str, Any]:
    return {"items": care_store.list_notes(account_id=request.state.account["id"])}


@app.get("/api/v1/care/events")
def get_care_events(request: Request, limit: int = 100) -> dict[str, Any]:
    limit = max(1, min(limit, 200))
    return {"items": care_store.list_events(limit, request.state.account["id"])}


@app.post("/api/v1/care/status")
def report_patient_status(payload: dict[str, Any], request: Request) -> dict[str, bool]:
    status = str(payload.get("status", ""))
    if status not in {"stable", "unwell", "support"}:
        raise HTTPException(status_code=422, detail="status must be stable, unwell, or support")
    care_store.record_patient_status(status, request.state.account["id"])
    return {"saved": True}


@app.post("/api/v1/care/alerts/acceleration")
def acceleration_alert(payload: dict[str, Any], request: Request) -> dict[str, Any]:
    simulated = bool(payload.get("simulated", False))
    try:
        magnitude = float(payload.get("magnitude", settings.acceleration_threshold + 3 if simulated else 0))
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail="magnitude must be numeric") from exc
    if not math.isfinite(magnitude) or magnitude < 0 or magnitude > 200:
        raise HTTPException(status_code=422, detail="magnitude is outside the accepted range")
    if not simulated and magnitude < settings.acceleration_threshold:
        return {"alerted": False, "email_sent": False, "reason": "Dưới ngưỡng cảnh báo."}
    location = payload.get("location")
    if not isinstance(location, dict):
        location = None
    if location:
        try:
            latitude, longitude = float(location.get("latitude")), float(location.get("longitude"))
            if not (math.isfinite(latitude) and math.isfinite(longitude) and -90 <= latitude <= 90 and -180 <= longitude <= 180):
                location = None
            else:
                location = {"latitude": latitude, "longitude": longitude}
        except (TypeError, ValueError):
            location = None
    account = request.state.account
    try:
        if not care_store.record_acceleration_alert(magnitude, settings.acceleration_threshold, simulated, account["id"]):
            return {"alerted": False, "email_sent": False, "reason": "Cảnh báo vừa được ghi nhận gần đây."}
        caregiver = care_store.get_profile(account["id"])["caregiver"]
        recipient = caregiver.get("email", "").strip() or account["email"]
        guardian_name = caregiver.get("full_name", "").strip() or account["full_name"]
        send_acceleration_email(settings, recipient, guardian_name, magnitude,
                                settings.acceleration_threshold, location, simulated)
    except Exception as exc:
        logger.exception("EchoCare acceleration alert failed")
        detail = ("Chưa cấu hình SMTP hoặc thiếu email người giám hộ."
                  if isinstance(exc, RuntimeError) and str(exc) == "SMTP is not configured or the guardian email is missing"
                  else f"Không gửi được email cảnh báo ({type(exc).__name__}). Kiểm tra log máy chủ.")
        return JSONResponse(status_code=502, content={
            "alerted": False, "email_sent": False,
            "detail": detail,
        })
    return {"alerted": True, "email_sent": True, "reason": "Đã gửi email cảnh báo."}


@app.get("/api/v1/events")
async def event_stream(request: Request, after: int | None = None) -> StreamingResponse:
    has_cursor = after is not None
    after = max(0, after or 0)
    last_event_id = request.headers.get("last-event-id")
    if last_event_id:
        try:
            after = max(after, int(last_event_id))
            has_cursor = True
        except ValueError:
            logger.debug("Ignoring invalid Last-Event-ID header")
    if not has_cursor:
        after = events.latest_id()

    async def stream() -> AsyncIterator[str]:
        cursor = max(0, after)
        while not await request.is_disconnected():
            batch = events.read_after(cursor)
            if batch:
                for item in batch:
                    cursor = max(cursor, item["id"])
                    data = json.dumps(item, ensure_ascii=False)
                    yield f"id: {item['id']}\nevent: {item['type']}\ndata: {data}\n\n"
            else:
                yield ": keep-alive\n\n"
                await events.wait_after(cursor, timeout=15)

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.post("/api/v1/camera/status")
async def camera_status(payload: dict[str, Any]) -> dict[str, str]:
    global camera_generation
    camera_state = str(payload.get("status", ""))
    if camera_state not in {"running", "stopped", "error"}:
        raise HTTPException(status_code=422, detail="status must be running, stopped, or error")
    if camera_state in {"running", "stopped"}:
        camera_generation += 1
        pipeline.reset_tracking()
        state.reset_vision_session(clear_search=camera_state == "stopped")
    state.set_status(camera=camera_state)
    result = {"camera": camera_state}
    await events.publish("camera_status", result)
    return result


@app.post("/api/v1/vision/frame")
async def process_frame(request: Request) -> dict[str, Any]:
    content_type = request.headers.get("content-type", "").split(";")[0].strip()
    if content_type not in {"image/jpeg", "image/png"}:
        raise HTTPException(status_code=415, detail="Send image/jpeg or image/png")
    global frame_in_flight
    if frame_in_flight:
        raise HTTPException(status_code=429, detail="YOLO đang xử lý khung hình trước.")
    frame_in_flight = True
    generation = camera_generation
    loop = asyncio.get_running_loop()
    received_at = loop.time()
    try:
        body = await request.body()
        if not body:
            raise HTTPException(status_code=422, detail="Frame is empty")
        try:
            work = loop.run_in_executor(inference_executor, pipeline.process_bytes, body)
            try:
                result = await asyncio.shield(work)
            except asyncio.CancelledError:
                # Keep admission closed until the worker finishes even if the client leaves.
                await asyncio.gather(work, return_exceptions=True)
                raise
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        if loop.time() - received_at >= 5:
            raise HTTPException(status_code=408, detail="Khung hình đã quá cũ.")
        if generation != camera_generation:
            raise HTTPException(status_code=409, detail="Phiên camera đã thay đổi.")
        if result.get("obstacles", {}).get("alert"):
            result["obstacles"]["alert"]["event_id"] = uuid.uuid4().hex
        event_data = state.set_latest_frame(result)
        await events.publish("frame_result", event_data)
        if result.get("obstacles", {}).get("alert"):
            await events.publish("obstacle_alert", result["obstacles"]["alert"])
        return result
    finally:
        frame_in_flight = False


@app.post("/api/v1/voice/search")
async def voice_search(payload: dict[str, Any]) -> dict[str, Any]:
    target = str(payload.get("target", "")).strip()
    if not target or len(target) > 80:
        raise HTTPException(status_code=422, detail="target must contain 1 to 80 characters")
    result = state.begin_search(target)
    await events.publish("search_started", result)
    return result


async def run_media_lookup(function, *args, **kwargs):
    # Providers already bound their network or subprocess calls with timeouts.
    async with media_slots:
        return await asyncio.to_thread(function, *args, **kwargs)


@app.get("/api/v1/care/reminders")
def list_reminders(request: Request):
    return {"items": care_store.list_reminders(request.state.account["id"])}


@app.post("/api/v1/care/reminders/claim")
def claim_reminder(request: Request):
    return {"item": care_store.claim_reminder(request.state.account["id"], int(time.time()))}


@app.post("/api/v1/care/reminders/{reminder_id}/playing")
def mark_reminder_playing(reminder_id: int, request: Request, lease: int):
    return {"recorded": bool(care_store.mark_reminder_playing(
        request.state.account["id"], reminder_id, lease, int(time.time())
    ))}


def handle_reminder(account_id, command, now, confirmed):
    action = command["action"]
    response = {"intent": "reminder"}
    if action == "clarify_period":
        return {**response, "clarify_period": True, "speech_text": "Bạn muốn đặt giờ sáng, chiều hay tối?"}
    if action == "create":
        when = datetime.fromtimestamp(command["due_at"], VI_TIME).strftime("%H:%M ngày %d/%m")
        pattern = " hằng ngày" if command["daily"] else ""
        if confirmed:
            reminder_id = care_store.create_reminder(
                account_id, command["title"], command["due_at"], command["daily"]
            )
            speech = f"Đã đặt lời nhắc số {reminder_id}: {command['title']}, lúc {when}{pattern}."
        else:
            response["confirm_reminder"] = True
            speech = f"Nhắc {command['title']} lúc {when}{pattern}. Hãy nói xác nhận hoặc không."
    elif action == "list":
        items = [row for row in care_store.list_reminders(account_id) if row["status"] == "pending"]
        items.sort(key=lambda row: row["due_at"])
        speech = "Các lịch sắp tới: " + "; ".join(
            f"số {row['id']}, {row['title']}, còn {max(0, row['due_at'] - now + 59) // 60} phút"
            for row in items[:5]
        ) if items else "Không có lịch nhắc đang chờ."
    elif action in {"done", "cancel", "snooze"}:
        seconds = command.get("seconds", 0)
        if action == "snooze" and not 60 <= seconds <= 86400:
            speech = "Hãy chọn thời gian hoãn từ một đến một nghìn bốn trăm bốn mươi phút."
        else:
            title = care_store.change_reminder(account_id, action, command.get("id"), now, seconds)
            if title is None:
                speech = "Không tìm thấy lời nhắc phù hợp. Để hủy lịch đang chờ, hãy nói hủy lời nhắc số rồi đọc mã lịch."
            elif action == "snooze":
                speech = f"Đã hoãn {title} thêm {seconds // 60} phút."
            else:
                speech = f"Đã {'hủy' if action == 'cancel' else 'ghi nhận hoàn thành'}: {title}."
    else:
        speech = "Hãy nói nhắc tôi nghỉ lúc 3 giờ chiều mỗi ngày, hoặc nhắc tôi kiểm tra máy giặt sau 10 phút."
    return {**response, "speech_text": speech}


def handle_voice_emergency(account, transcript):
    account_id = account["id"]
    response = {"intent": "emergency", "email_sent": False}
    if not care_store.begin_voice_emergency(account_id):
        return {**response, "speech_text": "EchoCare vừa ghi nhận yêu cầu khẩn cấp. Kiểm tra trạng thái gửi trong nhật ký."}

    caregiver = care_store.get_profile(account_id)["caregiver"]
    recipient = caregiver.get("email", "").strip() or account["email"]
    guardian_name = caregiver.get("full_name", "").strip() or account["full_name"]
    try:
        send_voice_emergency_email(settings, recipient, guardian_name, transcript)
    except Exception as exc:
        logger.warning("Could not send EchoCare voice emergency email: %s", type(exc).__name__)
        care_store.record_voice_emergency_result(account_id, sent=False)
        return {**response, "speech_text": "Đã ghi nhận yêu cầu khẩn cấp, nhưng chưa gửi được email."}
    care_store.record_voice_emergency_result(account_id, sent=True)
    return {**response, "email_sent": True, "speech_text": "Đã gửi email khẩn cấp cho người giám hộ."}


@app.post("/api/v1/voice/command")
async def voice_command(payload: dict[str, Any], request: Request) -> dict[str, Any]:
    """Route camera search, news and music through one transcript entry point."""
    text = str(payload.get("text", "")).strip()
    if not text or len(text) > 300:
        raise HTTPException(status_code=422, detail="Lệnh cần có từ 1 đến 300 ký tự.")
    command = parse_voice_command(text)
    if command.intent == "emergency":
        await voice_cancel()
        return await asyncio.to_thread(handle_voice_emergency, request.state.account, text)
    now = int(time.time())
    reminder = parse_reminder(text, now)
    if reminder:
        await voice_cancel()
        return await asyncio.to_thread(
            handle_reminder, request.state.account["id"], reminder, now,
            payload.get("confirm_reminder") is True,
        )
    if payload.get("reminder_only") is True:
        return {"intent": "reminder", "speech_text": "Chưa hiểu lệnh đặt lịch. Hãy nói hẹn giờ 10 phút hoặc lịch nhắc hôm nay."}
    if command.intent == "find_object":
        await voice_cancel()
        result = await voice_search({"target": command.query})
        return {"intent": "find_object", "search": result, "speech_text": f"Đang tìm {result['target']}."}
    if command.intent == "stop_media":
        with _voice_lock:
            _news_cursors.pop(request.state.account["id"], None)
        result = state.cancel_search()
        await events.publish("search_cancelled", result)
        return {"intent": "stop_media", "reset": True, "speech_text": "Đã dừng."}
    if command.intent in {"read_news", "next_news", "play_music"}:
        await voice_cancel()
    if command.intent == "read_news":
        # Lấy danh sách RSS theo chuyên mục và chọn tin chưa nghe của tài khoản.
        category = command.category or "tin-moi"
        try:
            items = await run_media_lookup(_fetch_latest_news, category=category, limit=15)
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Không tải được RSS: {exc}") from exc
        with _voice_lock:
            account_id = request.state.account["id"]
            if not items:
                return {"intent": command.intent, "speech_text": "Hiện chưa có tin mới từ các báo."}
            selected, index = _select_unheard_news(account_id, items)
            if selected is None:
                return {"intent": command.intent, "speech_text": "Bạn đã nghe hết các bài trong danh sách tin mới. Hãy thử lại sau khi có tin mới."}
            _news_cursors[account_id] = {"category": category, "items": items}
            token = _queue_playback(account_id, "news", selected)
        article = asdict(selected)
        article["tts_text"] = _build_news_speech(article, category, index, is_next=False)
        return {"intent": command.intent, "article": article, "speech_text": article["tts_text"],
                "playback_token": token}
    if command.intent == "next_news":
        # Dùng danh sách RSS đã lưu cho phiên đọc. Chỉ tải RSS khi chưa có danh sách.
        account_id = request.state.account["id"]
        with _voice_lock:
            cursor = _news_cursors.get(account_id, {})
            category, items = cursor.get("category", "tin-moi"), cursor.get("items", [])
        if not items:
            try:
                items = await run_media_lookup(_fetch_latest_news, category=category, limit=15)
            except Exception as exc:
                raise HTTPException(status_code=502, detail=f"Không tải được RSS: {exc}") from exc
        with _voice_lock:
            item, index = _select_unheard_news(account_id, items)
            if item is None:
                return {"intent": command.intent, "end_of_news": True, "speech_text": "Đã hết tin trong danh sách."}
            _news_cursors[account_id] = {"category": category, "items": items}
            token = _queue_playback(account_id, "news", item)
        article = asdict(item)
        article["tts_text"] = _build_news_speech(article, category, index, is_next=True)
        return {"intent": command.intent, "article": article, "speech_text": article["tts_text"],
                "playback_token": token}
    if command.intent == "read_full_article":
        # Lệnh tùy chọn: tải nội dung bài gần nhất đã được xác nhận phát xong.
        article_url = _last_article_by_account.get(request.state.account["id"])
        if not article_url:
            return {"intent": command.intent, "speech_text": "Hãy đọc một bản tin trước, rồi yêu cầu đọc chi tiết."}
        article = await run_media_lookup(news_article, article_url)
        return {"intent": command.intent, "article": article, "speech_text": article["tts_text"] or "Không tìm thấy nội dung bài viết."}
    if command.intent == "play_music":
        if command.mode == "radio":
            stations = list_radio_stations(command.query)
            tracks = [asdict(track) for track in stations]
        else:
            try:
                tracks = [asdict(track) for track in await run_media_lookup(search_itunes_music, command.query or "nhac thu gian", limit=15)]
                if not tracks:
                    fallback = await run_media_lookup(search_ytdlp_audio, command.query or "nhac thu gian")
                    if fallback:
                        tracks.append(asdict(fallback))
            except Exception as exc:
                fallback = await run_media_lookup(search_ytdlp_audio, command.query or "nhac thu gian")
                if not fallback:
                    raise HTTPException(status_code=502, detail=f"Không tìm được nhạc: {exc}") from exc
                tracks = [asdict(fallback)]
        if not tracks:
            return {"intent": command.intent, "tracks": [], "speech_text": "Không tìm thấy nội dung phù hợp."}
        history_key = (request.state.account["id"], f"{command.mode}:{command.query.casefold()}")
        with _voice_lock:
            heard = _music_history.setdefault(history_key, deque(maxlen=20))
            available = [track for track in tracks if f"{track['title']}|{track['artist']}|{track['stream_url']}" not in heard]
            first = (available or tracks)[0]
            track_key = f"{first['title']}|{first['artist']}|{first['stream_url']}"
            token = _queue_playback(history_key[0], "music", (history_key, track_key, not available))
        return {"intent": command.intent, "mode": command.mode, "track": first, "tracks": tracks, "playback_token": token,
                "speech_text": f"Đang mở {first['title']} của {first['artist']}."}
    return {"intent": command.intent, "speech_text": "Mình chưa hiểu yêu cầu. Hãy nói tìm đồ vật, đọc báo hoặc mở nhạc."}


def _queue_playback(account_id: int, kind: str, item) -> str:
    # Cấp mã chờ xác nhận. Việc trả nội dung cho giao diện chưa ghi vào lịch sử đã nghe.
    token = uuid.uuid4().hex
    _pending_playback[account_id, kind] = (token, item)
    return token


@app.post("/api/v1/voice/playback")
def acknowledge_playback(payload: dict[str, Any], request: Request) -> dict[str, bool]:
    account_id = request.state.account["id"]
    token = payload.get("token")
    with _voice_lock:
        for kind in ("news", "music"):
            pending = _pending_playback.get((account_id, kind))
            if pending is None or pending[0] != token:
                continue
            _, item = _pending_playback.pop((account_id, kind))
            if kind == "news":
                _news_history.setdefault(account_id, deque(maxlen=60)).append(_news_item_key(item))
                _last_news_source[account_id] = item.source
                _last_article_by_account[account_id] = item.link
            else:
                history_key, track_key, restart = item
                heard = _music_history.setdefault(history_key, deque(maxlen=20))
                if restart:
                    heard.clear()
                heard.append(track_key)
            return {"recorded": True}
    return {"recorded": False}


@app.get("/api/v1/news/article")
def news_article(url: str) -> dict[str, Any]:
    parsed = urlparse(url)
    if parsed.scheme != "https" or parsed.hostname not in _VOICE_MEDIA_HOSTS:
        raise HTTPException(status_code=422, detail="URL bài báo không hợp lệ.")
    try:
        import httpx
        with httpx.Client(timeout=10.0, follow_redirects=True, max_redirects=5, trust_env=False) as client:
            response = client.get(url, headers={"User-Agent": "EchoCare-NewsReader/1.0"})
            response.raise_for_status()
            if urlparse(str(response.url)).hostname not in _VOICE_MEDIA_HOSTS:
                raise HTTPException(status_code=422, detail="Bài báo chuyển hướng tới miền không được hỗ trợ.")
            from tests.experiments.news_crawler import extract_article_content
            paragraphs, truncated = extract_article_content(response.text, max_paragraphs=8)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Không tải được bài viết: {exc}") from exc
    return {"url": url, "paragraphs": paragraphs, "truncated": truncated, "tts_text": " ".join(paragraphs)}


@app.get("/api/exp/tts")
async def tts_vietnamese_stream(text: str, voice: str = "female"):
    # Yêu cầu riêng sau API lệnh: chuyển văn bản thành các đoạn MP3 và gửi dần cho trình duyệt.
    clean = text.strip()
    if not clean:
        raise HTTPException(status_code=422, detail="Thiếu nội dung cần đọc.")
    if len(clean) > 3000:
        raise HTTPException(status_code=422, detail="Nội dung giọng đọc quá dài; hãy chia thành các đoạn ngắn.")
    voice_name = AVAILABLE_VI_VOICES.get(voice, AVAILABLE_VI_VOICES["female"])
    async def audio_chunks():
        sent_audio = False
        try:
            async for chunk in stream_vietnamese_mp3(clean, voice=voice_name):
                if chunk:
                    sent_audio = True
                    yield chunk
            if not sent_audio:
                logger.error("Vietnamese TTS returned no audio")
        except Exception as exc:
            logger.warning("Vietnamese TTS stream failed: %s", type(exc).__name__)
            raise
    return StreamingResponse(audio_chunks(), media_type="audio/mpeg",
                             headers={"Cache-Control": "no-cache", "X-Content-Type-Options": "nosniff"})


@app.post("/api/v1/voice/cancel")
async def voice_cancel(search_id: str | None = None) -> dict[str, Any]:
    result = state.cancel_search(search_id)
    if result["cancelled"] or search_id is None:
        await events.publish("search_cancelled", result)
    return result




