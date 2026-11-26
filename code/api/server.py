"""
Khung sườn Backend API (Bản Demo Local) kết nối giữa:
1. Thiết bị người khiếm thị (Điện thoại stream Camera/Cảm biến qua WebSocket).
2. Python ML Core (BlindAssistPipeline — hiện chạy ở chế độ khung sườn/mô phỏng).
3. Giao diện Web Người giám hộ (web_caregiver/) nhận cập nhật real-time qua `/ws/caregiver`.

Lưu ý bảo mật:
- Đây là bản DEMO LOCAL (đã có xác thực session SQLite cục bộ qua `auth_db.py`, chưa có JWT/OAuth/HTTPS production). Không mở port ra Internet công khai.

Chạy thử:
    uvicorn api.server:app --app-dir code --host 0.0.0.0 --port 8000 --reload
"""

import asyncio
import hashlib
import json
import math
import os
import time
import urllib.parse
import urllib.request
from collections import OrderedDict
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional, Set, Tuple

import cv2
import numpy as np

try:
    from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Request, UploadFile, File, Query, Depends, HTTPException, status
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import Response, JSONResponse
    from fastapi.staticfiles import StaticFiles
    from pydantic import BaseModel, Field
except ImportError as exc:  # pragma: no cover
    raise ImportError("Cần cài đặt `fastapi` và `uvicorn` từ code/requirements.txt để chạy server.") from exc

import base64

from main_pipeline import BlindAssistPipeline
from lifestyle_tracker.step_counter import validate_sensor_payload
from map_vision.haptic_alert import HapticProximityAlert
from api.event_logger import DemoEventLogger
from api.alert_router import AlertRouter
from api.auth_db import AuthDatabase
from api.cpp_core import TrafficController
from api.geo_search import FastSpatialMedicalSearch
from context_brain.unified_vision_engine import UnifiedVisionEngine

BASE_DIR = Path(__file__).resolve().parent.parent.parent
WEB_DIR = BASE_DIR / "web_caregiver"
LOG_DIR = BASE_DIR / "train_data" / "raw" / "lifestyle_logs"

caregiver_url = os.getenv("CAREGIVER_WEBHOOK_URL") or "http://127.0.0.1:8000/api/v1/caregiver/alerts"
pipeline = BlindAssistPipeline(
    config_path=str(BASE_DIR / "configs" / "medical_profile_sample.json"),
    map_path=str(BASE_DIR / "configs" / "indoor_map_sample.json"),
    caregiver_endpoint=caregiver_url,
)
haptic_alert_engine = HapticProximityAlert(critical_m=1.0, warning_m=1.5)
event_logger = DemoEventLogger(log_dir=LOG_DIR)
alert_router = AlertRouter(dedupe_window_sec=5.0)
geo_engine = FastSpatialMedicalSearch()
unified_ai = UnifiedVisionEngine(
    load_models=True,
    currency_recognizer=getattr(pipeline, "currency_recognizer", None),
    medicine_checker=getattr(pipeline, "medicine_checker", None),
    blister_detector=getattr(pipeline, "blister_detector", None),
)
auth_db = AuthDatabase(
    db_path=LOG_DIR / "echocaree.db",
    default_profile_path=BASE_DIR / "configs" / "medical_profile_sample.json",
)
SESSION_COOKIE_NAME = "echocaree_session"

app = FastAPI(
    title="nckh-EchoCaree API (Demo Prototype)",
    description="Backend khung sườn hỗ trợ người khiếm thị & Dashboard Người giám hộ (chỉ dùng demo local)",
    version="0.3.3-realtime-ws",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:8000",
        "http://127.0.0.1:8000",
        "http://localhost:8080",
        "http://127.0.0.1:8080",
    ],
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization"],
    allow_credentials=True,
)


@app.middleware("http")
async def no_cache_static_web(request: Request, call_next):
    response = await call_next(request)
    path = request.url.path
    if path == "/" or path.endswith((".html", ".css", ".js")):
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        response.headers["Pragma"] = "no-cache"
    return response

# Trạng thái mặc định ban đầu (chỉ dùng khi chưa có snapshot JSON lưu trên đĩa)
def default_caregiver_state() -> Dict[str, Any]:
    return {
        "is_demo_data": True,
        "latest_lifestyle": {
            "timestamp": datetime.now().isoformat(),
            "distance_km": 0.0,
            "goal_progress_pct": 0.0,
            "wakeup_delay_min": 0,
            "actual_wakeup_time": pipeline.config.get("lifestyle_baseline", {}).get("typical_wakeup_time", "06:30"),
            "medication_adherence_rate": 1.0,
            "pyod_status": "not_loaded",
            "pyod_anomaly": False,
            "severity": "NORMAL",
            "has_anomaly": False,
            "reminders": [],
            "alerts": [],
        },
        "lifestyle_history_7d": [
            {"day": "T2", "distance_km": 2.2, "anomaly": False},
            {"day": "T3", "distance_km": 2.0, "anomaly": False},
            {"day": "T4", "distance_km": 1.8, "anomaly": False},
            {"day": "T5", "distance_km": 2.4, "anomaly": False},
            {"day": "T6", "distance_km": 0.7, "anomaly": True},
            {"day": "T7", "distance_km": 2.1, "anomaly": False},
            {"day": "CN", "distance_km": 0.0, "anomaly": False},
        ],
        "latest_location": None,
        "medicine_logs": [],
        "alerts": [],
        "device_freshness": {
            "last_camera_frame_at": None,
            "last_sensor_at": None,
            "last_data_source": "demo",
        },
    }


caregiver_state: Dict[str, Any] = default_caregiver_state()

# Tự động khôi phục trạng thái đã lưu từ file JSON phiên trước (nếu có)
_saved_snapshot = event_logger.load_snapshot()
if _saved_snapshot and isinstance(_saved_snapshot.get("caregiver_state"), dict):
    caregiver_state.update(_saved_snapshot["caregiver_state"])
    pipeline.step_counter.total_steps = int(_saved_snapshot.get("total_steps", 0))

caregiver_ws_clients: Set[WebSocket] = set()
camera_ws_clients: Set[WebSocket] = set()
phone_stream_sockets: Set[WebSocket] = set()
dashboard_feed_sockets: Set[WebSocket] = set()
_phone_ai_mode: str = "auto"
_active_search_target: Optional[str] = None
_search_session_id: int = 0
_latest_phone_frame: Optional[bytes] = None
_last_phone_ai_time: float = 0.0
_phone_ai_worker_task: Optional[asyncio.Task] = None
_CAMERA_LOG_COOLDOWN: Dict[str, float] = {}
_REMINDED_MED_SLOTS: Set[str] = set()
_NEARBY_CACHE_PATH = BASE_DIR / "train_data" / "raw" / "lifestyle_logs" / "nearby_medical_cache.json"


class MedicineScanRequest(BaseModel):
    ocr_lines: List[str]
    ocr_confidence: float = 0.9


class MedicineRemindRequest(BaseModel):
    medicine_name: str


class LifestyleLogRequest(BaseModel):
    distance_km: float
    inactive_minutes: int
    actual_wakeup_time: Optional[str] = None
    is_phone_charging: bool = False
    medication_adherence_rate: float = 1.0
    steps_override: Optional[int] = None


class SOSTriggerRequest(BaseModel):
    reason: str
    lat: Optional[float] = None
    lng: Optional[float] = None


class SOSEscalateRequest(BaseModel):
    force: bool = False


class LocationUpdateRequest(BaseModel):
    """Payload cập nhật vị trí GPS gửi từ trình duyệt Dashboard hoặc thiết bị di động."""

    lat: float = Field(..., ge=-90.0, le=90.0)
    lng: float = Field(..., ge=-180.0, le=180.0)
    accuracy_m: Optional[float] = Field(default=None, ge=0.0)
    source: str = Field(default="browser_ui", max_length=60)
    timestamp: Optional[str] = None


class AlertAckRequest(BaseModel):
    actor: str = "Caregiver"


class RegisterRequest(BaseModel):
    username: str = Field(..., min_length=3, max_length=64)
    password: str = Field(..., min_length=6, max_length=128)
    full_name: str = Field(..., min_length=1, max_length=120)
    phone: str = Field(default="", max_length=32)
    email: Optional[str] = Field(default=None, max_length=120)
    relationship: str = Field(default="Người giám hộ chính", max_length=64)
    patient_name: Optional[str] = Field(default=None, max_length=120)


class LoginRequest(BaseModel):
    username: str = Field(..., min_length=1, max_length=120)
    password: str = Field(..., min_length=1, max_length=128)


class MedicationItem(BaseModel):
    name: str
    dosage: str = "Theo chỉ định"
    schedule: List[str] = Field(default_factory=list)


class MedicalProfileUpdateRequest(BaseModel):
    full_name: str = Field(..., min_length=1, max_length=120)
    age: Optional[int] = Field(default=65, ge=1, le=125)
    blood_type: str = Field(default="Chưa rõ", max_length=16)
    chronic_conditions: List[str] = Field(default_factory=list)
    allergies: List[str] = Field(default_factory=list)
    current_medications: List[MedicationItem] = Field(default_factory=list)


class EmergencyContactCreateRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)
    phone: str = Field(..., min_length=3, max_length=32)
    email: str = Field(default="", max_length=120)
    relationship: str = Field(default="", max_length=64)
    priority: int = Field(default=1, ge=1, le=10)


def _extract_session_token(request: Request) -> Optional[str]:
    token = request.cookies.get(SESSION_COOKIE_NAME)
    if token:
        return token
    auth_header = request.headers.get("Authorization", "")
    if auth_header.lower().startswith("bearer "):
        return auth_header[7:].strip()
    return None


def get_optional_user(request: Request) -> Optional[Dict[str, Any]]:
    token = _extract_session_token(request)
    return auth_db.get_user_by_session(token)


def require_current_user(request: Request) -> Dict[str, Any]:
    user = get_optional_user(request)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Phiên đăng nhập không hợp lệ hoặc đã hết hạn. Vui lòng đăng nhập lại.",
        )
    return user


def _sync_pipeline_profile_for_user(user_id: int) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Đồng bộ hồ sơ y tế & danh bạ người thân từ SQLite vào pipeline đang chạy."""
    med_profile = auth_db.get_medical_profile(user_id)
    contacts = auth_db.list_contacts(user_id)
    pipeline.config["user_profile"] = med_profile
    pipeline.config["emergency_contacts_priority"] = contacts
    if hasattr(pipeline, "medicine_checker") and isinstance(getattr(pipeline.medicine_checker, "profile_data", None), dict):
        pipeline.medicine_checker.profile_data["user_profile"] = med_profile
    if hasattr(pipeline, "sos_engine") and isinstance(getattr(pipeline.sos_engine, "profile_data", None), dict):
        pipeline.sos_engine.profile_data["user_profile"] = med_profile
        pipeline.sos_engine.profile_data["emergency_contacts_priority"] = contacts
    return med_profile, contacts


def _mark_device_freshness(source: str) -> None:
    freshness = caregiver_state.setdefault("device_freshness", {})
    now_iso = datetime.now().isoformat()
    if source == "camera":
        freshness["last_camera_frame_at"] = now_iso
    elif source == "sensor":
        freshness["last_sensor_at"] = now_iso
    elif source == "gps":
        freshness["last_location_at"] = now_iso
    freshness["last_data_source"] = source


def _get_map_status() -> Dict[str, Any]:
    return {
        "valid": bool(getattr(pipeline.localizer, "map_valid", False)),
        "errors": list(getattr(pipeline.localizer, "map_errors", [])),
        "room_bounds": getattr(pipeline.localizer, "room_bounds", None),
        "landmark_count": len(getattr(pipeline.localizer, "landmarks", {})),
    }


def build_dashboard_snapshot() -> Dict[str, Any]:
    """Tạo snapshot trạng thái hiện tại để trả REST API hoặc broadcast qua /ws/caregiver."""
    sos_state = pipeline.sos_engine.get_state()
    if sos_state and sos_state.get("status") == "VERIFYING" and sos_state.get("is_expired"):
        escalated = pipeline.escalate_if_expired(force=False)
        if escalated.get("status") == "ESCALATED":
            alert_router.route_alert(
                caregiver_state["alerts"],
                alert_type="SOS_ESCALATED",
                message=f"SMART SOS HẾT HẠN XÁC MINH — ĐÃ LEO THANG: {escalated.get('local_alarm_text')}",
                severity="CRITICAL",
                source="sos_engine",
                is_demo=bool(caregiver_state.get("is_demo_data", True)),
                notifier=None,
            )
            sos_state = pipeline.sos_engine.get_state()

    return {
        "is_demo_data": caregiver_state["is_demo_data"],
        "user_profile": pipeline.config.get("user_profile", {}),
        "emergency_contacts_priority": pipeline.config.get("emergency_contacts_priority", []),
        "step_counter": {
            "total_steps": pipeline.step_counter.total_steps,
        },
        "latest_lifestyle": caregiver_state["latest_lifestyle"],
        "lifestyle_history_7d": caregiver_state["lifestyle_history_7d"],
        "latest_location": caregiver_state["latest_location"],
        "medicine_logs": caregiver_state["medicine_logs"][-10:],
        "recent_medicine_logs": caregiver_state["medicine_logs"][-10:],
        "alerts": caregiver_state["alerts"][-10:],
        "recent_alerts": caregiver_state["alerts"][-10:],
        "sos_state": sos_state,
        "device_freshness": caregiver_state.get("device_freshness", {}),
        "map_status": _get_map_status(),
    }


async def broadcast_camera_reminder(medicine_name: str, voice_prompt: str) -> None:
    """Đẩy lệnh nhắc uống thuốc trực tiếp sang các thiết bị camera đang kết nối `/ws/camera` để phát loa."""
    if not camera_ws_clients:
        return
    dead: List[WebSocket] = []
    payload = {
        "event": "MED_REMINDER",
        "medicine_name": medicine_name,
        "voice_prompt": voice_prompt,
        "timestamp": datetime.now().strftime("%H:%M:%S"),
    }
    for ws in list(camera_ws_clients):
        try:
            await ws.send_json(payload)
        except Exception:
            dead.append(ws)
    for ws in dead:
        camera_ws_clients.discard(ws)


async def _persist_camera_insight(
    brain_state: Optional[str],
    details: Dict[str, Any],
    voice_prompt: str,
    haptic_alert: Optional[Dict[str, Any]] = None,
    source: str = "/ws/camera",
) -> None:
    """Ghi lại các phát hiện quan trọng từ camera (thuốc, tiền, vật cản nguy hiểm) vào JSONL & snapshot."""
    now_mono = time.monotonic()
    changed = False

    if brain_state == "MEDICINE_SCAN" and details.get("medicine_name"):
        last_t = _CAMERA_LOG_COOLDOWN.get("MEDICINE_SCAN", 0.0)
        if now_mono - last_t >= 4.0:
            _CAMERA_LOG_COOLDOWN["MEDICINE_SCAN"] = now_mono
            med_entry = dict(details)
            med_entry["timestamp"] = datetime.now().strftime("%H:%M:%S")
            caregiver_state["medicine_logs"].append(med_entry)
            if len(caregiver_state["medicine_logs"]) > 20:
                caregiver_state["medicine_logs"] = caregiver_state["medicine_logs"][-20:]
            caregiver_state["recent_medicine_logs"] = caregiver_state["medicine_logs"]
            caregiver_state["is_demo_data"] = False
            event_logger.log_event(
                channel=source,
                payload={"brain_state": brain_state, "medicine_name": details.get("medicine_name")},
                response={"event": "MEDICINE_SCAN", "status": details.get("status"), "voice_prompt": voice_prompt},
            )
            changed = True

    elif brain_state == "CURRENCY_SCAN" and (details.get("denomination") or details.get("total_amount")):
        last_t = _CAMERA_LOG_COOLDOWN.get("CURRENCY_SCAN", 0.0)
        if now_mono - last_t >= 4.0:
            _CAMERA_LOG_COOLDOWN["CURRENCY_SCAN"] = now_mono
            caregiver_state["is_demo_data"] = False
            caregiver_state["alerts"].append({
                "time": datetime.now().strftime("%H:%M:%S"),
                "level": "safe",
                "message": f"[Camera] {voice_prompt}",
            })
            event_logger.log_event(
                channel=source,
                payload={"brain_state": brain_state},
                response={"event": "CURRENCY_SCAN", "denomination": details.get("denomination"), "voice_prompt": voice_prompt},
            )
            changed = True

    elif brain_state == "NAV_OBSTACLES" and haptic_alert and haptic_alert.get("level") in ("CRITICAL", "WARNING"):
        lvl = str(haptic_alert.get("level"))
        last_t = _CAMERA_LOG_COOLDOWN.get(f"NAV_{lvl}", 0.0)
        if now_mono - last_t >= 5.0:
            _CAMERA_LOG_COOLDOWN[f"NAV_{lvl}"] = now_mono
            caregiver_state["is_demo_data"] = False
            caregiver_state["alerts"].append({
                "time": datetime.now().strftime("%H:%M:%S"),
                "level": "danger" if lvl == "CRITICAL" else "warn",
                "message": f"[Camera {lvl}] {voice_prompt}",
            })
            event_logger.log_event(
                channel=source,
                payload={"brain_state": brain_state, "level": lvl},
                response={"event": "NAV_OBSTACLES", "min_distance_m": details.get("min_distance_m"), "voice_prompt": voice_prompt},
            )
            changed = True

    if changed:
        if len(caregiver_state["alerts"]) > 30:
            caregiver_state["alerts"] = caregiver_state["alerts"][-30:]
        event_logger.save_snapshot(caregiver_state, pipeline.step_counter.total_steps)
        await broadcast_dashboard_update()


def _haversine_m(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lng2 - lng1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * r * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))


def _format_osm_address(tags_or_addr: Dict[str, Any]) -> str:
    housenumber = tags_or_addr.get("addr:housenumber") or tags_or_addr.get("house_number") or ""
    road = tags_or_addr.get("addr:street") or tags_or_addr.get("road") or ""
    street_part = " ".join(p for p in (housenumber, road) if p).strip()
    suburb = (
        tags_or_addr.get("addr:suburb")
        or tags_or_addr.get("suburb")
        or tags_or_addr.get("quarter")
        or tags_or_addr.get("neighbourhood")
        or ""
    )
    district = (
        tags_or_addr.get("addr:district")
        or tags_or_addr.get("city_district")
        or tags_or_addr.get("county")
        or ""
    )
    city = tags_or_addr.get("addr:city") or tags_or_addr.get("city") or tags_or_addr.get("town") or ""
    parts = [p for p in (street_part, suburb, district, city) if p]
    return ", ".join(parts)


def _reverse_geocode_address(lat: float, lng: float) -> str:
    try:
        url = f"https://nominatim.openstreetmap.org/reverse?format=jsonv2&lat={lat}&lon={lng}&zoom=18&addressdetails=1&accept-language=vi"
        req = urllib.request.Request(url, headers={"User-Agent": "nckh-EchoCaree/1.0"})
        with urllib.request.urlopen(req, timeout=4.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        addr = _format_osm_address(data.get("address") or {})
        return addr or str(data.get("display_name") or "")
    except Exception:
        return ""


def _fetch_nominatim_medical(lat: float, lng: float, radius_m: int) -> List[Dict[str, Any]]:
    # ~1 deg lat = 111.32 km
    dlat = (radius_m / 111320.0)
    dlng = radius_m / (111320.0 * max(0.2, math.cos(math.radians(lat))))
    viewbox = f"{lng - dlng},{lat + dlat},{lng + dlng},{lat - dlat}"
    type_vi = {
        "hospital": "Bệnh viện",
        "clinic": "Phòng khám",
        "pharmacy": "Nhà thuốc",
        "doctors": "Phòng khám",
    }
    seen_names = set()
    items: List[Dict[str, Any]] = []
    for kw, amenity in (("bệnh viện", "hospital"), ("phòng khám", "clinic"), ("nhà thuốc", "pharmacy")):
        try:
            q = urllib.parse.quote(kw)
            url = (
                f"https://nominatim.openstreetmap.org/search?format=jsonv2&addressdetails=1"
                f"&q={q}&viewbox={viewbox}&bounded=1&limit=10&accept-language=vi"
            )
            req = urllib.request.Request(url, headers={"User-Agent": "nckh-EchoCaree/1.0"})
            with urllib.request.urlopen(req, timeout=5.0) as resp:
                rows = json.loads(resp.read().decode("utf-8"))
            for r in rows:
                elat = float(r.get("lat"))
                elng = float(r.get("lon"))
                dist_m = _haversine_m(lat, lng, elat, elng)
                if dist_m > radius_m:
                    continue
                name = str(r.get("name") or "").strip() or str(r.get("display_name") or "").split(",")[0].strip()
                if not name or name.lower() in seen_names:
                    continue
                seen_names.add(name.lower())
                addr = _format_osm_address(r.get("address") or {}) or str(r.get("display_name") or "")
                q_dest = urllib.parse.quote(f"{name}, {addr}" if addr else f"{elat},{elng}")
                items.append({
                    "name": name,
                    "type": amenity,
                    "type_vi": type_vi.get(amenity, "Cơ sở y tế"),
                    "lat": elat,
                    "lng": elng,
                    "distance_m": round(dist_m),
                    "distance_km": round(dist_m / 1000.0, 2),
                    "address": addr,
                    "phone": "",
                    "maps_url": f"https://www.google.com/maps/dir/?api=1&destination={elat},{elng}&destination_place_id=&travelmode=driving&query={q_dest}",
                })
        except Exception:
            continue
    items.sort(key=lambda x: x["distance_m"])
    return items[:15]


def _fetch_overpass_medical(lat: float, lng: float, radius_m: int) -> List[Dict[str, Any]]:
    query = (
        f"[out:json][timeout:6];"
        f"(node[\"amenity\"~\"hospital|clinic|pharmacy|doctors\"](around:{radius_m},{lat},{lng});"
        f"way[\"amenity\"~\"hospital|clinic|pharmacy|doctors\"](around:{radius_m},{lat},{lng}););"
        f"out center 25;"
    )
    data = urllib.parse.urlencode({"data": query}).encode("utf-8")
    mirrors = [
        "https://overpass-api.de/api/interpreter",
        "https://overpass.kumi.systems/api/interpreter",
        "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
    ]
    raw = None
    for endpoint in mirrors:
        try:
            req = urllib.request.Request(endpoint, data=data, headers={"User-Agent": "nckh-EchoCaree/1.0"})
            with urllib.request.urlopen(req, timeout=5.0) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
            if raw and isinstance(raw.get("elements"), list):
                break
        except Exception:
            raw = None

    if raw is None:
        nom_items = _fetch_nominatim_medical(lat, lng, radius_m)
        if nom_items:
            return nom_items
        raise RuntimeError("All Overpass mirrors & Nominatim search failed")

    type_vi = {
        "hospital": "Bệnh viện",
        "clinic": "Phòng khám",
        "pharmacy": "Nhà thuốc",
        "doctors": "Bác sĩ / Trạm y tế",
    }
    items: List[Dict[str, Any]] = []
    seen = set()
    for el in raw.get("elements", []):
        tags = el.get("tags") or {}
        elat = el.get("lat") or (el.get("center") or {}).get("lat")
        elng = el.get("lon") or (el.get("center") or {}).get("lon")
        if elat is None or elng is None:
            continue
        dist_m = _haversine_m(lat, lng, float(elat), float(elng))
        amenity = str(tags.get("amenity", "clinic"))
        name = tags.get("name") or f"{type_vi.get(amenity, 'Cơ sở y tế')} gần đây"
        if name.lower() in seen:
            continue
        seen.add(name.lower())
        address = _format_osm_address(tags) or "Xem vị trí chính xác trên Google Maps"
        items.append({
            "name": name,
            "type": amenity,
            "type_vi": type_vi.get(amenity, "Cơ sở y tế"),
            "lat": float(elat),
            "lng": float(elng),
            "distance_m": round(dist_m),
            "distance_km": round(dist_m / 1000.0, 2),
            "address": address,
            "phone": tags.get("phone") or tags.get("contact:phone") or "",
            "maps_url": f"https://www.google.com/maps/dir/?api=1&destination={elat},{elng}",
        })
    items.sort(key=lambda x: x["distance_m"])
    return items[:15]


async def _medication_scheduler_loop() -> None:
    """Kiểm tra lịch uống thuốc theo phút; đến giờ tự động phát nhắc qua TTS & Camera WS."""
    while True:
        try:
            await asyncio.sleep(30.0)
            now = datetime.now()
            day_key = now.strftime("%Y-%m-%d")
            hhmm = now.strftime("%H:%M")
            meds = (pipeline.medical_profile or {}).get("medications") or (
                (caregiver_state.get("user_profile") or {}).get("current_medications") or []
            )
            for m in meds:
                name = str(m.get("name") or "").strip()
                if not name:
                    continue
                for slot in (m.get("schedule") or []):
                    slot_str = str(slot).strip()
                    if slot_str == hhmm:
                        uid = f"{day_key}|{hhmm}|{name}"
                        if uid not in _REMINDED_MED_SLOTS:
                            _REMINDED_MED_SLOTS.add(uid)
                            voice_msg = f"Đến giờ uống thuốc {name} lúc {hhmm} rồi."
                            pipeline.tts.speak(voice_msg)
                            caregiver_state["alerts"].append({
                                "time": now.strftime("%H:%M:%S"),
                                "level": "warn",
                                "message": f"[Lịch tự động] {voice_msg}",
                            })
                            event_logger.log_event(
                                channel="/scheduler/medicine",
                                payload={"medicine_name": name, "schedule": hhmm},
                                response={"event": "MED_REMINDER", "voice_prompt": voice_msg},
                            )
                            event_logger.save_snapshot(caregiver_state, pipeline.step_counter.total_steps)
                            await broadcast_dashboard_update()
                            await broadcast_camera_reminder(name, voice_msg)
        except asyncio.CancelledError:
            break
        except Exception:
            pass


@app.on_event("startup")
async def _start_background_schedulers() -> None:
    global _phone_ai_worker_task
    asyncio.create_task(_medication_scheduler_loop())
    if _phone_ai_worker_task is None:
        _phone_ai_worker_task = asyncio.create_task(_phone_ai_worker_loop())


async def broadcast_dashboard_update() -> None:
    """Đẩy dữ liệu mới nhất sang toàn bộ trình duyệt Người giám hộ đang mở `/ws/caregiver`."""
    if not caregiver_ws_clients:
        return
    snapshot = build_dashboard_snapshot()
    dead_clients: List[WebSocket] = []
    for ws in list(caregiver_ws_clients):
        try:
            await ws.send_json({"event": "DASHBOARD_UPDATE", "data": snapshot})
        except Exception:
            dead_clients.append(ws)
    for ws in dead_clients:
        caregiver_ws_clients.discard(ws)


def process_sensor_message(raw_payload: Any) -> Dict[str, Any]:
    """
    Xử lý 1 mẫu JSON cảm biến nhận từ /ws/sensors (được tách khỏi vòng lặp WebSocket).
    Trả về một trong 3 sự kiện chuẩn: `INVALID_PAYLOAD`, `STEP_UPDATE`, `SOS_VERIFY`.
    """
    clean, err = validate_sensor_payload(raw_payload)
    if err or clean is None:
        return {"event": "INVALID_PAYLOAD", "error": err or "Payload không hợp lệ.", "data": None}

    caregiver_state["is_demo_data"] = False
    if clean["gps"] is not None:
        gps_payload = dict(clean["gps"])
        gps_payload.setdefault("source", "phone_sensor")
        gps_payload.setdefault("updated_at", datetime.now().isoformat())
        caregiver_state["latest_location"] = gps_payload
        _mark_device_freshness("gps")

    step_state = pipeline.step_counter.process_sample(
        ax=clean["ax"],
        ay=clean["ay"],
        az=clean["az"],
        timestamp_sec=clean["timestamp"],
        unit=clean["unit"],
    )

    caregiver_state["latest_lifestyle"]["distance_km"] = step_state["distance_km"]
    caregiver_state["latest_lifestyle"]["timestamp"] = datetime.now().isoformat()
    caregiver_state["lifestyle_history_7d"][-1]["distance_km"] = step_state["distance_km"]

    if step_state["fall_suspected"]:
        sos_state = pipeline.handle_fall_or_sos(
            trigger_reason="Cảm biến điện thoại phát hiện va đập nghi té ngã",
            gps=caregiver_state["latest_location"],
            force_escalate=False,
        )
        # Định tuyến cảnh báo té ngã qua AlertRouter để chuẩn hóa severity/dedupe/ack
        alert_router.route_alert(
            caregiver_state["alerts"],
            alert_type="FALL_SUSPECTED",
            message="Nghi té ngã từ cảm biến điện thoại — đang đếm ngược xác minh SOS.",
            severity="CRITICAL",
            source="phone_sensor",
            is_demo=bool(caregiver_state.get("is_demo_data", True)),
            notifier=None,
            extra={"gps": caregiver_state.get("latest_location")},
        )
        return {"event": "SOS_VERIFY", "data": sos_state}

    return {"event": "STEP_UPDATE", "data": step_state}


@app.get("/health")
def health_check() -> Dict[str, Any]:
    return {
        "status": "ok",
        "mode": "demo_prototype",
        "is_demo_data": caregiver_state["is_demo_data"],
        "hardware": getattr(pipeline, "hardware", {}),
    }


_TTS_CACHE: Dict[str, bytes] = {}


@app.get("/api/v1/tts")
async def synthesize_vietnamese_tts(text: str = Query(..., min_length=1, max_length=300)) -> Response:
    """Tổng hợp giọng nói tiếng Việt tự nhiên qua edge-tts (vi-VN-HoaiMyNeural) kèm cache bộ nhớ."""
    clean = " ".join(text.strip().split())
    if clean in _TTS_CACHE:
        return Response(content=_TTS_CACHE[clean], media_type="audio/mpeg")
    try:
        import edge_tts

        communicate = edge_tts.Communicate(clean, "vi-VN-HoaiMyNeural", rate="+8%")
        chunks: List[bytes] = []
        async for chunk in communicate.stream():
            if chunk.get("type") == "audio" and chunk.get("data"):
                chunks.append(chunk["data"])
        audio_bytes = b"".join(chunks)
        if audio_bytes:
            if len(_TTS_CACHE) > 120:
                _TTS_CACHE.pop(next(iter(_TTS_CACHE)))
            _TTS_CACHE[clean] = audio_bytes
            return Response(content=audio_bytes, media_type="audio/mpeg")
    except Exception:
        pass
    return Response(status_code=204)


@app.get("/api/v1/map/status")
def get_map_status() -> Dict[str, Any]:
    """Kiểm tra trạng thái hợp lệ của bản đồ nhà JSON đang nạp."""
    return _get_map_status()


@app.post("/api/v1/alerts/{event_id}/ack")
async def acknowledge_alert(event_id: str, req: Optional[AlertAckRequest] = None) -> Dict[str, Any]:
    """Ghi nhận người giám hộ đã xác nhận xem/xử lý cảnh báo."""
    actor = req.actor if req is not None else "Caregiver"
    updated = alert_router.acknowledge_alert(caregiver_state["alerts"], event_id=event_id, actor=actor)
    if updated is None:
        return {"status": "not_found", "event_id": event_id}
    await broadcast_dashboard_update()
    event_logger.save_snapshot(caregiver_state, pipeline.step_counter.total_steps)
    return {"status": "acknowledged", "alert": updated}


@app.get("/api/v1/logs/recent")
def get_recent_ws_logs(limit: int = 50) -> Dict[str, Any]:
    """Xem/xuất N dòng log WebSocket & sự kiện gần nhất trong ngày để phục vụ demo."""
    logs = event_logger.read_recent_logs(limit=limit)
    return {"count": len(logs), "logs": logs}


@app.post("/api/v1/demo/reset")
async def reset_demo_state() -> Dict[str, Any]:
    """Đưa trạng thái về mặc định sạch và xóa snapshot cũ để test lại từ đầu."""
    global caregiver_state
    caregiver_state = default_caregiver_state()
    pipeline.step_counter.total_steps = 0
    pipeline.sos_engine.cancel_sos()
    if event_logger.snapshot_path.exists():
        event_logger.snapshot_path.unlink()
    await broadcast_dashboard_update()
    return {"status": "reset_ok"}


@app.post("/api/v1/medicine/scan")
async def scan_medicine(req: MedicineScanRequest) -> Dict[str, Any]:
    result = pipeline.handle_medicine_scan(raw_lines=req.ocr_lines, ocr_confidence=req.ocr_confidence)
    caregiver_state["medicine_logs"].append(result)
    is_demo = bool(caregiver_state.get("is_demo_data", True))
    if result.get("status") in ("DANGER_ALLERGY", "EXPIRED"):
        alert_router.route_alert(
            caregiver_state["alerts"],
            alert_type="MEDICINE_SAFETY",
            message=result.get("voice_prompt", "Cảnh báo an toàn thuốc!"),
            severity="CRITICAL",
            source="medicine_ocr",
            is_demo=is_demo,
            notifier=pipeline.notifier,
        )
    elif result.get("status") == "NEEDS_VERIFICATION":
        alert_router.route_alert(
            caregiver_state["alerts"],
            alert_type="MEDICINE_VERIFY",
            message=result.get("voice_prompt", "Cần xác minh thông tin thuốc."),
            severity="WARNING",
            source="medicine_ocr",
            is_demo=is_demo,
        )
    await broadcast_dashboard_update()
    event_logger.save_snapshot(caregiver_state, pipeline.step_counter.total_steps)
    return result


@app.post("/api/v1/medicine/remind")
async def remind_medicine(req: MedicineRemindRequest) -> Dict[str, Any]:
    voice_msg = f"Đến giờ uống thuốc {req.medicine_name} rồi."
    msg = f"[Nhắc uống thuốc] Đã phát lệnh nhắc ({req.medicine_name}) ra loa/camera."
    pipeline.tts.speak(voice_msg)
    caregiver_state["alerts"].append(
        {"time": datetime.now().strftime("%H:%M:%S"), "level": "safe", "message": msg}
    )
    event_logger.log_event(
        channel="/api/v1/medicine/remind",
        payload={"medicine_name": req.medicine_name},
        response={"status": "sent", "voice_prompt": voice_msg},
    )
    event_logger.save_snapshot(caregiver_state, pipeline.step_counter.total_steps)
    await broadcast_dashboard_update()
    await broadcast_camera_reminder(req.medicine_name, voice_msg)
    return {"status": "sent", "message": msg, "voice_prompt": voice_msg}


@app.get("/api/v1/fast_medical_nearby")
@app.get("/api/v1/medical/nearby")
async def get_nearby_medical_facilities(
    lat: Optional[float] = Query(None),
    lng: Optional[float] = Query(None),
    radius_km: float = Query(3.0, ge=1.0, le=10.0),
) -> Dict[str, Any]:
    """Dò cơ sở y tế (bệnh viện, phòng khám, nhà thuốc) siêu tốc qua L1 RAM + L2 SQLite (< 2ms)."""
    loc = caregiver_state.get("latest_location") or {}
    use_lat = float(lat) if lat is not None else loc.get("lat")
    use_lng = float(lng) if lng is not None else loc.get("lng")

    if use_lat is None or use_lng is None:
        return {
            "status": "no_location",
            "radius_km": radius_km,
            "source": "none",
            "facilities": [],
            "message": "Chưa có tọa độ GPS hiện tại để dò cơ sở y tế.",
        }

    fast_res = await asyncio.to_thread(geo_engine.search_nearby_fast, float(use_lat), float(use_lng), float(radius_km))
    if fast_res.get("facilities"):
        return fast_res

    radius_m = int(max(1000.0, min(10000.0, float(radius_km) * 1000.0)))
    center_address = await asyncio.to_thread(_reverse_geocode_address, float(use_lat), float(use_lng))
    try:
        facilities = await asyncio.to_thread(_fetch_overpass_medical, float(use_lat), float(use_lng), radius_m)
        if facilities:
            return {
                "status": "ok",
                "center": {"lat": float(use_lat), "lng": float(use_lng)},
                "center_address": center_address,
                "radius_km": round(radius_m / 1000.0, 1),
                "source": "openstreetmap",
                "facilities": facilities,
            }
    except Exception:
        pass

    return fast_res


_VISION_CACHE_MAX = 64
_VISION_MED_CACHE: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
_VISION_CUR_CACHE: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()


def _lru_cache_get(cache: OrderedDict, key: Optional[str]) -> Optional[Dict[str, Any]]:
    if not key or key not in cache:
        return None
    cache.move_to_end(key)
    return dict(cache[key])


def _lru_cache_set(cache: OrderedDict, key: Optional[str], value: Dict[str, Any]) -> None:
    if not key:
        return
    cache[key] = dict(value)
    cache.move_to_end(key)
    while len(cache) > _VISION_CACHE_MAX:
        cache.popitem(last=False)


async def _extract_frame_from_request(
    request: Request,
    file: Optional[UploadFile] = None,
) -> Optional[np.ndarray]:
    frame, _ = await _extract_frame_and_bytes_from_request(request, file)
    return frame


async def _extract_frame_and_bytes_from_request(
    request: Request,
    file: Optional[UploadFile] = None,
) -> Tuple[Optional[np.ndarray], Optional[bytes]]:
    """Trích xuất mảng numpy BGR và raw bytes từ file multipart hoặc payload JSON {image_base64}."""
    raw_bytes: Optional[bytes] = None
    if file is not None:
        try:
            raw_bytes = await file.read()
        except Exception:
            pass
    if not raw_bytes:
        try:
            body = await request.json()
            if isinstance(body, dict):
                b64_str = body.get("image_base64") or body.get("image") or ""
                if b64_str:
                    if "," in b64_str:
                        b64_str = b64_str.split(",", 1)[1]
                    raw_bytes = base64.b64decode(b64_str)
        except Exception:
            pass
    if not raw_bytes:
        return None, None
    try:
        arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is not None and img.size > 0:
            return img, raw_bytes
    except Exception:
        pass
    return None, raw_bytes


@app.post("/api/v1/vision/medicine")
@app.post("/api/v1/medicine/scan-image")
async def vision_medicine(
    request: Request,
    file: Optional[UploadFile] = File(None),
) -> Dict[str, Any]:
    frame, raw_bytes = await _extract_frame_and_bytes_from_request(request, file)
    if frame is None or float(np.std(frame)) < 1.0:
        return {
            "status": "NEEDS_VERIFICATION",
            "medicine_name": "Không nhận diện được hình ảnh",
            "voice_prompt": "Hình ảnh không hợp lệ hoặc bị trống.",
            "source": "invalid_image",
            "prescribed": False,
            "details": {},
        }

    _mark_device_freshness("camera")
    b_hash = hashlib.md5(raw_bytes).hexdigest() if raw_bytes else None
    cached_res = _lru_cache_get(_VISION_MED_CACHE, b_hash)
    if cached_res is not None:
        result = cached_res
    else:
        result = await asyncio.to_thread(pipeline.medicine_checker.evaluate_medicine, image=frame)
        _lru_cache_set(_VISION_MED_CACHE, b_hash, result)

    caregiver_state["medicine_logs"].append(result)
    is_demo = bool(caregiver_state.get("is_demo_data", True))
    if result.get("status") in ("DANGER_ALLERGY", "EXPIRED"):
        alert_router.route_alert(
            caregiver_state["alerts"],
            alert_type="MEDICINE_SAFETY",
            message=result.get("voice_prompt", "Cảnh báo an toàn thuốc!"),
            severity="CRITICAL",
            source="camera_medicine",
            is_demo=is_demo,
            notifier=pipeline.notifier,
        )
    elif result.get("status") == "NEEDS_VERIFICATION":
        alert_router.route_alert(
            caregiver_state["alerts"],
            alert_type="MEDICINE_VERIFY",
            message=result.get("voice_prompt", "Cần xác minh thông tin thuốc."),
            severity="WARNING",
            source="camera_medicine",
            is_demo=is_demo,
        )
    await broadcast_dashboard_update()
    event_logger.save_snapshot(caregiver_state, pipeline.step_counter.total_steps)
    return result


@app.post("/api/v1/vision/obstacles")
async def vision_obstacles(
    request: Request,
    file: Optional[UploadFile] = File(None),
) -> Dict[str, Any]:
    frame = await _extract_frame_from_request(request, file)
    if frame is None or float(np.std(frame)) < 1.0:
        return {
            "status": "ok",
            "objects": [],
            "min_distance_m": 2.5,
            "voice_prompt": "Lối đi an toàn (hình ảnh trống).",
            "haptic_alert": {"level": "SAFE", "should_alert": False, "voice_prompt": "Lối đi an toàn."},
        }
    _mark_device_freshness("camera")
    t_start = time.perf_counter()
    frame_h, frame_w = frame.shape[:2]

    t_vis_start = time.perf_counter()
    try:
        objects = pipeline.drift_detector.detect_objects(frame)
    except Exception:
        objects = []
    vision_ms = round((time.perf_counter() - t_vis_start) * 1000.0, 2)

    t_dep_start = time.perf_counter()
    try:
        dmap = pipeline.depth_estimator.predict_depth_map(frame)
    except Exception:
        dmap = None

    from context_brain.coordinator import _to_vi_label, _filter_face_only_objects

    objects = _filter_face_only_objects(objects)
    overlay_boxes: List[Dict[str, Any]] = []
    for obj in objects:
        if dmap is not None:
            try:
                obj["distance_m"] = pipeline.depth_estimator.estimate_object_distance_m(
                    dmap, obj["bbox"], use_pinhole_hybrid=True, label=obj.get("label")
                )
            except Exception:
                pass
        if "distance_m" not in obj or obj["distance_m"] is None or obj["distance_m"] <= 0:
            obj["distance_m"] = 2.0

        label_vi = _to_vi_label(obj.get("label"))
        obj["label_vi"] = label_vi
        dist = float(obj.get("distance_m", 2.0))
        col = "#ef4444" if dist < 1.0 else ("#f59e0b" if dist < 2.0 else "#10b981")
        raw_bbox = obj.get("bbox", [0, 0, 0, 0])
        if len(raw_bbox) == 4:
            b0, b1, b2, b3 = [float(v) for v in raw_bbox]
            if max(b0, b1, b2, b3) > 1.0:
                nx = max(0.0, min(1.0, b0 / max(1, frame_w)))
                ny = max(0.0, min(1.0, b1 / max(1, frame_h)))
                nw = max(0.02, min(1.0 - nx, (b2 - b0) / max(1, frame_w)))
                nh = max(0.02, min(1.0 - ny, (b3 - b1) / max(1, frame_h)))
            else:
                nx, ny, nw, nh = b1, b0, max(0.02, b3 - b1), max(0.02, b2 - b0)
            overlay_boxes.append({
                "x": round(nx, 4),
                "y": round(ny, 4),
                "w": round(nw, 4),
                "h": round(nh, 4),
                "label": f"{label_vi} ({obj.get('direction', 'Giữa')}): {dist:.1f}m",
                "color": col,
                "distance_m": dist,
            })

    depth_ms = round((time.perf_counter() - t_dep_start) * 1000.0, 2)

    min_dist = None
    if dmap is not None:
        try:
            min_dist = pipeline.depth_estimator.estimate_min_distance_m(dmap)
        except Exception:
            pass
    if min_dist is None or not (isinstance(min_dist, (int, float)) and min_dist > 0):
        min_dist = min([o["distance_m"] for o in objects]) if objects else 2.5

    haptic = haptic_alert_engine.evaluate_obstacles(objects)
    voice_prompt = haptic.get("voice_prompt") or "Lối đi an toàn."
    total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
    return {
        "status": "ok",
        "brain_state": "NAV_OBSTACLES",
        "objects": objects,
        "min_distance_m": round(float(min_dist), 3),
        "voice_prompt": voice_prompt,
        "haptic_alert": haptic,
        "overlay": {"boxes": overlay_boxes, "primary_alert": voice_prompt},
        "telemetry": {
            "fps": round(1000.0 / max(1.0, total_ms), 1),
            "latency_ms": total_ms,
            "breakdown": {"gatekeeper_ms": 0.0, "vision_ms": vision_ms, "depth_ms": depth_ms, "ocr_ms": 0.0, "total_ms": total_ms},
        },
    }


@app.post("/api/v1/vision/currency")
async def vision_currency(
    request: Request,
    file: Optional[UploadFile] = File(None),
) -> Dict[str, Any]:
    frame, raw_bytes = await _extract_frame_and_bytes_from_request(request, file)
    if frame is None or float(np.std(frame)) < 1.0:
        return {
            "denomination_vnd": None,
            "confidence": 0.0,
            "ocr_digits": None,
            "agreement": False,
            "voice_prompt": "Không nhận diện được tờ tiền. Vui lòng giữ camera ổn định và đủ sáng.",
        }

    _mark_device_freshness("camera")
    b_hash = hashlib.md5(raw_bytes).hexdigest() if raw_bytes else None
    cached_cur = _lru_cache_get(_VISION_CUR_CACHE, b_hash)
    if cached_cur is not None:
        return cached_cur

    rec = getattr(pipeline, "currency_recognizer", None)
    if rec is None:
        from vnd_currency.currency_recognizer import VNDCurrencyRecognizer
        rec = VNDCurrencyRecognizer(enable_ocr=True)
    res = await asyncio.to_thread(rec.predict, frame)
    _lru_cache_set(_VISION_CUR_CACHE, b_hash, res)
    return res


@app.post("/api/v1/brain/process_frame")
async def brain_process_frame(
    request: Request,
    file: Optional[UploadFile] = File(None),
    mode: Optional[str] = Query(None),
) -> Dict[str, Any]:
    """
    Endpoint Bộ não điều phối theo ngữ cảnh (Context-Aware Brain).
    Tự động phân tầng: Gatekeeper -> Branching chuyên biệt -> Trả kết quả + Telemetry.
    Hỗ trợ nhận diện chủ động liên tục (Active continuous perception).
    """
    frame, _ = await _extract_frame_and_bytes_from_request(request, file)
    if frame is None or float(np.std(frame)) < 1.0:
        return {
            "status": "EMPTY",
            "brain_state": "IDLE",
            "target_detected": None,
            "voice_prompt": "Khung hình không hợp lệ hoặc thiếu sáng.",
            "telemetry": {
                "fps": 0.0,
                "latency_ms": 0.1,
                "breakdown": {"gatekeeper_ms": 0.0, "vision_ms": 0.0, "depth_ms": 0.0, "ocr_ms": 0.0, "total_ms": 0.1},
                "cpu_contention_guarded": True,
            },
            "overlay": {"boxes": [], "primary_alert": "EMPTY_FRAME"},
            "details": {},
        }

    _mark_device_freshness("camera")
    f_mode = None if (mode in (None, "", "auto", "all")) else mode
    result = await asyncio.to_thread(pipeline.process_continuous_frame, frame, forced_mode=f_mode)

    await _persist_camera_insight(
        brain_state=result.get("brain_state"),
        details=result.get("details", {}),
        voice_prompt=result.get("voice_prompt", ""),
        haptic_alert=None,
        source="/api/v1/brain/process_frame",
    )

    return result


@app.post("/api/v1/lifestyle/log")
async def log_lifestyle(req: LifestyleLogRequest) -> Dict[str, Any]:
    if req.steps_override is not None:
        pipeline.step_counter.total_steps = req.steps_override
    result = pipeline.check_lifestyle_status(
        distance_km=req.distance_km,
        inactive_minutes=req.inactive_minutes,
        actual_wakeup_time=req.actual_wakeup_time,
        is_phone_charging=req.is_phone_charging,
        medication_adherence_rate=req.medication_adherence_rate,
    )
    if req.actual_wakeup_time:
        result["actual_wakeup_time"] = req.actual_wakeup_time
    caregiver_state["latest_lifestyle"] = result
    caregiver_state["lifestyle_history_7d"][-1]["distance_km"] = req.distance_km
    caregiver_state["lifestyle_history_7d"][-1]["anomaly"] = result["has_anomaly"]
    for alert_msg in result["alerts"]:
        level = "warn" if result["has_anomaly"] else "safe"
        caregiver_state["alerts"].append(
            {"time": datetime.now().strftime("%H:%M:%S"), "level": level, "message": alert_msg}
        )
    await broadcast_dashboard_update()
    event_logger.save_snapshot(caregiver_state, pipeline.step_counter.total_steps)
    return result


@app.post("/api/v1/location")
async def update_location(req: LocationUpdateRequest) -> Dict[str, Any]:
    """Cập nhật tọa độ GPS mới nhất (kèm sai số, nguồn, thời điểm) và đẩy real-time lên Dashboard."""
    loc_data: Dict[str, Any] = {
        "lat": round(float(req.lat), 6),
        "lng": round(float(req.lng), 6),
        "accuracy_m": round(float(req.accuracy_m), 1) if req.accuracy_m is not None else None,
        "source": req.source,
        "updated_at": req.timestamp or datetime.now().isoformat(),
    }
    caregiver_state["is_demo_data"] = False
    caregiver_state["latest_location"] = loc_data
    _mark_device_freshness("gps")
    await broadcast_dashboard_update()
    event_logger.save_snapshot(caregiver_state, pipeline.step_counter.total_steps)
    return {"status": "ok", "latest_location": loc_data}


@app.post("/api/v1/sos/trigger")
async def trigger_sos(req: SOSTriggerRequest) -> Dict[str, Any]:
    gps = {"lat": req.lat, "lng": req.lng} if (req.lat is not None and req.lng is not None) else None
    if gps:
        caregiver_state["latest_location"] = gps
    try:
        pipeline.brain.set_emergency_mode(True)
    except Exception:
        pass
    res = pipeline.handle_fall_or_sos(trigger_reason=req.reason, gps=gps, force_escalate=False)
    await broadcast_dashboard_update()
    return res


@app.post("/api/v1/sos/escalate")
async def escalate_sos(req: Optional[SOSEscalateRequest] = None) -> Dict[str, Any]:
    force = req.force if req is not None else False
    result = pipeline.escalate_if_expired(force=force)
    if result.get("status") == "ESCALATED":
        alert_router.route_alert(
            caregiver_state["alerts"],
            alert_type="SOS_ESCALATED",
            message=f"SMART SOS ĐÃ LEO THANG: {result.get('local_alarm_text')}",
            severity="CRITICAL",
            source="sos_engine",
            is_demo=bool(caregiver_state.get("is_demo_data", True)),
            notifier=None,
        )
    await broadcast_dashboard_update()
    event_logger.save_snapshot(caregiver_state, pipeline.step_counter.total_steps)
    return result


@app.post("/api/v1/sos/cancel")
async def cancel_sos() -> Dict[str, Any]:
    try:
        pipeline.brain.set_emergency_mode(False)
    except Exception:
        pass
    res = pipeline.sos_engine.cancel_sos()
    alert_router.route_alert(
        caregiver_state["alerts"],
        alert_type="SOS_CANCELLED",
        message=res["message"],
        severity="INFO",
        source="sos_engine",
        is_demo=bool(caregiver_state.get("is_demo_data", True)),
    )
    await broadcast_dashboard_update()
    return res


@app.get("/api/v1/caregiver/dashboard")
def get_caregiver_dashboard(request: Request) -> Dict[str, Any]:
    """Endpoint cung cấp chỉ số tổng hợp đồng bộ trạng thái thật từ backend cho UI Người giám hộ."""
    user = get_optional_user(request)
    if user:
        _sync_pipeline_profile_for_user(user["id"])
    snap = build_dashboard_snapshot()
    if user:
        snap["current_user"] = user
    return snap


@app.post("/api/v1/auth/register")
async def register_account(req: RegisterRequest) -> JSONResponse:
    try:
        user = auth_db.register_user(
            username=req.username,
            password=req.password,
            full_name=req.full_name,
            phone=req.phone,
            email=req.email,
            relationship=req.relationship,
            patient_name=req.patient_name,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    raw_token = auth_db.create_session(user["id"])
    med_profile, contacts = _sync_pipeline_profile_for_user(user["id"])
    await broadcast_dashboard_update()

    resp = JSONResponse(
        content={
            "status": "registered",
            "user": user,
            "medical_profile": med_profile,
            "contacts": contacts,
        }
    )
    resp.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=raw_token,
        httponly=True,
        samesite="lax",
        max_age=7 * 24 * 3600,
        path="/",
    )
    return resp


@app.post("/api/v1/auth/login")
async def login_account(req: LoginRequest) -> JSONResponse:
    user = auth_db.authenticate_user(req.username, req.password)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Sai tên đăng nhập/email hoặc mật khẩu.",
        )

    raw_token = auth_db.create_session(user["id"])
    med_profile, contacts = _sync_pipeline_profile_for_user(user["id"])
    await broadcast_dashboard_update()

    resp = JSONResponse(
        content={
            "status": "ok",
            "user": user,
            "medical_profile": med_profile,
            "contacts": contacts,
        }
    )
    resp.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=raw_token,
        httponly=True,
        samesite="lax",
        max_age=7 * 24 * 3600,
        path="/",
    )
    return resp


@app.post("/api/v1/auth/logout")
def logout_account(request: Request) -> JSONResponse:
    token = _extract_session_token(request)
    auth_db.revoke_session(token)
    resp = JSONResponse(content={"status": "logged_out"})
    resp.delete_cookie(key=SESSION_COOKIE_NAME, path="/")
    return resp


@app.get("/api/v1/auth/me")
def get_current_account(user: Dict[str, Any] = Depends(require_current_user)) -> Dict[str, Any]:
    med_profile, contacts = _sync_pipeline_profile_for_user(user["id"])
    return {
        "user": user,
        "medical_profile": med_profile,
        "contacts": contacts,
    }


@app.get("/api/v1/profile/medical")
def get_my_medical_profile(user: Dict[str, Any] = Depends(require_current_user)) -> Dict[str, Any]:
    med_profile, contacts = _sync_pipeline_profile_for_user(user["id"])
    return {"medical_profile": med_profile, "contacts": contacts}


@app.post("/api/v1/profile/medical")
async def update_my_medical_profile(
    req: MedicalProfileUpdateRequest,
    user: Dict[str, Any] = Depends(require_current_user),
) -> Dict[str, Any]:
    auth_db.update_medical_profile(
        user["id"],
        full_name=req.full_name,
        age=req.age,
        blood_type=req.blood_type,
        chronic_conditions=req.chronic_conditions,
        allergies=req.allergies,
        current_medications=[m.model_dump() for m in req.current_medications],
    )
    med_profile, contacts = _sync_pipeline_profile_for_user(user["id"])
    await broadcast_dashboard_update()
    return {"status": "updated", "medical_profile": med_profile, "contacts": contacts}


@app.post("/api/v1/profile/contacts")
async def add_my_emergency_contact(
    req: EmergencyContactCreateRequest,
    user: Dict[str, Any] = Depends(require_current_user),
) -> Dict[str, Any]:
    try:
        contact = auth_db.add_contact(
            user["id"],
            name=req.name,
            phone=req.phone,
            email=req.email,
            relationship=req.relationship,
            priority=req.priority,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    _, contacts = _sync_pipeline_profile_for_user(user["id"])
    await broadcast_dashboard_update()
    return {"status": "created", "contact": contact, "contacts": contacts}


@app.delete("/api/v1/profile/contacts/{contact_id}")
async def delete_my_emergency_contact(
    contact_id: int,
    user: Dict[str, Any] = Depends(require_current_user),
) -> Dict[str, Any]:
    deleted = auth_db.delete_contact(user["id"], contact_id)
    if not deleted:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Không tìm thấy liên hệ này.")
    _, contacts = _sync_pipeline_profile_for_user(user["id"])
    await broadcast_dashboard_update()
    return {"status": "deleted", "contacts": contacts}


@app.websocket("/ws/caregiver")
async def websocket_caregiver_dashboard(websocket: WebSocket):
    """WebSocket đẩy dữ liệu real-time về giao diện Web Người giám hộ."""
    await websocket.accept()
    caregiver_ws_clients.add(websocket)
    try:
        await websocket.send_json({"event": "DASHBOARD_UPDATE", "data": build_dashboard_snapshot()})
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        caregiver_ws_clients.discard(websocket)


@app.websocket("/ws/sensors")
async def websocket_phone_sensors(websocket: WebSocket):
    """
    Nhận luồng cảm biến gia tốc (ax, ay, az, đơn vị m/s²) + GPS từ điện thoại qua Wi-Fi.
    Tự động đẩy cập nhật real-time sang `/ws/caregiver`.
    """
    await websocket.accept()
    try:
        while True:
            raw_text = await websocket.receive_text()
            try:
                raw_payload = json.loads(raw_text)
            except json.JSONDecodeError:
                await websocket.send_json(
                    {
                        "event": "INVALID_PAYLOAD",
                        "error": "Thông điệp không phải JSON hợp lệ.",
                        "data": None,
                    }
                )
                continue

            response = process_sensor_message(raw_payload)
            event_logger.log_event(channel="/ws/sensors", payload=raw_payload, response=response)
            if response["event"] in ("STEP_UPDATE", "SOS_VERIFY"):
                event_logger.save_snapshot(caregiver_state, pipeline.step_counter.total_steps)
                await broadcast_dashboard_update()
            await websocket.send_json(response)
    except WebSocketDisconnect:
        pass


@app.websocket("/ws/camera")
async def websocket_phone_camera(websocket: WebSocket):
    """
    Nhận frame ảnh camera từ điện thoại qua WebSocket, phân tích đối tượng (MediaPipe),
    ước lượng độ sâu (Depth-Anything-V2), kiểm tra sai lệch bản đồ & cảnh báo rung Haptic.
    Tích hợp Bộ điều tiết giao thông C++ (Latest-Frame-Only) chống nghẽn & Context Brain.
    """
    await websocket.accept()
    camera_ws_clients.add(websocket)
    tc = TrafficController(cam_capacity=2, interactive_capacity=8)
    new_frame_ev = asyncio.Event()
    closed_ev = asyncio.Event()
    frame_seq = 0

    async def _receiver_loop() -> None:
        nonlocal frame_seq
        try:
            while not closed_ev.is_set():
                msg = await websocket.receive()
                _frame_bytes = None
                forced_mode = None

                if "bytes" in msg and msg["bytes"]:
                    _frame_bytes = msg["bytes"]
                elif "text" in msg and msg["text"]:
                    try:
                        payload = json.loads(msg["text"])
                        if "frame_base64" in payload:
                            b64 = payload["frame_base64"]
                            if "," in b64:
                                b64 = b64.split(",", 1)[1]
                            _frame_bytes = base64.b64decode(b64)
                        forced_mode = payload.get("mode")
                    except Exception:
                        _frame_bytes = None

                if not _frame_bytes:
                    await websocket.send_json({
                        "event": "INVALID_FRAME",
                        "error": "Khung hình trống.",
                        "data": None,
                    })
                    continue

                mode_bytes = (str(forced_mode) if forced_mode else "").encode("utf-8")
                packed = len(mode_bytes).to_bytes(2, "big") + mode_bytes + _frame_bytes
                lane = (
                    TrafficController.LANE_INTERACTIVE
                    if (forced_mode in ("medicine", "currency"))
                    else TrafficController.LANE_CAMERA_BG
                )
                frame_seq += 1
                tc.push(lane, frame_seq, packed)
                new_frame_ev.set()
        except WebSocketDisconnect:
            pass
        finally:
            closed_ev.set()
            new_frame_ev.set()

    async def _worker_loop() -> None:
        while not closed_ev.is_set():
            await new_frame_ev.wait()
            new_frame_ev.clear()

            while not closed_ev.is_set():
                item = tc.pop()
                if item is None:
                    break
                _, _, packed = item
                mode_len = int.from_bytes(packed[:2], "big")
                forced_mode = packed[2 : 2 + mode_len].decode("utf-8") if mode_len > 0 else None
                _frame_bytes = packed[2 + mode_len :]

                try:
                    raw_arr = np.frombuffer(_frame_bytes, dtype=np.uint8)
                    frame_bgr = cv2.imdecode(raw_arr, cv2.IMREAD_COLOR)
                except Exception:
                    frame_bgr = None

                if frame_bgr is None or frame_bgr.size == 0:
                    await websocket.send_json({
                        "event": "INVALID_FRAME",
                        "error": "Không thể giải mã hình ảnh từ stream byte.",
                        "data": None,
                    })
                    continue

                t0 = time.perf_counter()
                _mark_device_freshness("camera")
                f_mode = None if (forced_mode in (None, "", "auto", "all")) else forced_mode
                brain_res = await asyncio.to_thread(pipeline.process_continuous_frame, frame_bgr, forced_mode=f_mode)

                b_state = brain_res.get("brain_state")
                details = brain_res.get("details", {})
                objects = details.get("objects", []) if b_state == "NAV_OBSTACLES" else []
                min_dist = details.get("min_distance_m") if b_state == "NAV_OBSTACLES" else None

                if b_state == "NAV_OBSTACLES":
                    haptic_alert = haptic_alert_engine.evaluate_obstacles(objects)
                    if haptic_alert.get("level") == "UNKNOWN" and min_dist is not None and details.get("depth_status") != "FALLBACK_UNAVAILABLE":
                        haptic_alert = haptic_alert_engine.evaluate(min_dist)

                    try:
                        pos = pipeline.localizer.estimate_user_position(objects)
                    except Exception:
                        pos = None

                    user_xy = pos.get("position_m") if (pos and pos.get("confidence") not in (None, "none")) else None
                    if user_xy is not None:
                        try:
                            drift = pipeline.drift_detector.check_drift(detected_objects=objects, user_position=user_xy)
                        except Exception:
                            drift = {"has_drift": False, "status": "ERROR", "drift_distance_m": 0.0, "message": "Lỗi kiểm tra sai lệch bản đồ."}
                    else:
                        drift = {"has_drift": False, "status": "NOT_EVALUATED", "drift_distance_m": 0.0, "message": "Chưa đủ mốc định vị để đánh giá sai lệch bản đồ."}
                else:
                    haptic_alert = {"level": "SAFE", "should_alert": False, "voice_prompt": ""}
                    pos = None
                    drift = {"has_drift": False, "status": "SKIPPED", "drift_distance_m": 0.0, "message": ""}

                voice_prompt = brain_res.get("voice_prompt") or "Lối đi an toàn."
                latency_ms = brain_res.get("telemetry", {}).get("latency_ms", round((time.perf_counter() - t0) * 1000.0, 2))

                response = {
                    "event": "VISION_GUIDANCE",
                    "objects": objects,
                    "min_distance_m": round(float(min_dist), 3) if min_dist is not None else None,
                    "haptic_alert": haptic_alert,
                    "position": pos,
                    "drift": drift,
                    "voice_prompt": voice_prompt,
                    "latency_ms": latency_ms,
                    "brain_state": brain_res.get("brain_state"),
                    "target_detected": brain_res.get("target_detected"),
                    "telemetry": brain_res.get("telemetry"),
                    "overlay": brain_res.get("overlay"),
                    "dropped_frames": tc.stats().get("dropped_camera", 0),
                }
                await _persist_camera_insight(
                    brain_state=b_state,
                    details=details,
                    voice_prompt=voice_prompt,
                    haptic_alert=haptic_alert,
                    source="/ws/camera",
                )
                if closed_ev.is_set():
                    break
                await websocket.send_json(response)

    recv_task = asyncio.create_task(_receiver_loop())
    work_task = asyncio.create_task(_worker_loop())
    try:
        await asyncio.gather(recv_task, work_task)
    except WebSocketDisconnect:
        pass
    finally:
        camera_ws_clients.discard(websocket)
        closed_ev.set()
        for t in (recv_task, work_task):
            if not t.done():
                t.cancel()


async def _broadcast_phone_dashboard(payload: dict) -> None:
    """Gửi thông điệp đồng bộ tới cả Phone stream và Dashboard feed."""
    txt = json.dumps(payload, ensure_ascii=False)
    for sock_set in (phone_stream_sockets, dashboard_feed_sockets):
        dead = set()
        for ws_conn in list(sock_set):
            try:
                await ws_conn.send_text(txt)
            except Exception:
                dead.add(ws_conn)
        sock_set.difference_update(dead)


async def _phone_ai_worker_loop() -> None:
    """Chạy UnifiedVisionEngine ở background cho luồng camera điện thoại mà không chặn WebSocket."""
    global _last_phone_ai_time, _latest_phone_frame
    while True:
        await asyncio.sleep(0.03)
        if _latest_phone_frame is None or len(phone_stream_sockets) == 0:
            continue
        now = time.perf_counter()
        if now - _last_phone_ai_time < 0.20:
            continue

        frame_bytes = _latest_phone_frame
        _latest_phone_frame = None
        _last_phone_ai_time = now

        req_mode = _phone_ai_mode
        req_target = _active_search_target
        req_sess_id = _search_session_id

        try:
            def _infer(b: bytes, mode: str, target: Optional[str]):
                arr = np.frombuffer(b, dtype=np.uint8)
                img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if img is None:
                    return None, None
                ai_r = unified_ai.process_frame_auto(img, forced_mode=mode if mode != "auto" else None)
                raw_obs = ai_r.pop("_raw_obstacles", None)
                search_r = None
                if target:
                    search_r = unified_ai.search_target_object(
                        img,
                        target,
                        precomputed_obstacles=raw_obs if mode == "auto" else None,
                    )
                return ai_r, search_r

            ai_res, search_res = await asyncio.to_thread(_infer, frame_bytes, req_mode, req_target)
            if not ai_res or len(phone_stream_sockets) == 0:
                continue

            _mark_device_freshness("camera")
            session_still_valid = req_sess_id == _search_session_id
            valid_search = bool(search_res and _active_search_target and session_still_valid)
            if valid_search:
                search_res["search_id"] = req_sess_id
                ai_res["search_result"] = search_res
            else:
                ai_res.pop("search_result", None)
                search_res = None

            ai_payload = json.dumps({"type": "AI_DETECTION", "data": ai_res}, ensure_ascii=False)
            dead_ai = set()
            for db in list(dashboard_feed_sockets):
                try:
                    await db.send_text(ai_payload)
                except Exception:
                    dead_ai.add(db)
            dashboard_feed_sockets.difference_update(dead_ai)

            if valid_search and search_res:
                s_payload = json.dumps(
                    {
                        "type": "OBJECT_FOUND" if search_res["status"] == "FOUND" else "SEARCH_STATUS",
                        "search_id": req_sess_id,
                        "target": _active_search_target,
                        "direction": search_res.get("direction"),
                        "distance": search_res.get("distance_m"),
                        "earcon": search_res.get("earcon"),
                        "text": search_res.get("speech_text"),
                    },
                    ensure_ascii=False,
                )
                for p in list(phone_stream_sockets):
                    try:
                        await p.send_text(s_payload)
                    except Exception:
                        pass
            elif session_still_valid and not _active_search_target and ai_res.get("danger_proximity"):
                prox_payload = json.dumps(
                    {
                        "type": "PROXIMITY_ALERT",
                        "text": ai_res.get("primary_announcement", "Chú ý: Có vật cản rất gần!"),
                    },
                    ensure_ascii=False,
                )
                for p in list(phone_stream_sockets):
                    try:
                        await p.send_text(prox_payload)
                    except Exception:
                        pass
        except Exception:
            pass


@app.get("/phone")
async def get_phone_client_page():
    """Phục vụ giao diện Mobile Phone Client cho người khiếm thị."""
    from fastapi.responses import HTMLResponse

    phone_path = WEB_DIR / "phone_client.html"
    if phone_path.exists():
        return HTMLResponse(phone_path.read_text(encoding="utf-8"))
    return HTMLResponse("<h1>Chưa tìm thấy web_caregiver/phone_client.html</h1>", status_code=404)


@app.websocket("/ws/phone_stream")
async def ws_phone_stream_endpoint(websocket: WebSocket):
    """Kênh nhận luồng video + telemetry + GPS từ điện thoại và chuyển tiếp sang Dashboard."""
    global _phone_ai_mode, _active_search_target, _search_session_id, _latest_phone_frame
    await websocket.accept()
    phone_stream_sockets.add(websocket)

    st_msg = json.dumps({"type": "PHONE_STATUS", "connected": True, "count": len(phone_stream_sockets)})
    for db in list(dashboard_feed_sockets):
        try:
            await db.send_text(st_msg)
        except Exception:
            pass

    try:
        if _active_search_target:
            await websocket.send_text(
                json.dumps({"type": "SEARCH_STARTED", "target": _active_search_target, "search_id": _search_session_id}, ensure_ascii=False)
            )
        else:
            await websocket.send_text(json.dumps({"type": "SEARCH_CANCELLED", "search_id": _search_session_id}))
    except Exception:
        pass

    try:
        while True:
            msg = await websocket.receive()
            if msg.get("type") == "websocket.disconnect":
                break

            if "bytes" in msg and msg["bytes"]:
                raw_bytes = msg["bytes"]
                _latest_phone_frame = raw_bytes
                _mark_device_freshness("camera")
                dead = set()
                for db in list(dashboard_feed_sockets):
                    try:
                        await db.send_bytes(raw_bytes)
                    except Exception:
                        dead.add(db)
                dashboard_feed_sockets.difference_update(dead)

            elif "text" in msg and msg["text"]:
                text_data = msg["text"]
                handled_search = False
                try:
                    parsed = json.loads(text_data)
                    p_type = parsed.get("type")
                    if p_type == "SET_MODE":
                        _phone_ai_mode = parsed.get("mode", "auto")
                    elif p_type == "VOICE_SEARCH_OBJECT":
                        _active_search_target = parsed.get("target")
                        _search_session_id += 1
                        unified_ai.reset_search_state()
                        handled_search = True
                        await _broadcast_phone_dashboard(
                            {"type": "SEARCH_STARTED", "target": _active_search_target, "search_id": _search_session_id}
                        )
                    elif p_type == "CANCEL_SEARCH":
                        _active_search_target = None
                        _search_session_id += 1
                        unified_ai.reset_search_state()
                        handled_search = True
                        await _broadcast_phone_dashboard({"type": "SEARCH_CANCELLED", "search_id": _search_session_id})
                    elif p_type in ("GPS", "REAL_ADDRESS") and parsed.get("lat") is not None and parsed.get("lng") is not None:
                        caregiver_state["is_demo_data"] = False
                        caregiver_state["latest_location"] = {
                            "lat": round(float(parsed["lat"]), 6),
                            "lng": round(float(parsed["lng"]), 6),
                            "accuracy_m": parsed.get("accuracy"),
                            "address": parsed.get("address"),
                            "source": "phone_hardware_gps",
                            "updated_at": datetime.now().isoformat(),
                        }
                        _mark_device_freshness("gps")
                        await broadcast_dashboard_update()
                    elif p_type == "TELEMETRY":
                        _mark_device_freshness("sensor")
                        accel = parsed.get("accel") or {}
                        ax = accel.get("x")
                        ay = accel.get("y")
                        az = accel.get("z")
                        if ax is not None and ay is not None and az is not None:
                            sensor_resp = process_sensor_message({"ax": float(ax), "ay": float(ay), "az": float(az)})
                            if sensor_resp.get("event") == "SOS_VERIFY":
                                await broadcast_dashboard_update()
                        elif parsed.get("steps") is not None:
                            pipeline.step_counter.total_steps = int(parsed["steps"])
                    elif p_type == "FALL_ALERT":
                        _mark_device_freshness("sensor")
                        accel = parsed.get("accel") or {}
                        impact_mag = float(parsed.get("impact") or accel.get("mag") or 25.0)
                        sensor_resp = process_sensor_message({"ax": impact_mag, "ay": 0.0, "az": 0.0})
                        if sensor_resp.get("event") in ("SOS_VERIFY", "STEP_UPDATE"):
                            await broadcast_dashboard_update()
                except Exception:
                    pass

                if not handled_search:
                    dead = set()
                    for db in list(dashboard_feed_sockets):
                        try:
                            await db.send_text(text_data)
                        except Exception:
                            dead.add(db)
                    dashboard_feed_sockets.difference_update(dead)

    except (WebSocketDisconnect, Exception):
        pass
    finally:
        phone_stream_sockets.discard(websocket)
        if len(phone_stream_sockets) == 0:
            _latest_phone_frame = None
            _active_search_target = None
            _phone_ai_mode = "auto"
            _search_session_id += 1
        st_disc = json.dumps({"type": "PHONE_STATUS", "connected": len(phone_stream_sockets) > 0, "count": len(phone_stream_sockets)})
        cancel_msg = json.dumps({"type": "SEARCH_CANCELLED", "search_id": _search_session_id}) if len(phone_stream_sockets) == 0 else None
        for db in list(dashboard_feed_sockets):
            try:
                await db.send_text(st_disc)
                if cancel_msg:
                    await db.send_text(cancel_msg)
            except Exception:
                pass


@app.websocket("/ws/dashboard_feed")
async def ws_dashboard_feed_endpoint(websocket: WebSocket):
    """Kênh phát trực tiếp video + AI HUD + telemetry từ điện thoại sang Dashboard Người giám hộ."""
    global _phone_ai_mode, _active_search_target, _search_session_id
    await websocket.accept()
    dashboard_feed_sockets.add(websocket)

    init_st = json.dumps({"type": "PHONE_STATUS", "connected": len(phone_stream_sockets) > 0, "count": len(phone_stream_sockets)})
    try:
        await websocket.send_text(init_st)
        if _active_search_target:
            await websocket.send_text(
                json.dumps({"type": "SEARCH_STARTED", "target": _active_search_target, "search_id": _search_session_id}, ensure_ascii=False)
            )
        else:
            await websocket.send_text(json.dumps({"type": "SEARCH_CANCELLED", "search_id": _search_session_id}))
    except Exception:
        pass

    try:
        while True:
            data = await websocket.receive_text()
            try:
                cmd = json.loads(data)
                c_type = cmd.get("type")
                if c_type == "SET_MODE":
                    _phone_ai_mode = cmd.get("mode", "auto")
                    continue
                if c_type == "VOICE_SEARCH_OBJECT":
                    _active_search_target = cmd.get("target")
                    _search_session_id += 1
                    await _broadcast_phone_dashboard(
                        {"type": "SEARCH_STARTED", "target": _active_search_target, "search_id": _search_session_id}
                    )
                    continue
                if c_type == "CANCEL_SEARCH":
                    _active_search_target = None
                    _search_session_id += 1
                    await _broadcast_phone_dashboard({"type": "SEARCH_CANCELLED", "search_id": _search_session_id})
                    continue

                dead = set()
                for p in list(phone_stream_sockets):
                    try:
                        if c_type == "CMD_VIBRATE":
                            await p.send_text(json.dumps({"type": "HAPTIC_VIBRATE", "pattern": cmd.get("pattern", [200, 100, 200])}))
                        elif c_type == "CMD_VOICE":
                            await p.send_text(json.dumps({"type": "VOICE_PROMPT", "text": cmd.get("text", "")}))
                    except Exception:
                        dead.add(p)
                phone_stream_sockets.difference_update(dead)
            except Exception:
                pass
    except (WebSocketDisconnect, Exception):
        pass
    finally:
        dashboard_feed_sockets.discard(websocket)


if WEB_DIR.exists():
    app.mount("/", StaticFiles(directory=str(WEB_DIR), html=True), name="web_caregiver")


# Warm-up các bộ nhận diện Vision khi khởi động server (không phụ thuộc tests_e2e)
try:
    _warmup_arr = np.full((120, 160, 3), 240, dtype=np.uint8)
    _ = pipeline.medicine_checker.evaluate_medicine(image=_warmup_arr)
    _rec = getattr(pipeline, "currency_recognizer", None)
    if _rec is None:
        from vnd_currency.currency_recognizer import VNDCurrencyRecognizer
        _rec = VNDCurrencyRecognizer(enable_ocr=True)
        pipeline.currency_recognizer = _rec
    _ = _rec.predict(_warmup_arr)
except Exception:
    pass
